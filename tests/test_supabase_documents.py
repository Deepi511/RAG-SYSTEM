"""Cloud persistence, owner scope, and local search cache isolation checks."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.app import app, get_store, get_pipeline
from api.auth import require_user
from ingestion.supabase_store import SupabaseDocumentStore

USER_ID = "11111111-1111-4111-8111-111111111111"


class CloudDocumentChecks(unittest.TestCase):
    def setUp(self):
        self.store = SupabaseDocumentStore(USER_ID, "user-token")
        self.record = {"id": "doc-id", "user_id": USER_ID, "source": "file/doc/notes.txt",
                       "filename": "notes.txt", "source_type": "text", "revision": "revision-1",
                       "chunk_count": 1, "chunks": [{"text": "Private notes", "metadata": {"chunk_index": 0}}]}

    def test_records_are_filtered_by_owner(self):
        with patch.object(self.store, "_request", return_value=[self.record]) as request:
            self.assertEqual(len(self.store.list_records()), 1)
            self.store.get_record(self.record["source"])
        for call in request.call_args_list:
            self.assertEqual(call.kwargs["params"]["user_id"], f"eq.{USER_ID}")

    def test_access_uses_users_jwt_and_publishable_key(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.status_code = 200
        response.content = b"[]"
        response.json.return_value = []
        with patch("ingestion.supabase_store.SUPABASE_URL", "https://example.supabase.co"), \
             patch("ingestion.supabase_store.SUPABASE_PUBLISHABLE_KEY", "publishable-key"), \
             patch("ingestion.supabase_store.requests.request", return_value=response) as request:
            self.assertEqual(self.store.list_records(), [])
        headers = request.call_args.kwargs["headers"]
        self.assertEqual(headers["Authorization"], "Bearer user-token")
        self.assertEqual(headers["apikey"], "publishable-key")

    def test_foreign_document_not_found(self):
        with patch.object(self.store, "_request", return_value=[]):
            with self.assertRaises(HTTPException) as caught:
                self.store.get_record("foreign-source")
        self.assertEqual(caught.exception.status_code, 404)

    def test_upload_persists_original_and_chunks_with_owner(self):
        with patch.object(self.store, "_request", return_value=None) as request, \
             patch.object(self.store, "_save") as save:
            record = self.store.save_upload("notes.txt", b"These are private notes.")
        upload = request.call_args
        self.assertEqual(upload.args[0], "POST")
        self.assertIn(f"storage/v1/object/atlas-documents/{USER_ID}/", upload.args[1])
        self.assertEqual(upload.kwargs["data"], b"These are private notes.")
        self.assertEqual(record["user_id"], USER_ID)
        self.assertTrue(record["source"].endswith("/notes.txt"))
        self.assertIn("private notes", record["chunks"][0]["text"])
        self.assertNotIn("Temp", str(record))
        save.assert_called_once_with(record)

    def test_reupload_uses_stable_source_and_new_storage_version(self):
        with patch.object(self.store, "_request"), patch.object(self.store, "_save"):
            first = self.store.save_upload("notes.txt", b"First text.")
            second = self.store.save_upload("notes.txt", b"Second text.")
        self.assertEqual(first["source"], second["source"])
        self.assertNotEqual(first["storage_path"], second["storage_path"])

    def test_failed_record_write_cleans_uncommitted_file(self):
        with patch.object(self.store, "_request"), \
             patch.object(self.store, "_save", side_effect=HTTPException(503, "failed")), \
             patch.object(self.store, "_cleanup_file") as cleanup:
            with self.assertRaises(HTTPException):
                self.store.save_upload("notes.txt", b"My notes.")
        cleanup.assert_called_once()
        self.assertTrue(cleanup.call_args.args[0].startswith(USER_ID + "/"))

    def test_invalid_uploads_do_not_write_to_cloud(self):
        with patch.object(self.store, "_request") as request:
            for name, data in [("script.exe", b"abc"), ("notes.txt", b"")]:
                with self.assertRaises(HTTPException):
                    self.store.save_upload(name, data)
            request.assert_not_called()

    def test_download_uses_private_authenticated_storage_route(self):
        self.record["storage_path"] = USER_ID + "/doc/notes.txt"
        with patch.object(self.store, "get_record", return_value=self.record), \
             patch.object(self.store, "_request", return_value=b"Original") as request:
            self.assertEqual(self.store.download(self.record["source"]), ("notes.txt", b"Original"))
        self.assertIn("storage/v1/object/authenticated/atlas-documents/", request.call_args.args[1])

    def test_delete_removes_private_file_and_owned_record(self):
        self.record["storage_path"] = USER_ID + "/doc/notes.txt"
        with patch.object(self.store, "get_record", return_value=self.record), \
             patch.object(self.store, "_request") as request:
            self.assertEqual(self.store.delete(self.record["source"]), 1)
        self.assertEqual(request.call_args_list[0].kwargs["payload"], {"prefixes": [self.record["storage_path"]]})
        self.assertEqual(request.call_args_list[1].kwargs["params"]["user_id"], f"eq.{USER_ID}")

    def test_search_cache_rebuilds_from_cloud_and_removes_deleted_sources(self):
        pipeline = Mock()
        pipeline.list_sources.return_value = [{"source": "deleted-source"}]
        pipeline.bm25.documents = []
        with patch.object(self.store, "list_records", return_value=[self.record]), \
             patch.object(self.store, "get_record", return_value=self.record):
            self.store.sync(pipeline)
        pipeline.delete_source.assert_any_call("deleted-source")
        docs = pipeline.ingest_documents.call_args.args[0]
        self.assertEqual(docs[0].metadata["user_id"], USER_ID)
        self.assertEqual(docs[0].metadata["cloud_revision"], "revision-1")
        self.assertEqual(docs[0].text, "Private notes")

    def test_unchanged_cloud_documents_reuse_cache(self):
        pipeline = Mock()
        pipeline.list_sources.return_value = [{"source": self.record["source"]}]
        pipeline.bm25.documents = self.store.chunks(self.record)
        with patch.object(self.store, "list_records", return_value=[self.record]), \
             patch.object(self.store, "get_record") as get_record:
            self.store.sync(pipeline)
        get_record.assert_not_called()
        pipeline.ingest_documents.assert_not_called()

    def test_users_get_separate_pipeline_cache_directories(self):
        factory = Mock(side_effect=[Mock(), Mock()])
        with patch.dict(sys.modules, {"rag_pipeline": SimpleNamespace(RAGPipeline=factory)}), \
             patch("api.app._pipelines", {}):
            first = get_pipeline("user-a")
            second = get_pipeline("user-b")
            self.assertIs(first, get_pipeline("user-a"))
        self.assertIsNot(first, second)
        paths = [call.kwargs["cache_dir"] for call in factory.call_args_list]
        self.assertNotEqual(paths[0], paths[1])
        self.assertTrue(all(path.parent.name == "user_indexes" for path in paths))


class CloudApiChecks(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.store = Mock(user_id=USER_ID)
        app.dependency_overrides[require_user] = lambda: {"id": USER_ID, "email": "person@example.com"}
        app.dependency_overrides[get_store] = lambda: self.store

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.clear()

    def test_foreign_source_cannot_be_previewed_or_deleted(self):
        self.store.get_record.side_effect = HTTPException(404, "Source not found")
        self.store.delete.side_effect = HTTPException(404, "Source not found")
        self.assertEqual(self.client.get("/sources/content?source=foreign").status_code, 404)
        self.assertEqual(self.client.delete("/sources?source=foreign").status_code, 404)

    def test_download_returns_original_bytes(self):
        self.store.download.return_value = ("notes.txt", b"original file")
        result = self.client.get("/sources/download?source=owned")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.content, b"original file")
        self.assertIn("attachment", result.headers["content-disposition"])

    def test_upload_returns_cloud_record(self):
        self.store.save_upload.return_value = {"source": "file/doc/notes.txt", "chunks": [{}]}
        result = self.client.post("/sources/upload", files={"file": ("notes.txt", b"Private notes.", "text/plain")})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["source"], "file/doc/notes.txt")
        self.store.save_upload.assert_called_once_with("notes.txt", b"Private notes.")

    def test_query_syncs_and_queries_only_current_user_pipeline(self):
        pipeline = Mock()
        pipeline.query.return_value = SimpleNamespace(
            answer=SimpleNamespace(answer="Answer", sources=[], is_sufficient=True, citation_compliant=True),
            config=SimpleNamespace(query_type="factual"), pipeline_latency=1.0,
        )
        with patch("api.app.get_pipeline", return_value=pipeline) as get:
            result = self.client.post("/query", json={"question": "My question?"})
        self.assertEqual(result.status_code, 200)
        get.assert_called_once_with(USER_ID)
        self.store.sync.assert_called_once_with(pipeline)


if __name__ == "__main__":
    unittest.main()
