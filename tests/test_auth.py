"""Supabase authentication tests without contacting a live project."""
import os
import unittest
from unittest.mock import MagicMock, patch
import requests
from fastapi import HTTPException
from fastapi.testclient import TestClient
from api.app import app
from api.auth import ACCESS_COOKIE, REFRESH_COOKIE

USER = {"id": "11111111-1111-4111-8111-111111111111", "email": "person@example.com"}
SESSION = {"user": USER, "access_token": "test-access", "refresh_token": "test-refresh", "expires_in": 3600}


class AuthChecks(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.env = patch.dict(os.environ, {"AUTH_COOKIE_SECURE": "false", "RAG_API_KEY": ""})
        self.env.start()
        self.credentials = {"email": USER["email"], "password": "Strong1!"}

    def tearDown(self):
        self.client.close()
        self.env.stop()

    def test_signup_uses_supabase_and_keeps_tokens_out_of_response(self):
        with patch("api.auth.auth_request", return_value=SESSION) as auth:
            result = self.client.post("/auth/register", json={**self.credentials, "email": " Person@Example.COM "})
        self.assertEqual(result.status_code, 201)
        self.assertEqual(result.json()["user"], USER)
        self.assertNotIn("test-access", result.text)
        self.assertNotIn("test-refresh", result.text)
        self.assertEqual(auth.call_args.kwargs["payload"]["email"], USER["email"])
        cookies = result.headers.get_list("set-cookie")
        self.assertTrue(any("HttpOnly" in value and "SameSite=strict" in value for value in cookies))
        self.assertEqual(self.client.cookies.get(ACCESS_COOKIE), "test-access")

    def test_email_confirmation_signup_has_no_session(self):
        with patch("api.auth.auth_request", return_value=USER):
            result = self.client.post("/auth/register", json=self.credentials)
        self.assertEqual(result.status_code, 201)
        self.assertTrue(result.json()["confirmation_required"])
        self.assertIsNone(result.json()["user"])
        self.assertIsNone(self.client.cookies.get(ACCESS_COOKIE))

    def test_every_password_rule_is_enforced_before_supabase(self):
        with patch("api.auth.auth_request") as auth:
            for password in ["Aa1!", "lowercase1!", "UPPERCASE1!", "NoDigits!!", "NoSymbol123", "Spaces 1!", "Aa1!" * 33]:
                with self.subTest(password=password):
                    result = self.client.post("/auth/register", json={**self.credentials, "password": password})
                    self.assertEqual(result.status_code, 422)
            auth.assert_not_called()

    def test_invalid_email_rejected(self):
        with patch("api.auth.auth_request") as auth:
            for email in ["not-an-email", "a@b", "a..b@example.com", "a@-example.com"]:
                self.assertEqual(self.client.post("/auth/register", json={**self.credentials, "email": email}).status_code, 422)
            auth.assert_not_called()

    def test_login_and_me_verify_with_supabase(self):
        with patch("api.auth.auth_request", side_effect=[SESSION, USER]) as auth:
            self.assertEqual(self.client.post("/auth/login", json=self.credentials).status_code, 200)
            result = self.client.get("/auth/me")
        self.assertEqual(result.json()["user"], USER)
        self.assertEqual(auth.call_args.kwargs["access_token"], "test-access")
        self.assertEqual(auth.call_args_list[0].kwargs["params"], {"grant_type": "password"})

    def test_expired_access_token_refreshes_and_sets_new_cookies(self):
        self.client.cookies.set(ACCESS_COOKIE, "expired", domain="testserver.local")
        self.client.cookies.set(REFRESH_COOKIE, "old-refresh", domain="testserver.local")
        with patch("api.auth.auth_request", side_effect=[HTTPException(401, "expired"), SESSION, USER]) as auth:
            result = self.client.get("/auth/me")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(self.client.cookies.get(ACCESS_COOKIE), "test-access")
        self.assertEqual(auth.call_args_list[1].kwargs["payload"], {"refresh_token": "old-refresh"})
        self.assertEqual(auth.call_args_list[1].kwargs["params"], {"grant_type": "refresh_token"})

    def test_missing_access_cookie_can_refresh(self):
        self.client.cookies.set(REFRESH_COOKIE, "old-refresh", domain="testserver.local")
        with patch("api.auth.auth_request", side_effect=[SESSION, USER]):
            self.assertEqual(self.client.get("/auth/me").status_code, 200)

    def test_tampered_or_revoked_session_rejected(self):
        self.client.cookies.set(ACCESS_COOKIE, "tampered", domain="testserver.local")
        with patch("api.auth.auth_request", side_effect=HTTPException(401, "expired")):
            self.assertEqual(self.client.get("/auth/me").status_code, 401)
        self.client.cookies.set(REFRESH_COOKIE, "revoked", domain="testserver.local")
        with patch("api.auth.auth_request", side_effect=HTTPException(401, "expired")):
            self.assertEqual(self.client.get("/auth/me").status_code, 401)

    def test_provider_outage_does_not_attempt_refresh(self):
        self.client.cookies.set(ACCESS_COOKIE, "valid", domain="testserver.local")
        self.client.cookies.set(REFRESH_COOKIE, "valid-refresh", domain="testserver.local")
        with patch("api.auth.auth_request", side_effect=HTTPException(503, "unavailable")) as auth:
            self.assertEqual(self.client.get("/auth/me").status_code, 503)
        self.assertEqual(auth.call_count, 1)

    def test_logout_revokes_current_supabase_refresh_session_and_clears_cookies(self):
        self.client.cookies.set(ACCESS_COOKIE, "test-access", domain="testserver.local")
        self.client.cookies.set(REFRESH_COOKIE, "test-refresh", domain="testserver.local")
        with patch("api.auth.auth_request", side_effect=[USER, {}]) as auth:
            result = self.client.post("/auth/logout")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(auth.call_args.args, ("POST", "logout"))
        self.assertEqual(auth.call_args.kwargs["params"], {"scope": "local"})
        self.assertIsNone(self.client.cookies.get(ACCESS_COOKIE))
        self.assertIsNone(self.client.cookies.get(REFRESH_COOKIE))
        self.assertEqual(self.client.get("/auth/me").status_code, 401)

    def test_protected_routes_reject_anonymous_users_even_with_service_key(self):
        with patch.dict(os.environ, {"RAG_API_KEY": "service-key"}), patch("api.app.get_pipeline") as pipeline:
            for method, url in [("GET", "/sources"), ("GET", "/sources/content?source=x"),
                                ("GET", "/sources/download?source=x"), ("POST", "/query"),
                                ("POST", "/sources/url"), ("POST", "/sources/upload"), ("DELETE", "/sources?source=x")]:
                result = self.client.request(method, url, headers={"x-api-key": "service-key"})
                self.assertEqual(result.status_code, 401, url)
            pipeline.assert_not_called()

    def test_cross_origin_registration_blocked_before_supabase(self):
        with patch("api.auth.auth_request") as auth:
            result = self.client.post("/auth/register", json=self.credentials, headers={"Origin": "https://evil.example"})
            self.assertEqual(result.status_code, 403)
            auth.assert_not_called()

    def test_https_cookie_configuration(self):
        with patch.dict(os.environ, {"AUTH_COOKIE_SECURE": "true"}), patch("api.auth.auth_request", return_value=SESSION):
            result = self.client.post("/auth/login", json=self.credentials)
        self.assertTrue(any("Secure" in value for value in result.headers.get_list("set-cookie")))


class SupabaseTransportChecks(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.url = patch("utils.supabase_auth.SUPABASE_URL", "https://example.supabase.co")
        self.key = patch("utils.supabase_auth.SUPABASE_PUBLISHABLE_KEY", "sb_publishable_test")
        self.url.start()
        self.key.start()

    def tearDown(self):
        self.url.stop()
        self.key.stop()
        self.client.close()

    def upstream(self, data, status=200):
        response = MagicMock()
        response.__enter__.return_value = response
        response.status_code = status
        response.json.return_value = data
        response.headers = {}
        return response

    def test_rest_login_uses_publishable_api_key(self):
        with patch("utils.supabase_auth.requests.request", return_value=self.upstream(SESSION)) as request:
            result = self.client.post("/auth/login", json={"email": USER["email"], "password": "Strong1!"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(request.call_args.args[1], "https://example.supabase.co/auth/v1/token")
        self.assertEqual(request.call_args.kwargs["headers"]["apikey"], "sb_publishable_test")
        self.assertNotIn("Authorization", request.call_args.kwargs["headers"])

    def test_auth_errors_are_actionable_without_exposing_credentials(self):
        for code, upstream_status, expected in [("invalid_credentials", 400, 401),
                                                ("email_not_confirmed", 400, 403),
                                                ("weak_password", 422, 422),
                                                ("user_already_exists", 422, 409),
                                                ("over_request_rate_limit", 429, 429),
                                                ("unexpected_failure", 500, 503)]:
            with self.subTest(code=code):
                data = {"error_code": code, "msg": "secret-password sb_publishable_test"}
                with patch("utils.supabase_auth.requests.request", return_value=self.upstream(data, upstream_status)):
                    result = self.client.post("/auth/login", json={"email": USER["email"], "password": "Strong1!"})
                self.assertEqual(result.status_code, expected)
                self.assertNotIn("secret-password", result.text)
                self.assertNotIn("sb_publishable_test", result.text)

    def test_missing_configuration_fails_clearly(self):
        with patch("utils.supabase_auth.SUPABASE_URL", ""), patch("utils.supabase_auth.requests.request") as request:
            result = self.client.post("/auth/login", json={"email": USER["email"], "password": "Strong1!"})
        self.assertEqual(result.status_code, 503)
        self.assertIn("SUPABASE_URL", result.text)
        request.assert_not_called()

    def test_network_failure_returns_service_unavailable(self):
        with patch("utils.supabase_auth.requests.request", side_effect=requests.Timeout):
            result = self.client.post("/auth/login", json={"email": USER["email"], "password": "Strong1!"})
        self.assertEqual(result.status_code, 503)


if __name__ == "__main__":
    unittest.main()
