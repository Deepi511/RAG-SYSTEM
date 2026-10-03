# Atlas: local document Q&A

Atlas indexes PDFs, Markdown, text files, and public web pages, then answers questions with source references. It runs the language model through local Ollama or Groq Cloud. The React workspace uses a local Python API; a command line interface and the older Streamlit dashboard are also available.

## How it works

1. The loader extracts text and splits it into overlapping chunks. PDFs keep page metadata.
2. Chunks go into a persistent ChromaDB vector index and a persistent BM25 keyword index.
3. A query router chooses the balance of keyword and semantic search.
4. A cross encoder reranks the retrieved passages.
5. The configured LLM writes an answer from the best passages. The app checks that citation numbers refer to supplied passages and performs a second citation audit.

The citation check is a useful warning signal. It does not prove that every cited passage supports its claim. Review the full passage shown under each source for consequential decisions.

## Requirements

- Python 3.10+
- Node.js 22.12+ for the React development server and production build
- [Ollama](https://ollama.com/) running locally, or a Groq Cloud API key
- Enough disk space for the embedding model, reranker, Ollama model, and document indexes

```bash
ollama pull phi3
python -m venv venv
```

On Windows, activate with `venv\Scripts\activate`. On macOS or Linux, use `source venv/bin/activate`. Then install dependencies:

```bash
pip install -r requirements.txt
```

The first run may download the embedding and reranking models.

## Run the React workspace

For Groq, configure `.env` as shown below; no Ollama server is required. For local Ollama, pull the configured model once in a separate terminal:

```powershell
ollama pull phi3
```

If using Ollama and its desktop app is not already running, start its server with `ollama serve` in another terminal. Then start the Python API:

```powershell
cd C:\Users\ELCOT\PROJECTS\RAG_SYSTEM
.\venv\Scripts\Activate.ps1
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Then start React in a third terminal:

```powershell
cd C:\Users\ELCOT\PROJECTS\RAG_SYSTEM\frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Choose **Sign up** to create an account with your email and password, then use **Log in** on later visits. Passwords require 8–128 characters, an uppercase letter, a lowercase letter, a number, a special character, and no spaces. Add files or a public URL in **Library**, then ask questions in **Ask Atlas**. Click a citation to read the full source passage. **Activity** shows response times and citation status for this browser session. Uploaded originals persist in private Supabase Storage; document records and extracted text persist in Supabase Postgres. Each user sees their own library. The Download button retrieves the original file. Re-adding the same filename or URL replaces that user's previous version.

On Windows, `frontend/run-dev.ps1` can start Vite with either Node on your PATH or the portable Node runtime in this workspace's ignored `.tools/` folder.

For a single-port production build, run `npm run build` in `frontend/` and then start the Python API. It serves the built React app at `http://127.0.0.1:8000/`. The Vite development server proxies API requests to port 8000.

### Older Streamlit dashboard

Install its optional dependency and launch it with:

```powershell
python -m pip install -r requirements-streamlit.txt
python -m streamlit run dashboard/app.py
```

## Use the CLI

```bash
python main.py ingest --sources handbook.pdf notes.md https://example.com/guide
python main.py query --question "What is the return policy?"
python main.py interactive --sources handbook.pdf
python main.py demo
```

The CLI and older Streamlit dashboard use the legacy local library and indexes. They do not access the React workspace's authenticated Supabase library. Documents added with a direct CLI path are indexed at that path.

## Use the HTTP API

```bash
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Interactive API documentation is at `http://127.0.0.1:8000/docs`. Endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/auth/register` | Create an email/password account and start a session |
| POST | `/auth/login` | Log in with email and password |
| GET | `/auth/me` | Get the currently logged-in user |
| POST | `/auth/logout` | Revoke the current session and clear its cookie |
| GET | `/health` | API liveness and configured model name |
| GET | `/sources` | List indexed sources and chunk counts |
| GET | `/sources/content?source=...` | Preview indexed passages from a source |
| GET | `/sources/download?source=...` | Download the current user's original uploaded file |
| POST | `/sources/upload` | Upload and index one PDF, Markdown, or text file, up to 20 MB |
| POST | `/sources/url` | Extract and index a web page |
| DELETE | `/sources?source=...` | Remove a source from both indexes |
| POST | `/query` | Ask a question and receive the answer, source passages, and status |

Example authenticated requests (replace the example credentials with your own):

```bash
curl -c cookies.txt -X POST http://127.0.0.1:8000/auth/login -H "Content-Type: application/json" -d '{"email":"you@example.com","password":"your_password"}'
curl -b cookies.txt -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" -d '{"question":"What is the return policy?"}'
```

Document and question endpoints require a logged-in user. Supabase Auth manages accounts, password hashing, sessions, and authentication rate limits. The backend verifies users with Supabase and keeps access and refresh tokens in HttpOnly, SameSite=Strict cookies. Expired access tokens are refreshed automatically. No extra Python package is required. Logout clears browser cookies and revokes the current Supabase refresh session; previously issued access JWTs remain valid until their expiry, as described in [Supabase's sign-out documentation](https://supabase.com/docs/reference/javascript/auth-signout).

### Set up Supabase authentication

1. Create a project at [Supabase](https://supabase.com/dashboard), then copy its project URL and publishable key into the backend `.env`:

   ```dotenv
   SUPABASE_URL=https://your-project-ref.supabase.co
   SUPABASE_PUBLISHABLE_KEY=your_publishable_key
   ```

   A legacy anon key also works through `SUPABASE_ANON_KEY`. A service-role or secret key is not required. The Groq settings are separate and still select the LLM.
2. Enable the email/password provider in the Supabase Authentication settings. Set the minimum password length to **8** and require **uppercase letters, lowercase letters, digits, and symbols**. The app also validates its existing 8–128 character policy and rejects spaces. See [Supabase password security](https://supabase.com/docs/guides/auth/password-security).
3. Set Supabase Authentication's **Site URL** to your app address (`http://127.0.0.1:5173` for Vite, or `http://127.0.0.1:8000` for the built frontend). Hosted projects require email confirmation by default: the signup screen asks users to check their inbox, confirm the email, and then log in. Configure custom SMTP for general email delivery; see [password authentication and email sending](https://supabase.com/docs/guides/auth/passwords).
4. Restart the Python API. Create an account through **Sign up**. Accounts appear under Supabase's Authentication users; no custom SQL table or database connection string is needed for Auth.

Before uploading documents, open the Supabase **SQL Editor** and run the complete [supabase/schema.sql](supabase/schema.sql) script once. It creates the `atlas_documents` table, a private `atlas-documents` Storage bucket with a 20 MB file limit, and row-level policies that restrict records and files to their owner. The app uses the logged-in user's token for every cloud operation; it does not need a service-role key. The script can be rerun to recreate the Atlas policies.

The HTTP app no longer reads or writes `data/auth.sqlite3` or stores permanent uploads in `data/documents/`. Existing local files remain as backups; accounts and documents do not transfer automatically. Existing users must sign up in Supabase and re-upload their files under their own account. Web sources save their URL and extracted passages in Postgres; uploaded files save their original bytes in Storage as well as extracted passages in Postgres.

ChromaDB and BM25 remain local search caches under `data/user_indexes/<user-namespace>/`. Each user's pipeline is separate. Before answering, the API synchronizes that user's cache from Supabase and removes documents no longer present there. These caches can be rebuilt from cloud records; the first question after an API restart may take longer. Cloud connectivity is required for the HTTP app. File upload and metadata writes are separate cloud operations; failures trigger cleanup, but a failed cleanup can leave an unused Storage object for manual removal.

The API is intended for local use. For HTTPS hosting, set `AUTH_COOKIE_SECURE=true` and include your frontend origin in `AUTH_ALLOWED_ORIGINS`. An optional `RAG_API_KEY` adds a second API check through the `x-api-key` header; it does not replace user login. The React workspace lets you enter that optional key in **Connection settings**. The CLI and older Streamlit dashboard access the local pipeline directly and do not use this HTTP login flow.

## Configuration and data

Edit `.env` in the project root to configure the Python API and CLI, then restart the process. The tracked `.env.example` shows the available settings. The local `.env` is ignored by Git so API keys stay on your machine. Values set in your terminal take precedence over `.env`.

To use Groq, add these settings to your existing `.env` (replace the placeholder with your actual key):

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your_actual_groq_key
GROQ_MODEL=llama-3.3-70b-versatile
```

Restart the Python API or CLI after saving. The query router, answer generator, and citation audit use Groq; embeddings and reranking still run locally. Retrieved passages and questions are sent to Groq for generation. Keep the key in the backend `.env`; the React **Connection settings** API key is the separate `RAG_API_KEY`, not your Groq key. Do not put your actual key in `.env.example` or frontend code. Model IDs are listed in [Groq's model documentation](https://console.groq.com/docs/models).

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | Select `ollama` or `groq` |
| `GROQ_API_KEY` | unset | Groq Cloud credential, required for Groq |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq chat model ID |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Groq API address |
| `GROQ_TIMEOUT` | `120` | Groq request timeout in seconds |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API address |
| `OLLAMA_MODEL` | `phi3` | Ollama chat model |
| `OLLAMA_TIMEOUT` | `120` | Chat request timeout in seconds |
| `RAG_API_KEY` | unset | Optional API access key |
| `SUPABASE_URL` | unset | Supabase project URL, required for authentication |
| `SUPABASE_PUBLISHABLE_KEY` | unset | Supabase publishable key; legacy `SUPABASE_ANON_KEY` also supported |
| `AUTH_COOKIE_SECURE` | `false` | Set `true` when serving over HTTPS |
| `AUTH_ALLOWED_ORIGINS` | `http://127.0.0.1:5173,http://localhost:5173` | Additional trusted browser origins; the API's own origin is also allowed |

The model and retrieval defaults live in `config.py`. The HTTP app uses per-user caches in `data/user_indexes/`; the CLI's legacy vector index is `data/chroma_db/` and its BM25 index is `data/bm25_index.pkl`. The default UI and API path skips experimental quality scoring, so response time and citation status are the primary operational signals. For offline evaluation experiments, install `requirements-eval.txt` and use `RAGPipeline(evaluate=True)`.

If Ollama reports that `phi3` needs more memory, free memory or use a smaller model for local development. For example, [Qwen2.5 0.5B](https://ollama.com/library/qwen2.5) is a much smaller Ollama model; its answers may be less reliable. Pull it with `ollama pull qwen2.5:0.5b`, set `$env:OLLAMA_MODEL = 'qwen2.5:0.5b'` in the API terminal, then restart the API. The React status label reports that a model is installed, which does not guarantee the machine has enough free memory to run it.

## Current limits

- Scanned PDFs need OCR before ingestion; the loader extracts embedded text only.
- This is a single machine implementation. The local indexes and upload folder are not designed for multiple server processes writing concurrently.
- The React workspace requires Supabase configuration and the SQL schema before use. Email confirmation follows your Supabase project settings; a password-reset UI is not implemented.
- Citation auditing does not verify factual support. The source passages are included so a reader can inspect them.
