# Folio · Hybrid document chat

Folio is a Streamlit app for one password-protected workspace. Everyone who signs in can read, export, change and delete every chat and document. Use a private deployment for personal or trusted team use.

## Run on Windows

Use 64-bit Python 3.11. Open PowerShell in this folder. On a fresh checkout, run these commands once.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Open `.env`. Set a unique, long `APP_PASSWORD` (minimum 12 characters) and paste your [Gemini API key](https://aistudio.google.com/apikey) into `GEMINI_API_KEY`. Keep the quotes. Save and run the app.

```powershell
.\.venv\Scripts\python -m streamlit run app.py --server.address=127.0.0.1
```

Visit [localhost:8501](http://127.0.0.1:8501). Restart the server after changing secrets. A fresh process reads environment variables before dotenv values. If another instance is using port 8501, stop it first.

1. Sign in with the workspace password. Choose **Upload** under **Upload document** on the home screen or above the chat input. The sidebar also has **Upload document**. Choose a PDF, DOCX, TXT or Markdown file, or use **Try a sample** with an empty library. Processing starts when you select a file. The progress bar tracks text extraction, splitting, embedding and storage. Wait for **Ready to search**. The first run downloads about 40 MB of pinned ONNX model weights and tokenizers from Hugging Face.
2. Ask “How do I fix Error 503?” or “Can I get my money back?” with the sample handbook. With other documents present, both search engines exclude the sample unless you enable **Include sample handbook** under **Search settings**. Citations show the exact quotes checked against each source. Open **Full passage** to read the surrounding text. For older answers the saved passage is shown. A refusal has no supporting citation. Use the thumbs to rate each answer, click again to undo, or use the copy icon to copy the answer including citation numbers. Clipboard access requires localhost or HTTPS. With no key, search preview shows passages without generating or saving a chat.
3. Use **Search settings** for hybrid, keyword or semantic retrieval, reranking, and 3–10 sources. Use the top-right Streamlit menu for light or dark theme. Sign out in Search settings.
4. Search by chat title, then use the pin, pencil and trash icons on each chat. Save a new name or confirm deletion inline. Use the download icon on the open conversation to export JSON. Removing documents prevents future retrieval. Saved chat excerpts and previous answers remain available until those chats are deleted.

## Streaming replies

Gemini streams structured answers over server-sent events. Folio buffers each statement until it can check its text and evidence ID, then reveals it in small groups of words inside the assistant bubble. A pulsing dot indicates that the reply is still in progress. If a later safety check fails or the stream disconnects, Folio clears the preview and leaves the incomplete turn out of history. Only a complete validated answer is saved. Reopening a chat displays saved replies immediately.

## Uploads, library and conversation memory

- **Upload document** opens the file picker and indexing progress. **Library** lists indexed files and supports filename search, preview of the first passage, removal and **Chat with file**. A file-specific chat searches only that document, including after reopening. Removing the document leaves the saved chat and disables retrieval in that chat. **New chat** returns to the full library.
- You can share details, corrections and preferences with the assistant. Standalone corrections about pronouns or gender and simple “remember that” statements can be acknowledged locally. Gemini handles other conversational input and mixed requests. Its instructions call for neutral references when the person's pronouns are unknown.
- Saved context belongs to one conversation and is removed with it. It does not change the document or the vector index. Each Gemini request may include up to four recent turns plus the last 32 context messages within a 12,000-character budget. Older notes remain visible in history. User-provided facts can be cited as **You shared in this chat**. Acknowledgements and greetings do not require a document citation. Model classification can be imperfect.
- Everyone with the workspace password can see these conversations. Share only information you intend to store and send to your configured Gemini projects.

## Vercel

The Vercel function in `api/index.py` runs Streamlit through its ASGI interface. Route all requests through this function, including the Streamlit WebSocket. Use the repository root and the Other framework preset. The deployment uses Python 3.12. Set APP_PASSWORD, GEMINI_API_KEY, GEMINI_BACKUP_API_KEY and model names in Vercel production environment settings. Keep .env private.

Vercel uploads are limited to 4 MB in Folio. The function uses temporary storage for model downloads and local SQLite. Files, chat state and login sessions may reset on cold starts, scale-out or WebSocket reconnection. Use a private S3-compatible bucket for persistent snapshots with one writer as described below. No local database or documents ship with the deployment.

## Deploy on Streamlit Community Cloud

1. Push the source files, `requirements.txt`, `sample.md`, `style.css` and `.streamlit/config.toml` to a GitHub repository. Keep `.env`, `.streamlit/secrets.toml`, databases, logs and caches private. Keep the included .gitignore.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from the repository. Choose `app.py` as the entry point and Python 3.11 in Advanced settings.
3. Set the following top-level [Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management), replacing the placeholder values. Use a fresh deployment password.

```toml
APP_PASSWORD = "replace-with-a-private-random-password"
GEMINI_API_KEY = "replace-with-your-key"
GEMINI_MODEL = "gemini-3.1-flash-lite"
```

4. For persistent data, configure the optional bucket below **before** adding documents. Deploy and try the sample. Free hosting, API and storage services each have limits. Check [Gemini pricing and data use](https://ai.google.dev/gemini-api/docs/pricing) before uploading private content. No hosted embedding or reranking key is required.

### Optional Gemini backup

Set `GEMINI_BACKUP_API_KEY` in .env or Streamlit Secrets. Set `GEMINI_BACKUP_MODEL` only if the backup uses a different model. Local backup settings are read when the primary returns HTTP 429. The app retries once with the same question, history, retrieved passages and safety settings in the second project. Use a project authorized for that data. Each new question starts with the primary. Authentication errors and safety blocks do not trigger a retry. [Gemini quotas apply per project](https://ai.google.dev/gemini-api/docs/rate-limits).

### History and storage

By default the app uses `data/workspace.sqlite` and works across local restarts. [Community Cloud may discard local files at any time](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data). Local storage on this host is suitable for demos.

For a persistent workspace, use a private S3-compatible bucket that supports conditional PUT with If-Match and If-None-Match. Give the app read/write access to the single key `workspace.sqlite` and permission to distinguish missing objects from forbidden access, or provision the object before startup. Require HTTPS. Add these settings alongside the other secrets.

```toml
S3_BUCKET = "your-private-bucket"
S3_ENDPOINT = "https://your-provider-endpoint"
S3_REGION = "auto"
S3_ACCESS_KEY = "replace-me"
S3_SECRET_KEY = "replace-me"
```

Use the provider's region (for example, us-east-1) where required. For AWS S3 omit S3_ENDPOINT. Enabling bucket mode opens a separate workspace. To migrate, stop the local app and upload a closed copy of its database to the private object key before starting the cloud app.

The app downloads a snapshot on startup and writes the entire file after each change. Use a single process and a dedicated bucket or key. Consider transfer cost and enable versioning for recovery if appropriate. Older versions can retain deleted data. A failed upload leaves unsynced changes in temporary storage and blocks further writes. Restore connectivity and retry before restarting. In case of an ETag conflict, stop concurrent writers and reconcile copies manually. This is for small libraries, with no continuous multi-instance synchronization. Feedback is stored per response for the entire shared workspace.

## How answers work

- PDF pages are extracted with pypdf. Word paragraphs and tables, UTF-8 or BOM-marked UTF-16 text, and Markdown use the same paragraph and sentence-aware splitter. Chunks use up to 220 WordPiece tokens with 36 tokens of overlap, bounded by page. Scans need OCR first. Limits are 8 MB, 150 PDF pages, 500,000 characters, 800 chunks per upload and 5,000 chunks overall.
- A worker prepares the FTS5 OR query and computes BM25 while another embeds the query with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and searches sqlite-vec by cosine distance. Punctuation separates lexical terms. Short follow-ups with pronouns can include the prior question.
- Each branch returns up to 50 IDs. Reciprocal rank fusion sums 1 / (60 + rank) per ID. The [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2) scores up to 50 fused candidates. Its scores are logits, not probabilities. The English models run locally in quantized ONNX Runtime. Changing the embedding model requires reindexing.
- Gemini receives the question, up to four recent turns with shortened answers and the top distinct passages. Each excerpt has a unique ID. Gemini selects supporting IDs from this list, and the app checks them and attaches exact local excerpts to its response. For summaries the retriever prioritizes page coverage. If generation fails, the app shows the retrieved passages separately so that you can inspect the search results. An empty list yields an insufficient-evidence response.
- Uploads strip embedded resources and skip text segments flagged as possible instructions. A notice reports exclusions. Files without readable text after filtering are rejected. Checks for common secret formats and selected sensitive identifiers still apply to the full document. Chat prompts and answers retain their own instruction checks. Output checks enforce the schema, completion status, provider safety filters, source references, text limits and content rules. Answers render as plain text. Quote matching cannot establish that a claim follows logically. Pattern filters can miss obfuscated content or block benign data. Check important answers against the originals.
- The app has process-wide limits of 10 login attempts, 8 uploads and 15 questions per minute, and rechecks session inactivity on each full run. SQLite and exports contain plaintext. Secure the disk, synced folders, snapshots and keys. Use trusted uploads only. For a public service, add identity-based access control, per-user isolation, sandboxed parsing, external rate limiting and operational monitoring.

## Verification

```powershell
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -m unittest -v
```

Tests use temporary databases, real local retrieval and mocked Gemini and S3 calls. To verify your deployment, ask about Error 503, inspect the citation, pin the chat, restart the app and check that the pin and document survive with persistent storage enabled.
