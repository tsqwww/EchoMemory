# EchoMemory

EchoMemory is a local-first personal RAG knowledge base. It indexes PDF, TXT, Markdown files, web pages, and free-form thoughts into a persistent local store, then answers questions using retrieved context and source metadata.

The MVP is built with FastAPI, LangChain, ChromaDB, local HuggingFace embeddings, Ollama/OpenAI LLM providers, SQLite-backed editable notes, and a responsive single-page web UI.

## Features

- Upload and index `.pdf`, `.txt`, and `.md` files.
- Save free-form thoughts, memories, ideas, and decisions.
- Browse, edit, and delete saved thoughts in the web UI.
- Reindex edited thoughts automatically.
- Open a local similarity graph around any saved thought.
- Add a web URL and index readable page text.
- Store vectors and editable notes locally in `./db`.
- Ask grounded questions through a browser chat UI.
- Return answer sources, including PDF page numbers when available.
- Use Ollama locally or OpenAI through `OPENAI_API_KEY`.

## Project Structure

```text
.
core.py                  # RAG logic, loaders, vector store, note CRUD, graph data
main.py                  # FastAPI app, routes, validation, template rendering
requirements.txt         # Python dependencies
.env.example             # Safe environment variable template
templates/index.html     # Single-page responsive web UI
db/                      # Local ChromaDB and notes storage, created at runtime
.venv/                   # Local virtual environment, optional
```

## Tech Stack

- Backend: FastAPI
- UI: Jinja2 template, Tailwind CSS, vanilla JavaScript Fetch API
- RAG orchestration: LangChain
- Vector database: ChromaDB, persistent in `./db`
- Editable notes: SQLite in `./db/notes.sqlite3`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- File parsing: `pypdf`, LangChain text loaders
- URL parsing: `httpx`, BeautifulSoup
- LLM providers: Ollama and OpenAI

## Recommended Local Model

For responsive local use on this machine:

```powershell
ollama pull qwen3.5:4b
```

Rule of thumb:

| Situation | Model |
| --- | --- |
| Best local responsiveness | `qwen3.5:4b` |
| Better quality, slower answers | `qwen3.5:9b` |
| Maximum local quality, very slow answers | `qwen3.5:27b` |
| OpenAI balanced mode | `gpt-5.4-mini` |

EchoMemory auto-detects installed Ollama models, but setting `OLLAMA_MODEL` explicitly is recommended.

## Requirements

- Python 3.11 recommended
- Ollama for local generation
- Optional: OpenAI API key for cloud generation
- Optional: ngrok for public demos

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
ollama pull qwen3.5:4b
```

Edit `.env` if you want different local model, ports, timeouts, or OpenAI settings.

## Run

Using explicit Uvicorn options:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn main:app --host 0.0.0.0 --port 8000
```

Or using `HOST` and `PORT` from `.env`:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

Open:

```text
http://127.0.0.1:8000
```

## Environment Variables

Copy `.env.example` to `.env`. Never commit `.env`.

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Server bind host for `python main.py` |
| `PORT` | `8000` | Server port for `python main.py` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | auto-detected | Local model name |
| `OLLAMA_TIMEOUT` | `90` | Ollama response timeout in seconds |
| `OLLAMA_NUM_PREDICT` | `384` | Maximum generated tokens per answer |
| `OLLAMA_NUM_CTX` | `3072` | Context window used for each RAG answer |
| `LLM_TEMPERATURE` | `0.1` | Lower values keep answers more factual |
| `OPENAI_API_KEY` | empty | Required only for OpenAI mode |
| `OPENAI_MODEL` | `gpt-5.4-mini` | OpenAI chat model |
| `OPENAI_TIMEOUT` | `60` | OpenAI timeout in seconds |
| `OPENAI_MAX_TOKENS` | `512` | OpenAI answer token cap |

EchoMemory sends `think: false` to Ollama and prefixes prompts with `/no_think` for Qwen-style thinking models.

## Usage

1. Start Ollama.
2. Start EchoMemory.
3. Open `http://127.0.0.1:8000`.
4. Upload files, add a URL, or save a free-form thought.
5. Browse and edit thoughts from the Notes list.
6. Open `Graph` on a note to see nearby thoughts.
7. Ask grounded questions in the chat.

The first indexing operation can be slower because the embedding model downloads and loads locally.

## API

### `GET /status`

Returns service status and indexed chunk count.

### `POST /upload`

Multipart upload endpoint. Field name: `files`.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/upload" -F "files=@notes.md"
```

### `POST /add_link`

Indexes readable text from a URL.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/add_link" `
  -H "Content-Type: application/json" `
  -d "{\"url\":\"https://example.com\"}"
```

### `POST /add_note`

Creates and indexes a free-form note.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/add_note" `
  -H "Content-Type: application/json" `
  -d "{\"title\":\"Product idea\",\"text\":\"EchoMemory should remember short thoughts.\"}"
```

### `GET /notes`

Lists saved thoughts.

### `GET /notes/{note_id}`

Returns one saved thought with full text.

### `PUT /notes/{note_id}`

Updates a saved thought and reindexes its ChromaDB chunks.

```powershell
curl.exe -X PUT "http://127.0.0.1:8000/notes/<note_id>" `
  -H "Content-Type: application/json" `
  -d "{\"title\":\"Updated idea\",\"text\":\"Edited note text.\"}"
```

### `DELETE /notes/{note_id}`

Deletes a saved thought and removes its indexed chunks.

### `GET /notes/{note_id}/related`

Builds a local graph around one thought using embedding similarity.

```powershell
curl.exe "http://127.0.0.1:8000/notes/<note_id>/related?limit=8"
```

### `POST /query`

Runs retrieval and generation.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/query" `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"What is this knowledge base about?\",\"provider\":\"ollama\",\"k\":3}"
```

## OpenAI Mode

Set `OPENAI_API_KEY` in `.env`, restart the app, then choose `OpenAI` in the UI.

```powershell
OPENAI_API_KEY=
OPENAI_MODEL=gpt-5.4-mini
```

Do not commit real API keys.

## Ngrok

Run EchoMemory first:

```powershell
uvicorn main:app --host 0.0.0.0 --port 8000
```

Expose it:

```powershell
ngrok http 8000
```

The MVP has no authentication. Anyone with the ngrok URL can access the app, so only expose non-sensitive data.

## Data and Privacy

- Runtime data is ignored by Git.
- Vector data is stored in `./db`.
- Editable notes are stored in `./db/notes.sqlite3`.
- Uploaded temporary files are deleted after indexing.
- Ollama mode keeps generation local.
- OpenAI mode sends retrieved context and questions to the OpenAI API.

## Troubleshooting

### `Knowledge base is empty`

Upload a file, add a URL, or save a thought before asking questions.

### Ollama is not responding

```powershell
ollama list
ollama pull qwen3.5:4b
ollama run qwen3.5:4b
```

### Answers are too slow

Use a smaller model or reduce generation limits:

```powershell
$env:OLLAMA_MODEL="qwen3.5:4b"
$env:OLLAMA_NUM_PREDICT="256"
$env:OLLAMA_NUM_CTX="2048"
```

Then restart Uvicorn.

### Reset local data

Stop the server and delete `./db`:

```powershell
Remove-Item -Recurse -Force .\db
```

## Development Checks

```powershell
.\.venv\Scripts\python.exe -m py_compile main.py core.py
```

## GitHub Publishing Checklist

- Commit `.env.example`, not `.env`.
- Do not commit `db/`, logs, uploaded documents, or local model files.
- Review `SECURITY.md` before exposing the app publicly.
- Keep `LICENSE` with all distributed copies.

## License

MIT. See [LICENSE](LICENSE).
