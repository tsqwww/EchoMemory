# Security Policy

EchoMemory is local-first, but it can expose private notes and document chunks if you publish the web server.

## Sensitive Data

- Do not commit `.env`, `db/`, logs, uploaded documents, or API keys.
- The editable notes database lives in `./db/notes.sqlite3`.
- ChromaDB vector data lives in `./db`.
- OpenAI mode sends retrieved context and user questions to the OpenAI API.

## Public Tunnels

Ngrok is useful for demos, but the current MVP has no authentication. Only expose it when you understand that anyone with the tunnel URL can access the app.

## Reporting

If you find a security issue, open a private report or contact the maintainer directly instead of publishing exploit details.
