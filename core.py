from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import httpx
import chromadb
from bs4 import BeautifulSoup
from chromadb.config import Settings
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI


load_dotenv()

logger = logging.getLogger("echomemory")
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)


SUPPORTED_FILE_TYPES = {".pdf", ".txt", ".md"}


class EchoMemoryError(RuntimeError):
    """User-facing application error."""


class EchoMemory:
    def __init__(
        self,
        persist_directory: str = "./db",
        collection_name: str = "echomemory",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.notes_db_path = Path(self.persist_directory) / "notes.sqlite3"
        self._embeddings: HuggingFaceEmbeddings | None = None
        self._vector_store: Chroma | None = None
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._ensure_notes_db()

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        if self._embeddings is None:
            logger.info("Loading embedding model: %s", self.embedding_model)
            self._embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        return self._embeddings

    @property
    def vector_store(self) -> Chroma:
        if self._vector_store is None:
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
            self._vector_store = Chroma(
                collection_name=self.collection_name,
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                client_settings=Settings(anonymized_telemetry=False),
            )
        return self._vector_store

    def document_count(self) -> int:
        try:
            if self._vector_store is None:
                Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(
                    path=self.persist_directory,
                    settings=Settings(anonymized_telemetry=False),
                )
                collection = client.get_or_create_collection(name=self.collection_name)
                return int(collection.count())
            return int(self.vector_store._collection.count())
        except Exception:
            logger.exception("Unable to read vector store count")
            return 0

    def add_file(self, file_path: str | Path, original_name: str | None = None) -> dict[str, Any]:
        path = Path(file_path)
        suffix = path.suffix.lower()
        display_name = original_name or path.name

        if suffix not in SUPPORTED_FILE_TYPES:
            raise EchoMemoryError("Supported file types: PDF, TXT, MD.")

        logger.info("Processing file: %s", display_name)
        documents = self._load_file(path, suffix)
        for doc in documents:
            doc.metadata["source"] = display_name
            doc.metadata["kind"] = "file"

        return self._index_documents(documents, display_name)

    def add_url(self, url: str) -> dict[str, Any]:
        logger.info("Processing URL: %s", url)
        text, title = self._scrape_url(url)
        if not text.strip():
            raise EchoMemoryError("No readable text was found at this URL.")

        document = Document(
            page_content=text,
            metadata={
                "source": url,
                "title": title or url,
                "kind": "url",
            },
        )
        return self._index_documents([document], url)

    def add_note(self, text: str, title: str | None = None) -> dict[str, Any]:
        note_text = text.strip()
        if not note_text:
            raise EchoMemoryError("Thought cannot be empty.")

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        display_title = title.strip() if title and title.strip() else f"Thought {created_at}"
        note_id = str(uuid4())

        logger.info("Processing thought: %s", display_title)
        with self._notes_connection() as conn:
            conn.execute(
                """
                INSERT INTO notes (id, title, text, created_at, updated_at, chunk_count)
                VALUES (?, ?, ?, ?, ?, 0)
                """,
                (note_id, display_title, note_text, created_at, created_at),
            )

        result = self._index_note(note_id, display_title, note_text, created_at, created_at)
        return {"note_id": note_id, **result}

    def list_notes(self) -> list[dict[str, Any]]:
        with self._notes_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, title, text, created_at, updated_at, chunk_count
                FROM notes
                ORDER BY updated_at DESC
                """
            ).fetchall()

        return [self._note_row_to_dict(row, include_text=False) for row in rows]

    def get_note(self, note_id: str) -> dict[str, Any]:
        row = self._get_note_row(note_id)
        return self._note_row_to_dict(row, include_text=True)

    def update_note(self, note_id: str, text: str, title: str | None = None) -> dict[str, Any]:
        note_text = text.strip()
        if not note_text:
            raise EchoMemoryError("Thought cannot be empty.")

        existing = self._get_note_row(note_id)
        display_title = title.strip() if title and title.strip() else existing["title"]
        updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        self._delete_note_vectors(note_id, int(existing["chunk_count"] or 0))
        with self._notes_connection() as conn:
            conn.execute(
                """
                UPDATE notes
                SET title = ?, text = ?, updated_at = ?, chunk_count = 0
                WHERE id = ?
                """,
                (display_title, note_text, updated_at, note_id),
            )

        result = self._index_note(
            note_id=note_id,
            title=display_title,
            text=note_text,
            created_at=existing["created_at"],
            updated_at=updated_at,
        )
        return {"note_id": note_id, **result}

    def delete_note(self, note_id: str) -> dict[str, Any]:
        existing = self._get_note_row(note_id)
        self._delete_note_vectors(note_id, int(existing["chunk_count"] or 0))
        with self._notes_connection() as conn:
            conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        return {"note_id": note_id, "deleted": True}

    def related_notes(self, note_id: str, limit: int = 8) -> dict[str, Any]:
        center = self.get_note(note_id)
        if self.document_count() == 0:
            return {"center": center, "nodes": [self._graph_node(center, center=True)], "edges": []}

        results = self.vector_store.similarity_search_with_score(
            center["text"],
            k=max(2, min(limit * 4, 32)),
            filter={"kind": "note"},
        )

        related: dict[str, dict[str, Any]] = {}
        for document, distance in results:
            metadata = document.metadata or {}
            related_id = metadata.get("note_id")
            if not related_id or related_id == note_id or related_id in related:
                continue

            try:
                note = self.get_note(str(related_id))
            except EchoMemoryError:
                continue

            strength = 1 / (1 + max(float(distance), 0.0))
            related[str(related_id)] = {
                **self._graph_node(note, center=False),
                "distance": float(distance),
                "strength": round(strength, 4),
            }
            if len(related) >= limit:
                break

        nodes = [self._graph_node(center, center=True), *related.values()]
        edges = [
            {
                "source": note_id,
                "target": node["id"],
                "strength": node["strength"],
                "distance": node["distance"],
            }
            for node in related.values()
        ]
        return {"center": center, "nodes": nodes, "edges": edges}

    def query(
        self,
        question: str,
        provider: str = "ollama",
        model: str | None = None,
        k: int = 3,
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise EchoMemoryError("Question cannot be empty.")

        if self.document_count() == 0:
            raise EchoMemoryError("Knowledge base is empty. Upload a file or add a link first.")

        normalized_provider = provider.lower().strip()
        source_documents = self.vector_store.similarity_search(question, k=max(1, min(k, 5)))

        logger.info("Running query via provider=%s model=%s", provider, model or "default")
        if normalized_provider == "ollama":
            answer = self._query_ollama(question, source_documents, model)
        elif normalized_provider == "openai":
            answer = self._query_openai(question, source_documents, model)
        else:
            raise EchoMemoryError("Provider must be either 'ollama' or 'openai'.")

        return {
            "answer": self._clean_answer(answer),
            "sources": self._format_sources(source_documents),
        }

    def _load_file(self, path: Path, suffix: str) -> list[Document]:
        if suffix == ".pdf":
            return PyPDFLoader(str(path)).load()
        return TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()

    def _index_documents(self, documents: list[Document], source: str) -> dict[str, Any]:
        if not documents:
            raise EchoMemoryError("No readable content was found.")

        chunks = self._splitter.split_documents(documents)
        if not chunks:
            raise EchoMemoryError("No indexable chunks were produced.")

        ids = [str(uuid4()) for _ in chunks]
        self.vector_store.add_documents(chunks, ids=ids)
        logger.info("Indexed %s chunks from %s", len(chunks), source)
        return {
            "source": source,
            "chunks": len(chunks),
            "total_chunks": self.document_count(),
        }

    def _index_note(
        self,
        note_id: str,
        title: str,
        text: str,
        created_at: str,
        updated_at: str,
    ) -> dict[str, Any]:
        document = Document(
            page_content=text,
            metadata={
                "source": title,
                "title": title,
                "kind": "note",
                "note_id": note_id,
                "created_at": created_at,
                "updated_at": updated_at,
            },
        )
        chunks = self._splitter.split_documents([document])
        if not chunks:
            raise EchoMemoryError("No indexable chunks were produced.")

        ids = [f"note:{note_id}:{index}" for index in range(len(chunks))]
        self.vector_store.add_documents(chunks, ids=ids)
        with self._notes_connection() as conn:
            conn.execute("UPDATE notes SET chunk_count = ? WHERE id = ?", (len(chunks), note_id))

        logger.info("Indexed %s note chunks from %s", len(chunks), title)
        return {
            "source": title,
            "chunks": len(chunks),
            "total_chunks": self.document_count(),
        }

    def _delete_note_vectors(self, note_id: str, chunk_count: int) -> None:
        if chunk_count <= 0:
            return
        ids = [f"note:{note_id}:{index}" for index in range(chunk_count)]
        try:
            self.vector_store.delete(ids=ids)
        except Exception:
            logger.exception("Unable to delete old vectors for note %s", note_id)

    def _ensure_notes_db(self) -> None:
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        with self._notes_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    def _notes_connection(self) -> sqlite3.Connection:
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.notes_db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _get_note_row(self, note_id: str) -> sqlite3.Row:
        with self._notes_connection() as conn:
            row = conn.execute(
                """
                SELECT id, title, text, created_at, updated_at, chunk_count
                FROM notes
                WHERE id = ?
                """,
                (note_id,),
            ).fetchone()
        if row is None:
            raise EchoMemoryError("Thought was not found.")
        return row

    def _note_row_to_dict(self, row: sqlite3.Row, include_text: bool) -> dict[str, Any]:
        text = row["text"]
        data = {
            "id": row["id"],
            "title": row["title"],
            "preview": self._preview(text),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "chunk_count": row["chunk_count"],
        }
        if include_text:
            data["text"] = text
        return data

    def _graph_node(self, note: dict[str, Any], center: bool) -> dict[str, Any]:
        return {
            "id": note["id"],
            "title": note["title"],
            "preview": note.get("preview") or self._preview(note.get("text", "")),
            "center": center,
            "kind": "note",
        }

    def _preview(self, text: str, limit: int = 180) -> str:
        compact = " ".join(text.split())
        return compact if len(compact) <= limit else f"{compact[: limit - 1]}..."

    def _scrape_url(self, url: str) -> tuple[str, str]:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            )
        }
        try:
            with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
                response = client.get(url)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EchoMemoryError(f"Unable to fetch URL: {exc}") from exc

        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
            tag.decompose()

        title = soup.title.string.strip() if soup.title and soup.title.string else url
        text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
        return text, title

    def _query_ollama(self, question: str, documents: list[Document], model: str | None = None) -> str:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        selected_model = model or os.getenv("OLLAMA_MODEL") or self._detect_ollama_model(base_url)
        timeout = float(os.getenv("OLLAMA_TIMEOUT", "90"))
        num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "384"))
        num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "3072"))
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))

        payload = {
            "model": selected_model,
            "stream": False,
            "think": False,
            "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "10m"),
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are EchoMemory. Answer only from the provided context. "
                        "Thinking/reasoning mode is disabled. Do not output chain-of-thought, hidden reasoning, "
                        "analysis, or <think> blocks. Return only the final answer."
                    ),
                },
                {"role": "user", "content": self._build_prompt(question, documents)},
            ],
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "num_ctx": num_ctx,
                "top_k": int(os.getenv("OLLAMA_TOP_K", "20")),
                "top_p": float(os.getenv("OLLAMA_TOP_P", "0.8")),
                "repeat_penalty": float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.08")),
            },
        }

        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(f"{base_url}/api/chat", json=payload)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise EchoMemoryError(
                f"Ollama did not answer within {int(timeout)} seconds. Try qwen3.5:9b or reduce OLLAMA_NUM_PREDICT."
            ) from exc
        except httpx.HTTPError as exc:
            raise EchoMemoryError(f"Ollama request failed: {exc}") from exc

        data = response.json()
        return (data.get("message") or {}).get("content", "")

    def _query_openai(self, question: str, documents: list[Document], model: str | None = None) -> str:
        if not os.getenv("OPENAI_API_KEY"):
            raise EchoMemoryError("OPENAI_API_KEY is not set.")

        llm = ChatOpenAI(
            model=model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            timeout=float(os.getenv("OPENAI_TIMEOUT", "60")),
            max_tokens=int(os.getenv("OPENAI_MAX_TOKENS", "512")),
        )
        result = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are EchoMemory. Answer only from the provided context. "
                        "Return only the final answer without hidden reasoning."
                    )
                ),
                HumanMessage(content=self._build_prompt(question, documents)),
            ]
        )
        return str(result.content)

    def _detect_ollama_model(self, base_url: str) -> str:
        try:
            response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=2.0)
            response.raise_for_status()
            models = [item.get("name") for item in response.json().get("models", []) if item.get("name")]
            preferences = (
                "qwen3.5:4b",
                "qwen3.5:2b",
                "qwen3.5:9b",
                "qwen3:8b",
                "llama3.2:3b",
                "qwen2",
            )
            preferred = next(
                (
                    model_name
                    for preference in preferences
                    for model_name in models
                    if model_name == preference or model_name.startswith(f"{preference}:")
                ),
                None,
            )
            return preferred or models[0]
        except Exception:
            logger.info("Could not auto-detect Ollama model; falling back to qwen2")
            return "qwen2"

    def _build_prompt(self, question: str, documents: list[Document]) -> str:
        context_parts = []
        for index, doc in enumerate(documents, start=1):
            metadata = doc.metadata or {}
            title = metadata.get("title") or metadata.get("source") or f"Source {index}"
            context_parts.append(f"[{index}] {title}\n{doc.page_content}")

        context = "\n\n---\n\n".join(context_parts)
        return (
            "/no_think\n"
            "Answer using only the context below. If the context is insufficient, say that the knowledge base "
            "does not contain enough information. Be concise and practical. Use the same language as the question.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{question}\n\n"
            "Final answer only:"
        )

    def _clean_answer(self, answer: str) -> str:
        cleaned = answer.strip()
        while "<think>" in cleaned and "</think>" in cleaned:
            before, rest = cleaned.split("<think>", 1)
            _, after = rest.split("</think>", 1)
            cleaned = (before + after).strip()
        return cleaned.replace("<think>", "").replace("</think>", "").strip()

    def _format_sources(self, documents: list[Document]) -> list[dict[str, Any]]:
        seen: set[tuple[str, int | str]] = set()
        sources: list[dict[str, Any]] = []

        for doc in documents:
            metadata = doc.metadata or {}
            source = metadata.get("source", "Unknown source")
            page = metadata.get("page")
            key = (str(source), page if page is not None else "")
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "source": source,
                    "title": metadata.get("title") or source,
                    "page": page + 1 if isinstance(page, int) else None,
                    "kind": metadata.get("kind", "document"),
                }
            )

        return sources
