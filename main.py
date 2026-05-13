from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Annotated

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, HttpUrl
from starlette.concurrency import run_in_threadpool

from core import EchoMemory, EchoMemoryError


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
logger = logging.getLogger("echomemory")

app = FastAPI(title="EchoMemory", version="0.1.0")
templates = Jinja2Templates(directory="templates")
memory = EchoMemory(persist_directory="./db")


class LinkRequest(BaseModel):
    url: HttpUrl


class NoteRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)
    title: str | None = Field(None, max_length=140)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    provider: str = Field("ollama", pattern="^(ollama|openai)$")
    model: str | None = None
    k: int = Field(3, ge=1, le=5)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/status")
async def status() -> dict[str, int | str]:
    return {"status": "ok", "chunks": await run_in_threadpool(memory.document_count)}


@app.post("/upload")
async def upload(files: Annotated[list[UploadFile], File(...)]):
    results = []
    errors = []

    for uploaded_file in files:
        tmp_path: Path | None = None
        suffix = Path(uploaded_file.filename or "").suffix
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(await uploaded_file.read())

            result = await run_in_threadpool(
                memory.add_file,
                tmp_path,
                uploaded_file.filename,
            )
            results.append(result)
        except EchoMemoryError as exc:
            logger.warning("Upload failed for %s: %s", uploaded_file.filename, exc)
            errors.append({"file": uploaded_file.filename, "error": str(exc)})
        except Exception as exc:
            logger.exception("Unexpected upload error for %s", uploaded_file.filename)
            errors.append({"file": uploaded_file.filename, "error": "Unexpected processing error."})
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    if not results and errors:
        raise HTTPException(status_code=400, detail=errors)

    return {"ok": True, "files": results, "errors": errors}


@app.post("/add_link")
async def add_link(payload: LinkRequest):
    try:
        result = await run_in_threadpool(memory.add_url, str(payload.url))
        return {"ok": True, **result}
    except EchoMemoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected URL indexing error")
        raise HTTPException(status_code=500, detail="Unexpected URL indexing error.") from exc


@app.post("/add_note")
async def add_note(payload: NoteRequest):
    try:
        result = await run_in_threadpool(memory.add_note, payload.text, payload.title)
        return {"ok": True, **result}
    except EchoMemoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected thought indexing error")
        raise HTTPException(status_code=500, detail="Unexpected thought indexing error.") from exc


@app.get("/notes")
async def list_notes():
    return {"ok": True, "notes": await run_in_threadpool(memory.list_notes)}


@app.get("/notes/{note_id}")
async def get_note(note_id: str):
    try:
        note = await run_in_threadpool(memory.get_note, note_id)
        return {"ok": True, "note": note}
    except EchoMemoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.put("/notes/{note_id}")
async def update_note(note_id: str, payload: NoteRequest):
    try:
        result = await run_in_threadpool(memory.update_note, note_id, payload.text, payload.title)
        return {"ok": True, **result}
    except EchoMemoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected thought update error")
        raise HTTPException(status_code=500, detail="Unexpected thought update error.") from exc


@app.delete("/notes/{note_id}")
async def delete_note(note_id: str):
    try:
        result = await run_in_threadpool(memory.delete_note, note_id)
        return {"ok": True, **result}
    except EchoMemoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected thought delete error")
        raise HTTPException(status_code=500, detail="Unexpected thought delete error.") from exc


@app.get("/notes/{note_id}/related")
async def related_notes(note_id: str, limit: int = 8):
    try:
        graph = await run_in_threadpool(memory.related_notes, note_id, limit)
        return {"ok": True, **graph}
    except EchoMemoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected related-notes error")
        raise HTTPException(status_code=500, detail="Unexpected related-notes error.") from exc


@app.post("/query")
async def query(payload: QueryRequest):
    try:
        result = await run_in_threadpool(
            memory.query,
            payload.question,
            payload.provider,
            payload.model,
            payload.k,
        )
        return {"ok": True, **result}
    except EchoMemoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected query error")
        raise HTTPException(status_code=500, detail="Unexpected query error.") from exc


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )
