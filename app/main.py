"""FastAPI server: JSON API under /api and the web UI at /."""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from groq import APIError, AuthenticationError, GroqError, NotFoundError, RateLimitError
from pydantic import BaseModel, Field

from .config import settings
from .rag import answer_question
from .store import video_store
from .youtube import TranscriptError, extract_video_id

log = logging.getLogger("uvicorn.error")

app = FastAPI(title="YouTube Video RAG System", version="1.0.0")


class IngestRequest(BaseModel):
    url: str = Field(..., description="YouTube URL or 11-character video ID")


class IngestResponse(BaseModel):
    video_id: str
    title: str | None
    language: str
    chunks: int


class ChatRequest(BaseModel):
    video_id: str
    question: str = Field(..., min_length=1, max_length=2000)


class Source(BaseModel):
    text: str
    start: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


def _require_api_key() -> None:
    if not settings.groq_api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not set. Add it to the .env file and restart the server.",
        )


def _groq_error(exc: GroqError) -> HTTPException:
    if isinstance(exc, AuthenticationError):
        return HTTPException(status_code=500, detail="Groq rejected the API key. Check GROQ_API_KEY.")
    if isinstance(exc, RateLimitError):
        return HTTPException(status_code=429, detail="Groq rate limit reached. Wait a moment and try again.")
    if isinstance(exc, NotFoundError):
        return HTTPException(
            status_code=500,
            detail=f"Groq model '{settings.chat_model}' was not found. Set CHAT_MODEL in .env to a current model.",
        )
    log.exception("Groq request failed")
    detail = f"Groq request failed: {type(exc).__name__}"
    if isinstance(exc, APIError) and exc.message:
        detail += f" ({exc.message})"
    return HTTPException(status_code=502, detail=detail)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "api_key_configured": bool(settings.groq_api_key)}


@app.post("/api/videos", response_model=IngestResponse)
def ingest_video(req: IngestRequest) -> IngestResponse:
    video_id = extract_video_id(req.url)
    if not video_id:
        raise HTTPException(status_code=400, detail="That doesn't look like a valid YouTube link.")
    _require_api_key()
    try:
        info = video_store.ingest(video_id)
    except TranscriptError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return IngestResponse(**info.__dict__)


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    _require_api_key()
    store = video_store.get(req.video_id)
    if store is None:
        raise HTTPException(status_code=404, detail="This video hasn't been processed yet. Load it first.")
    try:
        result = answer_question(store, req.question.strip())
    except GroqError as exc:
        raise _groq_error(exc)
    return ChatResponse(**result)


# Serve the frontend last so /api routes take precedence.
app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="static")
