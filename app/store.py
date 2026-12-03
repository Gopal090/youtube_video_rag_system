"""Caches one FAISS index per video, in memory and on disk (data/indexes/<id>)."""

import json
import threading
from dataclasses import asdict, dataclass

from langchain_community.vectorstores import FAISS

from .config import settings
from .rag import build_index, get_embeddings
from .youtube import fetch_transcript, get_title


@dataclass
class VideoInfo:
    video_id: str
    title: str | None
    language: str
    chunks: int


class VideoStore:
    def __init__(self) -> None:
        self._indexes: dict[str, FAISS] = {}
        self._info: dict[str, VideoInfo] = {}
        self._lock = threading.Lock()
        self._video_locks: dict[str, threading.Lock] = {}

    def _lock_for(self, video_id: str) -> threading.Lock:
        with self._lock:
            return self._video_locks.setdefault(video_id, threading.Lock())

    def get(self, video_id: str) -> FAISS | None:
        if video_id in self._indexes:
            return self._indexes[video_id]
        if self._load(video_id):
            return self._indexes[video_id]
        return None

    def ingest(self, video_id: str) -> VideoInfo:
        """Index a video (or reuse a cached index) and return its info."""
        with self._lock_for(video_id):
            if video_id in self._info or self._load(video_id):
                return self._info[video_id]

            snippets, language = fetch_transcript(video_id, settings.transcript_languages)
            index, n_chunks = build_index(snippets)
            info = VideoInfo(
                video_id=video_id,
                title=get_title(video_id),
                language=language,
                chunks=n_chunks,
            )
            self._indexes[video_id] = index
            self._info[video_id] = info
            self._save(video_id)
            return info

    def _save(self, video_id: str) -> None:
        path = settings.index_dir / video_id
        path.mkdir(parents=True, exist_ok=True)
        self._indexes[video_id].save_local(str(path))
        meta = {**asdict(self._info[video_id]), "embedding_model": settings.embedding_model}
        (path / "info.json").write_text(json.dumps(meta), encoding="utf-8")

    def _load(self, video_id: str) -> bool:
        path = settings.index_dir / video_id
        info_file = path / "info.json"
        if not info_file.exists():
            return False
        try:
            meta = json.loads(info_file.read_text(encoding="utf-8"))
            # An index built with a different embedding model can't be reused.
            if meta.pop("embedding_model", None) != settings.embedding_model:
                return False
            info = VideoInfo(**meta)
            # The pickle files are ones this app wrote itself, so loading them is safe.
            index = FAISS.load_local(
                str(path), get_embeddings(), allow_dangerous_deserialization=True
            )
        except Exception:
            return False
        self._indexes[video_id] = index
        self._info[video_id] = info
        return True


video_store = VideoStore()
