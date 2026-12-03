"""YouTube helpers: parse video IDs, fetch transcripts and titles."""

import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import httpx
from youtube_transcript_api import (
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


class TranscriptError(Exception):
    """Raised when a transcript cannot be obtained; the message is user-facing."""


@dataclass
class Snippet:
    text: str
    start: float


def extract_video_id(value: str) -> str | None:
    """Return the 11-character video ID from a YouTube URL or bare ID."""
    value = (value or "").strip()
    if _ID_RE.match(value):
        return value

    if not value.startswith(("http://", "https://")):
        value = "https://" + value
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    parts = [p for p in parsed.path.split("/") if p]

    candidate = None
    if host == "youtu.be" and parts:
        candidate = parts[0]
    elif host in ("youtube.com", "music.youtube.com", "youtube-nocookie.com"):
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        elif len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
            candidate = parts[1]

    if candidate and _ID_RE.match(candidate):
        return candidate
    return None


def fetch_transcript(video_id: str, languages: list[str]) -> tuple[list[Snippet], str]:
    """Fetch a transcript, preferring `languages`, else any available one.

    Returns (snippets, language_code).
    """
    api = YouTubeTranscriptApi()
    try:
        transcripts = api.list(video_id)
        try:
            transcript = transcripts.find_transcript(languages)
        except NoTranscriptFound:
            # Fall back to whatever exists (manual first, then auto-generated).
            transcript = next(iter(transcripts))
        fetched = transcript.fetch()
    except TranscriptsDisabled:
        raise TranscriptError("Captions are disabled for this video.")
    except VideoUnavailable:
        raise TranscriptError("This video is unavailable.")
    except StopIteration:
        raise TranscriptError("No transcript is available for this video.")
    except CouldNotRetrieveTranscript as exc:
        name = type(exc).__name__
        if name in ("RequestBlocked", "IpBlocked"):
            raise TranscriptError(
                "YouTube is blocking transcript requests from this server's IP. "
                "Try again later or from a different network."
            )
        raise TranscriptError(f"Could not retrieve the transcript ({name}).")

    snippets = [
        Snippet(text=s.text.replace("\n", " ").strip(), start=float(s.start))
        for s in fetched
        if s.text and s.text.strip()
    ]
    if not snippets:
        raise TranscriptError("The transcript for this video is empty.")
    return snippets, transcript.language_code


def get_title(video_id: str) -> str | None:
    """Look up the video title via YouTube's public oEmbed endpoint."""
    try:
        resp = httpx.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json().get("title")
    except (httpx.HTTPError, ValueError):
        pass
    return None
