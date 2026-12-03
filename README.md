# YouTube Video RAG System

Ask questions about any YouTube video. Paste a link, the app indexes the video's transcript, and you can chat with it. Answers come **only** from what is said in the video, and each answer links back to the moments it came from. Click a timestamp to jump the embedded player there.

Built with **LangChain**, **FAISS**, **Groq** and **FastAPI**, with a plain HTML/CSS/JS frontend. Embeddings run locally, so the only key you need is a free Groq API key.

## Features

- Paste any YouTube URL format (`watch?v=`, `youtu.be`, `shorts`, `embed`) or a bare video ID
- Transcript fetched with `youtube-transcript-api`; prefers English and falls back to any available language
- Timestamp-aware chunking, so every retrieved chunk knows where it occurs in the video
- Local embeddings with FastEmbed (`BAAI/bge-small-en-v1.5`, no API key, downloaded once on first use) stored in a FAISS vector index
- Fast answers from Groq (`openai/gpt-oss-120b` by default), grounded strictly in the retrieved transcript ("I don't know" when the context is insufficient)
- Sources panel under each answer with clickable timestamps that seek the embedded player
- Indexes are saved to disk (`data/indexes/<video_id>`), so a video is embedded only once
- Clear error messages for invalid links, videos without captions, YouTube IP blocks, Groq rate limits and missing or invalid API keys

## How it works

```mermaid
flowchart LR
    A[YouTube URL] --> B[Fetch transcript]
    B --> C[Chunk 1000 chars / 200 overlap<br/>+ start timestamps]
    C --> D[FastEmbed embeddings<br/>local, no key]
    D --> E[(FAISS index)]
    Q[User question] --> R[Retriever top-k = 4]
    E --> R
    R --> P[Prompt: answer only from context]
    P --> L[Groq LLM]
    L --> O[Answer + timestamped sources]
```

1. **Indexing**: transcript → chunks → local embeddings → FAISS
2. **Retrieval**: similarity search for the 4 most relevant chunks
3. **Augmentation**: chunks inserted into a prompt that restricts the model to the transcript
4. **Generation**: the Groq-hosted LLM answers; the chunks are returned as sources

The LangChain chain mirrors the original notebook: `RunnableParallel(retriever, passthrough) | prompt | llm | StrOutputParser`.

## Project structure

```
├── app/
│   ├── main.py        # FastAPI app: API routes + serves the frontend
│   ├── rag.py         # chunking, FAISS index, LangChain RAG chain
│   ├── store.py       # per-video index cache (memory + disk)
│   ├── youtube.py     # video ID parsing, transcript + title fetching
│   └── config.py      # settings from .env
├── static/
│   ├── index.html     # UI
│   ├── styles.css
│   └── app.js         # API calls, chat, YouTube player control
├── notebooks/
│   └── rag_using_langchain.ipynb   # the original step-by-step prototype
├── requirements.txt
└── .env.example
```

## Getting started

**Requirements:** Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/Gopal090/youtube_video_rag_system.git
cd youtube_video_rag_system

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

Create your `.env` file from the example and add your key:

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

```
GROQ_API_KEY=gsk_...
```

Run the server:

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000**, paste a YouTube link, and start asking questions. The first video takes a little longer while the embedding model (~70 MB) downloads.

## API

| Method | Path          | Body                                  | Returns                                       |
|--------|---------------|---------------------------------------|-----------------------------------------------|
| GET    | `/api/health` | –                                     | `{status, api_key_configured}`                |
| POST   | `/api/videos` | `{"url": "<youtube url or id>"}`      | `{video_id, title, language, chunks}`         |
| POST   | `/api/chat`   | `{"video_id": "...", "question": "..."}` | `{answer, sources: [{text, start}]}`       |

Interactive docs are available at **http://localhost:8000/docs**.

## Configuration

All settings are optional except the API key. See `.env.example`.

| Variable               | Default                  |
|------------------------|--------------------------|
| `GROQ_API_KEY`         | required                 |
| `CHAT_MODEL`           | `openai/gpt-oss-120b` (any current [Groq model](https://console.groq.com/docs/models)) |
| `EMBEDDING_MODEL`      | `BAAI/bge-small-en-v1.5` (any [FastEmbed model](https://qdrant.github.io/fastembed/examples/Supported_Models/)) |
| `TEMPERATURE`          | `0.2`                    |
| `CHUNK_SIZE`           | `1000`                   |
| `CHUNK_OVERLAP`        | `200`                    |
| `TOP_K`                | `4`                      |
| `TRANSCRIPT_LANGUAGES` | `en` (comma-separated)   |

## Limitations

- Only works for videos that have captions (manual or auto-generated).
- YouTube sometimes blocks transcript requests from cloud server IPs; running locally usually works.
- Answers are based only on the spoken transcript, not on visuals.
- Groq retires models from time to time. If you see a "model not found" error, set `CHAT_MODEL` in `.env` to a current model.

## Author

**Gopal Kaushik**: [GitHub](https://github.com/Gopal090) | [LinkedIn](https://www.linkedin.com/in/gopal-kaushik-36b89a26b/) | [Portfolio](https://gopal090.github.io)
