"""The RAG pipeline, ported from notebooks/rag_using_langchain.ipynb.

Indexing:   transcript -> chunks (with timestamps) -> local FastEmbed embeddings -> FAISS
Retrieval:  similarity search, top-k chunks
Generation: prompt (answer only from the transcript) -> Groq LLM -> string
"""

from functools import lru_cache

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_groq import ChatGroq
from pydantic import SecretStr

from .config import settings
from .youtube import Snippet

PROMPT = PromptTemplate(
    template="""You are a helpful assistant that answers questions about a YouTube video.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

Transcript context:
{context}

Question: {question}
""",
    input_variables=["context", "question"],
)


@lru_cache(maxsize=1)
def get_embeddings() -> FastEmbedEmbeddings:
    # The model is downloaded once (~70 MB) on first use, then cached.
    return FastEmbedEmbeddings(model_name=settings.embedding_model)


def get_llm() -> ChatGroq:
    return ChatGroq(
        model=settings.chat_model,
        temperature=settings.temperature,
        api_key=SecretStr(settings.groq_api_key),
    )


def build_chunks(
    snippets: list[Snippet], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Group transcript snippets into ~chunk_size-character chunks with overlap.

    Unlike a plain text splitter, this keeps the start time of each chunk so the
    UI can link answers back to the moment in the video.
    """
    docs: list[Document] = []
    n = len(snippets)
    i = 0
    while i < n:
        parts: list[str] = []
        length = 0
        j = i
        while j < n and (length < chunk_size or not parts):
            parts.append(snippets[j].text)
            length += len(snippets[j].text) + 1
            j += 1
        docs.append(
            Document(
                page_content=" ".join(parts),
                metadata={"start": snippets[i].start, "chunk": len(docs)},
            )
        )
        if j >= n:
            break
        # Step back far enough to repeat ~chunk_overlap characters,
        # but always move forward by at least one snippet.
        k, back = j, 0
        while k > i + 1 and back < chunk_overlap:
            k -= 1
            back += len(snippets[k].text) + 1
        i = k
    return docs


def build_index(snippets: list[Snippet]) -> tuple[FAISS, int]:
    chunks = build_chunks(snippets, settings.chunk_size, settings.chunk_overlap)
    store = FAISS.from_documents(chunks, get_embeddings())
    return store, len(chunks)


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _prompt_inputs(x: dict) -> dict:
    return {"context": format_docs(x["docs"]), "question": x["question"]}


def build_chain(store: FAISS):
    """parallel(retrieve, passthrough) -> prompt -> llm -> parser, also returning the docs."""
    retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": settings.top_k})
    answer_chain = (
        RunnableLambda(_prompt_inputs)
        | PROMPT
        | get_llm()
        | StrOutputParser()
    )
    return RunnableParallel(docs=retriever, question=RunnablePassthrough()).assign(
        answer=answer_chain
    )


def answer_question(store: FAISS, question: str) -> dict:
    result = build_chain(store).invoke(question)
    sources = sorted(
        (
            {"text": d.page_content, "start": float(d.metadata.get("start", 0))}
            for d in result["docs"]
        ),
        key=lambda s: s["start"],
    )
    return {"answer": result["answer"], "sources": sources}
