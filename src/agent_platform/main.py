import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from agent_platform.embeddings import HashingEmbedder
from agent_platform.grounding import build_grounded_prompt
from agent_platform.hybrid_search import Retriever, SearchMode
from agent_platform.llm_service import (
    EmptyModelResponseError,
    LLMServiceError,
    OllamaService,
)
from agent_platform.vector_store import LocalVectorStore, SearchResult


class ChatRequest(BaseModel):
    model: str = Field(default="mistral")
    prompt: str = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    use_context: bool = Field(default=False, description="Answer from retrieved chunks")
    top_k: int = Field(default=3, ge=1, le=20)
    mode: SearchMode = "hybrid"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    mode: SearchMode = "vector"


class SearchHit(BaseModel):
    chunk_id: str
    text: str
    score: float
    source: str


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]


class ChatResponse(BaseModel):
    model: str
    response: str
    # Only present when use_context is true. sources[0] is cited as [1].
    sources: list[SearchHit] | None = None


app = FastAPI(title="Agent Platform API", version="0.1.0")
llm_service = OllamaService()

# Retrieval components. The embedder must match the one used at indexing time.
embedder = HashingEmbedder()
_index_file = Path(os.getenv("INDEX_FILE", "artifacts/index.json"))
vector_store: LocalVectorStore | None = (
    LocalVectorStore.load(_index_file) if _index_file.exists() else None
)


_retriever: Retriever | None = None


def _retrieve(query: str, top_k: int, mode: SearchMode) -> list[SearchResult]:
    global _retriever
    if vector_store is None or len(vector_store) == 0:
        raise HTTPException(
            status_code=503,
            detail="Vector index is empty. Run agent_platform.index_corpus first.",
        )
    # Keep the retriever between requests so the keyword index is built once.
    retriever = _retriever
    if (
        retriever is None
        or retriever.store is not vector_store
        or retriever.embedder is not embedder
    ):
        retriever = _retriever = Retriever(vector_store, embedder)
    return retriever.search(query, top_k=top_k, mode=mode)


def _to_hits(results: list[SearchResult]) -> list[SearchHit]:
    return [
        SearchHit(
            chunk_id=result.chunk_id,
            text=result.text,
            score=result.score,
            source=str(result.metadata.get("source", "")),
        )
        for result in results
    ]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    return SearchResponse(
        query=req.query, hits=_to_hits(_retrieve(req.query, req.top_k, req.mode))
    )


@app.post("/chat", response_model=ChatResponse, response_model_exclude_none=True)
async def chat(req: ChatRequest) -> ChatResponse:
    prompt = req.prompt
    sources: list[SearchHit] | None = None
    if req.use_context:
        retrieved = await run_in_threadpool(_retrieve, req.prompt, req.top_k, req.mode)
        # Vector search always fills top_k, so drop chunks that do not match at all.
        results = [result for result in retrieved if result.score > 0.0]
        if not results:
            raise HTTPException(status_code=404, detail="No indexed chunk matches the prompt.")
        prompt = build_grounded_prompt(req.prompt, results)
        sources = _to_hits(results)

    try:
        text = await llm_service.generate(
            model=req.model,
            prompt=prompt,
            temperature=req.temperature,
        )
    except EmptyModelResponseError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(model=req.model, response=text, sources=sources)
