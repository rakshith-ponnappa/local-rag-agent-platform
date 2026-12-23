import pytest
from fastapi.testclient import TestClient

import agent_platform.main as main
from agent_platform.embeddings import HashingEmbedder
from agent_platform.vector_store import LocalVectorStore, VectorRecord


@pytest.fixture
def prompts(monkeypatch) -> list[str]:
    """Load a two-chunk index and record the prompts sent to the model."""
    embedder = HashingEmbedder(dim=128)
    store = LocalVectorStore()
    store.add(
        [
            VectorRecord(cid, text, embedder.embed_one(text), {"source": source})
            for cid, text, source in [
                ("a1", "restart the monitoring agent on the node", "runbook.md"),
                ("a2", "sourdough bread needs a long cold proof", "recipes.md"),
            ]
        ]
    )
    sent: list[str] = []

    async def fake_generate(model: str, prompt: str, temperature: float) -> str:
        sent.append(prompt)
        return "Restart it [1]."

    monkeypatch.setattr(main, "embedder", embedder)
    monkeypatch.setattr(main, "vector_store", store)
    monkeypatch.setattr(main.llm_service, "generate", fake_generate)
    return sent


def test_grounded_chat_sends_context_and_returns_sources(prompts) -> None:
    response = TestClient(main.app).post(
        "/chat",
        json={"prompt": "how do I fix the monitoring agent?", "use_context": True, "top_k": 1},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "Restart it [1]."
    assert [source["chunk_id"] for source in body["sources"]] == ["a1"]
    assert "[1] (source: runbook.md)\nrestart the monitoring agent on the node" in prompts[0]
    assert "Question: how do I fix the monitoring agent?" in prompts[0]
    assert "sourdough" not in prompts[0]


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_grounded_chat_does_not_call_the_model_without_matches(prompts, mode) -> None:
    response = TestClient(main.app).post(
        "/chat", json={"prompt": "zebra", "use_context": True, "mode": mode}
    )
    assert response.status_code == 404
    assert prompts == []


def test_grounded_chat_returns_503_without_an_index(prompts, monkeypatch) -> None:
    monkeypatch.setattr(main, "vector_store", None)
    response = TestClient(main.app).post("/chat", json={"prompt": "hi", "use_context": True})
    assert response.status_code == 503
    assert prompts == []


def test_plain_chat_sends_the_prompt_unchanged(prompts) -> None:
    response = TestClient(main.app).post("/chat", json={"prompt": "hello"})
    assert response.status_code == 200
    assert prompts == ["hello"]
    assert "sources" not in response.json()
