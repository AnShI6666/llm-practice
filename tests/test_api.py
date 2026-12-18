"""API 层测试：不联网、不花钱。"""
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from core.exceptions import LLMError
from core.models import Citation, RagAnswer


class FakePipeline:
    """假的 RAGPipeline，只返回固定结果。"""

    def answer(self, question: str) -> RagAnswer:
        if question == "触发错误":
            raise LLMError("上游详情 secret")
        return RagAnswer(
            question=question,
            answer="测试回答 [1]",
            citations=[
                Citation(
                    marker=1,
                    chunk_id="chunk-1",
                    doc_id="test_doc",
                    start_char=0,
                    end_char=4,
                    quote="测试引用",
                )
            ],
            abstained=False,
            invalid_markers=[],
            prompt_tokens=12,
            completion_tokens=3,
            latency_ms=10,
        )


@pytest.fixture
def client(monkeypatch):
    # 启动时不加载真实索引，也不花钱
    monkeypatch.setattr(main_module, "build_pipeline", lambda: FakePipeline())
    monkeypatch.setattr(main_module, "count_chunks", lambda: 2)
    monkeypatch.setattr(main_module, "rebuild", lambda: None)

    with TestClient(main_module.app,
    raise_server_exceptions=False,) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "index_loaded": True,
        "n_chunks": 2,
    }


def test_ask(client):
    response = client.post("/ask", json={"question": "测试问题"})
    assert response.status_code == 200

    data = response.json()
    assert data["question"] == "测试问题"
    assert data["answer"] == "测试回答 [1]"
    assert data["abstained"] is False
    assert data["citations"][0]["marker"] == 1
    assert data["citations"][0]["quote"] == "测试引用"
    assert data["prompt_tokens"] == 12
    assert data["completion_tokens"] == 3
    assert data["latency_ms"] == 10


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
    ],
)
def test_invalid_question(client, payload):
    response = client.post("/ask", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_llm_error_is_masked(client):
    response = client.post("/ask", json={"question": "触发错误"})
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "LLM_UNAVAILABLE"
    assert "上游详情" not in response.text
    assert "secret" not in response.text


def test_index_rebuild(client):
    response = client.post("/index")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_index_conflict_returns_409(client):
    lock = main_module.app.state.lock
    assert lock.acquire(blocking=False)
    try:
        response = client.post("/index")
    finally:
        lock.release()

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "HTTP_ERROR"


def test_root_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"