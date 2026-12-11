"""API tests: no real LLM, run_agent is replaced with a stub."""
import pytest
from fastapi.testclient import TestClient

import api

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("APP_API_KEY", "secret")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_chat_requires_key():
    assert client.post("/chat", json={"task": "hi"}).status_code == 401
    r = client.post("/chat", json={"task": "hi"}, headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_chat_ok(monkeypatch):
    monkeypatch.setattr(api, "run_agent", lambda task, verbose=False: f"echo:{task}")
    r = client.post("/chat", json={"task": "hi"}, headers={"X-API-Key": "secret"})
    assert r.status_code == 200 and r.json()["answer"] == "echo:hi"


def test_chat_validates_input():
    r = client.post("/chat", json={"task": ""}, headers={"X-API-Key": "secret"})
    assert r.status_code == 422


def test_chat_llm_failure_returns_502(monkeypatch):
    def boom(task, verbose=False):
        raise RuntimeError("provider down")
    monkeypatch.setattr(api, "run_agent", boom)
    r = client.post("/chat", json={"task": "hi"}, headers={"X-API-Key": "secret"})
    assert r.status_code == 502
