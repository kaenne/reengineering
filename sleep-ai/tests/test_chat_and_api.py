"""Regression tests for SleepAI chat engine, LLM fallback, auth, and REST API."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from sleep_ai.api import create_app
from sleep_ai.chat_engine import (
    KnowledgeBaseMatcher,
    LLMChatClient,
    SleepChatService,
    build_llm_messages,
)
from sleep_ai.config import Settings, verify_internal_token
from sleep_ai.predictor import SleepPredictor


@pytest.fixture()
def test_client() -> TestClient:
    base_dir = Path(__file__).resolve().parent.parent
    cfg = Settings(
        base_dir=base_dir,
        internal_api_token="sleepai-ci-secret-token",
        anthropic_api_key="",
        llm_model="claude-haiku-4-5-20251001",
        knowledge_base_path=base_dir / "knowledge_base.json",
    )
    predictor = SleepPredictor.from_directory(base_dir)
    chat_svc = SleepChatService(
        kb=KnowledgeBaseMatcher.from_json(cfg.knowledge_base_path),
        llm=LLMChatClient(client=None, model=cfg.llm_model),
    )
    app = create_app(settings=cfg, predictor=predictor, chat_service=chat_svc)
    return TestClient(app)


def test_verify_internal_token_modes() -> None:
    assert verify_internal_token("", "") is True
    assert verify_internal_token("", "secret") is False
    assert verify_internal_token("wrong", "secret") is False
    assert verify_internal_token("secret", "secret") is True


def test_kb_matcher_exact_fuzzy_and_fallback() -> None:
    kb = KnowledgeBaseMatcher(
        topics={
            "insomnia": {"keywords": ["бессонница", "не могу уснуть"], "responses": ["CBT-I tip"]},
            "stress": {"keywords": ["стресс", "тревога"], "responses": ["4-7-8 breathing"]},
        },
        follow_ups=["Tell me more."],
    )
    assert kb.find_matching_topics("У меня бессонница и стресс") == ["insomnia", "stress"]
    assert "---" in kb.reply("бессонница и стресс")
    # Fuzzy match for typo / inflection
    assert kb.find_matching_topics("сильно стрессую вечером") == ["stress"]
    assert kb.reply("просто привет") == "Tell me more."
    # Missing JSON graceful fallback
    missing_kb = KnowledgeBaseMatcher.from_json(Path("does_not_exist_kb.json"))
    assert missing_kb.topics == {}


def test_llm_client_message_builder_and_graceful_fallback() -> None:
    history = [{"role": "user", "content": f"msg {i}"} for i in range(10)]
    built = build_llm_messages("Need sleep help", "6h sleep", history)
    assert len(built) == 7  # last 6 history items + current prompt
    assert "[Данные пользователя: 6h sleep]" in built[-1]["content"]

    fake_api = SimpleNamespace(
        messages=SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(
                content=[SimpleNamespace(type="text", text="Mock Claude coaching reply")]
            )
        )
    )
    llm_ok = LLMChatClient(client=fake_api, model="test-model")
    svc = SleepChatService(KnowledgeBaseMatcher({}, ["KB fallback"]), llm_ok)
    assert svc.respond("How to sleep better?") == "Mock Claude coaching reply"
    assert "Write your question" in svc.respond("   ")

    # Broken LLM falls back gracefully to KB
    def _raise_api_error(**_kw):
        raise RuntimeError("API 503")

    broken_api = SimpleNamespace(messages=SimpleNamespace(create=_raise_api_error))
    svc_fallback = SleepChatService(
        KnowledgeBaseMatcher({}, ["KB fallback"]),
        LLMChatClient(client=broken_api, model="test-model"),
    )
    assert svc_fallback.respond("Help") == "KB fallback"


def test_api_health_root_auth_predict_and_chat(test_client: TestClient) -> None:
    assert test_client.get("/").status_code == 200
    h = test_client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"
    assert h.json()["model_loaded"] is True

    # Missing / wrong X-Internal-Token -> 401
    unauth = test_client.post(
        "/predict",
        json={"sleepDuration": 7.5, "stressLevel": 4, "heartRate": 65},
    )
    assert unauth.status_code == 401

    headers = {"X-Internal-Token": "sleepai-ci-secret-token"}
    pred = test_client.post(
        "/predict",
        headers=headers,
        json={"sleepDuration": 7.5, "stressLevel": 4, "heartRate": 65, "language": "en"},
    )
    assert pred.status_code == 200
    body = pred.json()
    assert 0.0 <= body["predictedQuality"] <= 100.0
    assert body["modelVersion"] == "2.2.0"

    chat_resp = test_client.post(
        "/chat",
        headers=headers,
        json={"message": "Как справиться со стрессом перед сном?"},
    )
    assert chat_resp.status_code == 200
    assert len(chat_resp.json()["reply"]) > 10
