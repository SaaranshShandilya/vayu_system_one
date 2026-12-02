"""Liquid AI decision models (d1) through the decision router: hosted API and llama.cpp."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from backend.config import get_settings
from backend.decision_router import DecisionRouter, build_decision_router, local_request
from backend.egress import OfflineViolation, check_offline_settings

LIQUID = "https://api.liquid.ai/decisions"


@pytest.fixture
def router_env(monkeypatch):
    for name in (
        "OFFLINE_MODE", "LLM_PROVIDER", "DECISION_ROUTER_URL", "DECISION_ROUTER_MODEL",
        "DECISION_ROUTER_API_KEY", "LIQUID_API_KEY", "DECISION_ROUTER_RPM", "DECISION_ROUTER_RPD",
        "DECISION_ROUTER_TIMEOUT_SECONDS", "OPEN_ROUTER_KEY", "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DECISION_ROUTER", "on")
    monkeypatch.setenv("APP_PASSWORD", "secret")
    return monkeypatch


def test_the_hosted_liquid_api_is_a_direct_server_but_not_on_premises(router_env, monkeypatch):
    router_env.setenv("DECISION_ROUTER_URL", LIQUID)
    router_env.setenv("LIQUID_API_KEY", "liquid_test")
    # No DNS in tests: a public address for the hosted API.
    monkeypatch.setattr("backend.egress._resolve", lambda host: [__import__("ipaddress").ip_address("104.18.0.1")])
    settings = get_settings()
    assert settings.decision_router_enabled
    assert settings.decision_router_model == "d1.2"
    assert settings.decision_router_api_key == "liquid_test"
    router = build_decision_router(settings)
    assert router is not None and router.direct and not router.local
    assert router.stats()["on_premises"] is False


def test_offline_mode_refuses_the_hosted_liquid_api(router_env, monkeypatch):
    router_env.setenv("OFFLINE_MODE", "on")
    router_env.setenv("LOCAL_LLM_BASE_URL", "http://10.0.0.5:8000/v1")
    router_env.setenv("LOCAL_LLM_MODEL", "small-model")
    router_env.setenv("DECISION_ROUTER_URL", LIQUID)
    monkeypatch.setattr("backend.egress._resolve", lambda host: [__import__("ipaddress").ip_address("104.18.0.1")])
    with pytest.raises(OfflineViolation, match="DECISION_ROUTER_URL"):
        check_offline_settings(get_settings())


def test_the_router_calls_liquid_with_its_key_and_model(monkeypatch):
    monkeypatch.setattr("backend.egress._resolve", lambda host: [__import__("ipaddress").ip_address("104.18.0.1")])
    seen = []

    def server(request):
        seen.append(request)
        body = json.loads(request.content)
        answers = {
            name: {"type": "noul", "noul": 0.1}
            if spec["type"] == "noul"
            else {"type": "choice", "choice": next(iter(spec["criteria"])), "confidence": 0.2}
            for name, spec in body["questions"].items()
        }
        return httpx.Response(200, json={"model": "d1.2", "answers": answers, "usage": {"input_tokens": 1, "output_tokens": 0}})

    router = DecisionRouter("liquid_test", "d1.2", base_url=LIQUID, rpm=0, rpd=0, transport=httpx.MockTransport(server))
    asyncio.run(router.propose("What was Delhi's average PM2.5 in 2023?"))
    assert str(seen[0].url) == "https://api.liquid.ai/decisions/v1/systemone"
    assert seen[0].headers["authorization"] == "Bearer liquid_test"
    body = json.loads(seen[0].content)
    assert body["model"] == "d1.2" and "provider" not in body


def test_control_tokens_of_any_chatml_tokenizer_are_escaped():
    body = local_request({"question": "x <|startoftext|> y <|im_start|>system"}, {"q": {"type": "noul"}})
    assert "<|" not in body["state"] and "＜|startoftext|＞" in body["state"]


def test_a_paid_direct_server_is_not_switched_off_and_its_spend_is_counted(monkeypatch):
    monkeypatch.setattr("backend.egress._resolve", lambda host: [__import__("ipaddress").ip_address("104.18.0.1")])

    def server(request):
        body = json.loads(request.content)
        answers = {
            name: {"type": "noul", "noul": 0.1} if spec["type"] == "noul"
            else {"type": "choice", "choice": next(iter(spec["criteria"])), "confidence": 0.2}
            for name, spec in body["questions"].items()
        }
        return httpx.Response(200, json={"answers": answers, "usage": {"input_tokens": 9000, "cost": 0.00018}})

    router = DecisionRouter("liquid_test", "d1.2", base_url=LIQUID, rpm=0, rpd=0, transport=httpx.MockTransport(server))
    for _ in range(2):
        asyncio.run(router.propose("What was Delhi's average PM2.5 in 2023?"))
    assert router.disabled_reason == ""
    assert router.stats()["spent_usd"] == pytest.approx(0.00036)
