"""Tests for configuration helpers."""

import os
from evolution.core.config import get_dspy_lm_kwargs, apply_runtime_env_overrides


def test_get_dspy_lm_kwargs_empty(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    assert get_dspy_lm_kwargs() == {}


def test_get_dspy_lm_kwargs_prefers_openai_base_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "https://fallback.example.com/v1")
    assert get_dspy_lm_kwargs() == {
        "api_key": "test-key",
        "base_url": "https://example.com/v1",
    }


def test_get_dspy_lm_kwargs_uses_api_base_when_base_url_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://fallback.example.com/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_dspy_lm_kwargs() == {
        "base_url": "https://fallback.example.com/v1",
    }


def test_apply_runtime_env_overrides_sets_openai_and_openrouter(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    apply_runtime_env_overrides({
        "api_key": "secret-key",
        "base_url": "https://openrouter.ai/api/v1",
    })
    assert os.environ["OPENAI_API_KEY"] == "secret-key"
    assert os.environ["OPENROUTER_API_KEY"] == "secret-key"
    assert os.environ["OPENAI_BASE_URL"] == "https://openrouter.ai/api/v1"
    assert os.environ["OPENROUTER_BASE_URL"] == "https://openrouter.ai/api/v1"
