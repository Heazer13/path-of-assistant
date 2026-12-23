from __future__ import annotations

import asyncio
from typing import get_args
from unittest.mock import patch

import pytest

import app.agent as agent
from app.app_settings import UiLanguage
from app.config import Settings

QUOTA_MSG = (
    "Individual quota reached. Please upgrade your subscription to increase your limits. "
    "Resets in 62h52m14s."
)


def _settings(**overrides) -> Settings:
    base = {"cli_provider": "agy", "cli_fallback_provider": "claude"}
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture(autouse=True)
def _clean_cooldowns():
    agent._quota_cooldowns.clear()
    yield
    agent._quota_cooldowns.clear()


def _run_chat(settings: Settings, script: dict, calls: list, which=None, mode: str = "auto") -> list[dict]:
    """Drive stream_poe2_chat with fake CLIs. ``script[provider]`` is a list of events to emit."""

    async def fake_cli_turn(**kwargs):
        calls.append((kwargs["provider"], kwargs["model"]))
        for ev in script[kwargs["provider"]]:
            yield ev

    async def _go() -> list[dict]:
        out = []
        with (
            patch("app.agent.get_settings", return_value=settings),
            patch("app.agent.shutil.which", side_effect=which or (lambda b: f"/bin/{b}")),
            patch("app.agent._run_cli_turn", side_effect=fake_cli_turn),
        ):
            async for ev in agent.stream_poe2_chat(
                history=[{"role": "user", "content": "Is Lightning Arrow good?"}], mode=mode
            ):
                out.append(ev)
        return out

    return asyncio.run(_go())


CLAUDE_OK = [
    {"type": "token", "text": "Yes, "},
    {"type": "token", "text": "it is."},
    {"type": "_turn_result", "conversation_id": "c-1", "response": "Yes, it is.", "streamed_any_delta": True},
]
AGY_QUOTA = [{"type": "_turn_error", "message": QUOTA_MSG, "streamed_any_delta": False}]


def test_agy_quota_falls_back_to_claude_and_then_skips_agy():
    calls: list = []
    s = _settings()
    events = _run_chat(s, {"agy": AGY_QUOTA, "claude": CLAUDE_OK}, calls)
    assert [c[0] for c in calls] == ["agy", "claude"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Yes, it is."
    assert any(e["type"] == "status" and "agy quota reached" in e["label"] for e in events)
    assert events[-1]["type"] == "done"
    assert not any(e["type"] == "error" for e in events)
    # Fallback announces its own model in the UI
    metas = [e for e in events if e["type"] == "meta"]
    assert metas[-1]["model"] == s.claude_auto_model and "fallback" in metas[-1]["route_reason"]

    # Next message: agy's model is cooling down until its quota resets, so claude answers directly
    calls.clear()
    events = _run_chat(s, {"agy": AGY_QUOTA, "claude": CLAUDE_OK}, calls)
    assert [c[0] for c in calls] == ["claude"]
    assert any(e["type"] == "status" and "resets in 62h52m" in e["label"] for e in events)


def test_cooldown_is_per_model_so_other_agy_models_keep_working():
    calls: list = []
    s = _settings()
    _run_chat(s, {"agy": AGY_QUOTA, "claude": CLAUDE_OK}, calls)  # auto model hits quota
    calls.clear()
    agy_ok = [{"type": "_turn_result", "conversation_id": "a-1", "response": "ok", "streamed_any_delta": False}]
    _run_chat(s, {"agy": agy_ok, "claude": CLAUDE_OK}, calls, mode="fast")
    assert calls == [("agy", s.agy_fast_model)]


def test_no_fallback_after_the_main_cli_already_streamed_text():
    calls: list = []
    partial = [
        {"type": "token", "text": "Half an answer"},
        {"type": "_turn_error", "message": "connection reset", "streamed_any_delta": True},
    ]
    events = _run_chat(_settings(), {"agy": partial, "claude": CLAUDE_OK}, calls)
    assert [c[0] for c in calls] == ["agy"]
    assert events[-1] == {"type": "error", "message": "connection reset"}


def test_without_fallback_the_error_is_shown_as_before():
    calls: list = []
    events = _run_chat(_settings(cli_fallback_provider=""), {"agy": AGY_QUOTA}, calls)
    assert [c[0] for c in calls] == ["agy"]
    assert events[-1] == {"type": "error", "message": QUOTA_MSG}


def test_missing_main_cli_binary_uses_the_fallback():
    calls: list = []
    events = _run_chat(
        _settings(), {"claude": CLAUDE_OK}, calls,
        which=lambda b: None if b == "agy" else f"/bin/{b}",
    )
    assert [c[0] for c in calls] == ["claude"]
    assert any(e["type"] == "status" and "`agy` CLI not found" in e["label"] for e in events)
    assert events[-1]["type"] == "done"


def test_quota_detection_and_reset_parsing():
    assert agent._is_quota_error(QUOTA_MSG)
    assert agent._is_quota_error("RESOURCE_EXHAUSTED (code 429)")
    assert agent._is_quota_error("You've hit your usage limit")
    assert not agent._is_quota_error("connection reset")
    assert agent._quota_cooldown_seconds(QUOTA_MSG) == 62 * 3600 + 52 * 60 + 14
    assert agent._quota_cooldown_seconds("Resets in 45m") == 45 * 60
    assert agent._quota_cooldown_seconds("quota reached") == agent.DEFAULT_QUOTA_COOLDOWN_S
    assert agent._quota_cooldown_seconds("Resets in 900h") == agent.MAX_QUOTA_COOLDOWN_S


def test_fallback_setting_ignores_same_or_unknown_provider():
    assert _settings().fallback_cli_provider() == "claude"
    assert _settings(cli_fallback_provider="agy").fallback_cli_provider() is None
    assert _settings(cli_fallback_provider="nope").fallback_cli_provider() is None
    assert _settings(cli_fallback_provider=" Claude ").fallback_cli_provider() == "claude"


def test_prompt_uses_each_clis_own_tool_names():
    claude = agent._build_system_prompt("wiki_only", "claude")
    assert "`Bash`" in claude and "`WebSearch`" in claude and "`WebFetch`" in claude
    assert "run_command" not in claude and "search_web" not in claude
    agy = agent._build_system_prompt("wiki_only", "agy")
    assert "`run_command`" in agy and "`search_web`" in agy and "`read_url_content`" in agy
    assert "{" not in agent._build_system_prompt("wiki_only", "goose").split("poe2_tool.py")[0][-5:]


def test_the_model_judges_the_answer_language_and_the_message_does_not_change_the_directive(monkeypatch):
    """German 'für' was once taken for Turkish: no guess about the language may reach the prompt."""
    monkeypatch.setattr(agent, "ui_language", lambda: "en")
    directive = agent._language_directive()
    for text in ("Kannst du mir gute neue Dagger für ca. 30 ex rausuchen?", "bu yay iyi mi", "このヘルメットは強いですか？"):
        fresh = agent._build_fresh_prompt([{"role": "user", "content": text}], "wiki_only", provider="claude")
        resumed = agent._build_resumed_prompt(text, context_changed=False, sources_mode="full")
        assert fresh.endswith(directive) and resumed.endswith(directive)
        assert "Turkish" not in fresh.split("## LATEST USER MESSAGE")[-1]


def test_ui_language_answers_a_message_without_words_and_words_the_apps_own_note(monkeypatch):
    assert set(agent._UI_LANGUAGE_NAMES) == set(agent._MALFORMED_TRADE_LINK_NOTES) == set(get_args(UiLanguage))
    monkeypatch.setattr(agent, "ui_language", lambda: "de")
    assert "answer in German" in agent._language_directive()
    for lang in agent._MALFORMED_TRADE_LINK_NOTES:
        assert "2" in agent._malformed_trade_link_note(2, lang)


