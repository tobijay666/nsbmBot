"""Unit tests for the Virtual Face mode toggle and voice-only UI (TDD)."""

from pathlib import Path

import pytest

WEB_DIR = Path(__file__).resolve().parents[2] / "services" / "web"


@pytest.mark.unit
def test_html_contains_mode_toggle_and_virtual_face_stage() -> None:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="mode-toggle"' in html
    assert 'id="face-stage"' in html
    assert 'id="face-avatar"' in html
    assert 'id="face-mouth"' in html
    assert 'id="face-status"' in html
    assert 'id="face-talk-btn"' in html
    assert 'id="face-subtitle"' in html
    assert 'id="face-mouth-open"' in html
    assert 'id="face-starters"' in html


@pytest.mark.unit
def test_css_defines_face_states_and_toggle_styles() -> None:
    css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
    assert ".face-stage" in css
    assert ".face-avatar.listening" in css
    assert ".face-avatar.thinking" in css
    assert ".face-avatar.speaking" in css
    assert ".face-starter-pill" in css
    assert ".lipsync-active" in css


@pytest.mark.unit
def test_js_implements_mode_toggle_and_face_state_machine() -> None:
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    assert "mode-toggle" in js
    assert "face-stage" in js
    assert "face-talk-btn" in js
    assert "setFaceState" in js
    assert "speaking" in js
    assert "listening" in js
    assert "thinking" in js
    assert "attachAudioLipSync" in js
    assert "computeVoiceLevel" in js
    assert "askFacePrompt" in js
    assert "scheduleKioskIdleReset" in js
