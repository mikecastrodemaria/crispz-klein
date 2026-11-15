"""The 'Output size from Settings' checkbox of the Reference (Omni) tab (ported from
crispz-moss, 2026-11-15).

Off (the default) an edit follows Ref 1: generate_omni gets honor_size=False and the
Settings width / height are ignored, the historical behaviour. On, the UI passes
honor_size=True and the Settings size reaches the pipe. The switch is said once per
change and remembered in preferences.json. The family protocol keeps its own rule (an
explicit size per spec, see test_protocol_size.py) and never reads this flag.
CPU, no model: the pipe is a stub that records what it is called with.
"""
import os
import sys

import pytest  # noqa: F401  (run through pytest: the tests take the monkeypatch fixture)
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_pipeline as P  # noqa: E402
import cz_ui  # noqa: E402


def test_the_switch_is_said_once_and_remembered(monkeypatch):
    lines, saved = [], []
    monkeypatch.setattr(P, "_log", lambda m: lines.append(str(m)))
    monkeypatch.setattr(cz_ui, "_save_prefs_keys", lambda d: saved.append(dict(d)))
    monkeypatch.setattr(P, "EDIT_SIZE_FROM_SETTINGS", False)

    cz_ui._ui_set_edit_size(True)
    assert P.EDIT_SIZE_FROM_SETTINGS is True and saved == [{"edit_size_from_settings": True}]
    said = [m for m in lines if "edit output size" in m]
    assert len(said) == 1 and "Settings" in said[0]

    cz_ui._ui_set_edit_size(True)                      # unchanged: nothing said
    assert len([m for m in lines if "edit output size" in m]) == 1
    assert saved[-1] == {"edit_size_from_settings": True}

    cz_ui._ui_set_edit_size(False)
    said = [m for m in lines if "edit output size" in m]
    assert P.EDIT_SIZE_FROM_SETTINGS is False and len(said) == 2 and "Ref 1" in said[1]


def test_generate_omni_passes_the_size_only_when_asked(monkeypatch):
    """honor_size=False: no width / height reach the pipe (it follows the input);
    honor_size=True: the Settings size does, rounded to the model's multiple."""
    calls = []

    class _Out:
        images = [Image.new("RGB", (8, 8))]

    def fake_call(pipe, **kw):
        calls.append(kw)
        return _Out()

    monkeypatch.setattr(P, "get_pipe", lambda kind: object())
    monkeypatch.setattr(P, "_apply_edit_loras", lambda pipe: None)
    monkeypatch.setattr(P, "_set_slicing", lambda *a, **k: None)
    monkeypatch.setattr(P, "_qwen_call", fake_call)
    monkeypatch.setattr(P, "_log", lambda m: None)
    monkeypatch.setattr(P, "EDIT_SPEED", None, raising=False)
    r1 = Image.new("RGB", (64, 48), (200, 30, 30))

    P.generate_omni([r1], "x", "", 1024, 768, 1, 7)
    assert "width" not in calls[-1] and "height" not in calls[-1]
    P.generate_omni([r1], "x", "", 1024, 768, 1, 7, honor_size=True)
    assert (calls[-1]["width"], calls[-1]["height"]) == (1024, 768)


def test_the_tab_offers_the_checkbox_unticked(monkeypatch):
    import gradio as gr
    monkeypatch.setattr(P, "EDIT_SIZE_FROM_SETTINGS", False)
    demo = cz_ui.build_ui()
    boxes = [b for b in demo.blocks.values()
             if isinstance(b, gr.Checkbox) and b.label == "Output size from Settings"]
    assert len(boxes) == 1 and boxes[0].value is False and "Ref 1" in boxes[0].info
