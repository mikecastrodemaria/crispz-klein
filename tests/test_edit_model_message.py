"""23/12/2026 (found on crispz-moss by Mike, same code here): the edit-readiness message
quoted BASE_REPO whatever checkpoint was selected, and the Edit model dropdown answered
"model set ... (applied on the next edit, saved)" for a value it ignored on the spot
(the editor IS the checkpoint of the Models tab). Both now name the model the next edit
really runs: cz_pipeline.effective_model_label."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cz_pipeline as P  # noqa: E402
import cz_ui  # noqa: E402


def test_the_edit_message_names_the_effective_checkpoint():
    saved = (P.ZIMAGE_TRANSFORMER, P.OMNI_MODEL, cz_ui._save_prefs_keys,
             getattr(P, "is_base_variant", None))
    try:
        cz_ui._save_prefs_keys = lambda d: None
        if hasattr(P, "is_base_variant"):
            P.is_base_variant = lambda repo=None: False   # the fake file has no header to read
        P.ZIMAGE_TRANSFORMER = "D:/ckpt/Some_File.safetensors"
        assert P.effective_model_label() == "Some_File.safetensors"
        assert cz_ui._current_model_label() == "Some_File.safetensors"
        msg = P.check_omni_available()
        assert "today `Some_File.safetensors`" in msg, msg
        assert P.BASE_REPO in msg and "single-file" in msg, msg   # the base lends VAE + encoder
        P.ZIMAGE_TRANSFORMER = None
        msg = P.check_omni_available()
        assert f"today `{P.BASE_REPO}`" in msg and "single-file" not in msg, msg
        note = cz_ui._ui_set_omni_model("someone/other-edit-model")
        assert note.startswith("Ignored") and "Models tab" in note, note
        assert P.OMNI_MODEL == P.BASE_REPO
        note = cz_ui._ui_set_omni_model(P.BASE_REPO)
        assert note.startswith("Edit model = the current checkpoint"), note
    finally:
        P.ZIMAGE_TRANSFORMER, P.OMNI_MODEL, cz_ui._save_prefs_keys = saved[:3]
        if saved[3] is not None:
            P.is_base_variant = saved[3]


def test_the_two_check_buttons_share_their_name():
    import gradio as gr
    demo = cz_ui.build_ui()
    labels = [getattr(b, "value", None) for b in demo.blocks.values() if isinstance(b, gr.Button)]
    assert labels.count("Check Omni model availability") == 2, labels
    assert "Check Omni availability" not in labels


if __name__ == "__main__":
    test_the_edit_message_names_the_effective_checkpoint()
    test_the_two_check_buttons_share_their_name()
    print("test_edit_model_message: OK")
