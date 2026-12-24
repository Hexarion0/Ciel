"""Selecting the ONNX Turbo backend: worker wiring, protocol, and doctor checks."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ciel.audio.chatterbox_worker import ChatterboxTurboWorker, ChatterboxWorkerError
from ciel.audio.tts import TextToSpeech
from ciel.config import AudioConfig, Settings


def onnx_profile(tmp_path, *, conditioning=True):
    import ciel.paths as paths

    profiles = tmp_path / "profiles"
    profile = profiles / "ciel" / "voice.json"
    profile.parent.mkdir(parents=True)
    data = json.loads(paths.voice_profile_path("ciel").read_text(encoding="utf-8"))
    transcript = tmp_path / "reference.txt"
    transcript.write_text("Reference words.", encoding="utf-8")
    data["reference_transcript"] = str(transcript)
    data.pop("onnx_conditioning", None)
    if conditioning:
        data["onnx_conditioning"] = str(tmp_path / "voice.npz")
    profile.write_text(json.dumps(data), encoding="utf-8")
    return profiles


def use_settings(monkeypatch, tmp_path, **values):
    settings = Settings(
        _env_file=None, tts_engine="piper", tts_turbo_backend="onnx",
        tts_onnx_model=str(tmp_path / "onnx"), tts_onnx_python=str(tmp_path / "python"),
        tts_onnx_device="cpu", tts_onnx_min_free_vram_mb=900, **values,
    )
    monkeypatch.setattr("ciel.audio.tts.get_settings", lambda: settings)


def test_onnx_backend_starts_onnx_worker_with_exported_conditioning(tmp_path, monkeypatch):
    import ciel.paths as paths

    use_settings(monkeypatch, tmp_path)
    tts = TextToSpeech(voice_name="ciel", engine="chatterbox_turbo", enabled=False,
                       voice_profiles_dir=onnx_profile(tmp_path))
    worker = tts._load_chatterbox_worker()
    assert tts.turbo_backend == "onnx"
    assert worker.script == paths.bundled_worker_path("onnx") and worker.script.is_file()
    assert worker.reference == tmp_path / "voice.npz"
    assert worker.model == tmp_path / "onnx"
    assert worker.python == tmp_path / "python"
    assert worker.min_free_vram_mib == 900
    assert worker.extra_args == ("--device", "cpu", "--precision", "exact")


def test_pytorch_backend_is_unchanged_by_onnx_settings(tmp_path, monkeypatch):
    import ciel.paths as paths

    use_settings(monkeypatch, tmp_path)
    tts = TextToSpeech(voice_name="ciel", engine="chatterbox_turbo", enabled=False,
                       voice_profiles_dir=onnx_profile(tmp_path), turbo_backend="pytorch",
                       chatterbox_python=tmp_path / "clone-python")
    worker = tts._load_chatterbox_worker()
    assert worker.script == paths.bundled_worker_path()
    assert worker.reference.suffix == ".wav"
    assert worker.python == tmp_path / "clone-python"
    assert worker.extra_args == ()


def test_onnx_backend_requires_exported_conditioning(tmp_path, monkeypatch):
    use_settings(monkeypatch, tmp_path)
    tts = TextToSpeech(voice_name="ciel", engine="chatterbox_turbo", enabled=False,
                       voice_profiles_dir=onnx_profile(tmp_path, conditioning=False))
    with pytest.raises(ChatterboxWorkerError, match="onnx_conditioning"):
        tts._load_chatterbox_worker()


def test_unknown_turbo_backend_is_rejected():
    with pytest.raises(ValueError):
        TextToSpeech(voice_name="ciel", engine="chatterbox_turbo", enabled=False,
                     turbo_backend="tensorflow")


def test_worker_client_passes_extra_arguments(tmp_path):
    script = tmp_path / "bin" / "worker.py"
    script.parent.mkdir()
    script.write_text(
        "import json, sys\n"
        "print(json.dumps({'ready': True, 'argv': sys.argv[1:]}), flush=True)\n"
        "sys.stdin.read()\n", encoding="utf-8",
    )
    reference = tmp_path / "voice.npz"
    reference.touch()
    worker = ChatterboxTurboWorker(sys.executable, script, tmp_path, reference, "text",
                                   startup_timeout=20, extra_args=("--device", "cpu"))
    try:
        assert worker.start()["argv"][-2:] == ["--device", "cpu"]
    finally:
        worker.close(force=True)


def test_onnx_worker_serves_requests_and_reports_errors(monkeypatch, capsys):
    from ciel.audio import turbo_onnx_worker

    class Renderer:
        def render(self, text):
            if text == "fail":
                raise RuntimeError("boom")
            return np.full(4, 0.5, dtype=np.float32)

    requests = [{"id": "a", "text": "Hello."}, {"id": "b", "text": "fail"},
                {"command": "shutdown"}, {"id": "c", "text": "never"}]
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(json.dumps(r) + "\n" for r in requests)))
    turbo_onnx_worker.serve(Renderer(), 24000)
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [reply["id"] for reply in replies] == ["a", "b"]
    audio_path = replies[0]["audio_path"]
    try:
        np.testing.assert_array_equal(np.load(audio_path), np.full(4, 0.5, dtype=np.float32))
    finally:
        __import__("os").unlink(audio_path)
    assert replies[0]["sample_rate"] == 24000
    assert replies[1]["error"] == "RuntimeError: boom"


def test_onnx_worker_reports_missing_conditioning(tmp_path, monkeypatch, capsys):
    from ciel.audio import turbo_onnx_worker

    monkeypatch.setattr(sys, "argv", ["worker", "--model", str(tmp_path),
                                      "--reference", str(tmp_path / "missing.npz")])
    assert turbo_onnx_worker.main() == 2
    reply = json.loads(capsys.readouterr().out)
    assert reply["ready"] is False and "missing.npz" in reply["error"]


def test_doctor_checks_onnx_environment_profile_and_graphs(tmp_path):
    from ciel import diagnostics
    from ciel.audio.turbo_onnx import PRESETS, graph_filename

    audio = AudioConfig(tts_turbo_backend="onnx", tts_onnx_model=str(tmp_path / "onnx"),
                        tts_onnx_python=str(tmp_path / "missing-python"), tts_onnx_device="cuda")
    assert diagnostics._turbo_python(audio).status == "error"
    missing = diagnostics._turbo_model(audio)
    assert missing.status == "error"
    assert "language_model_fp16.onnx" in missing.detail
    for name, dtype in PRESETS["cuda"]["exact"].items():
        graph = tmp_path / "onnx" / "onnx" / graph_filename(name, dtype)
        graph.parent.mkdir(parents=True, exist_ok=True)
        graph.write_bytes(b"graph")
        graph.with_name(graph.name + "_data").write_bytes(b"weights")
    (tmp_path / "onnx" / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert diagnostics._turbo_model(audio).status == "error"  # no pinned inventory yet
    (tmp_path / "onnx" / "inventory.json").write_text("{}", encoding="utf-8")
    assert diagnostics._turbo_model(audio).status == "ok"


def test_vram_guard_defaults_to_the_selected_preset(tmp_path, monkeypatch):
    from ciel.audio.turbo_onnx import MIN_FREE_VRAM_MIB

    settings = Settings(
        _env_file=None, tts_engine="piper", tts_turbo_backend="onnx",
        tts_onnx_precision="fast", tts_onnx_python=str(tmp_path / "python"),
    )
    monkeypatch.setattr("ciel.audio.tts.get_settings", lambda: settings)
    tts = TextToSpeech(voice_name="ciel", engine="chatterbox_turbo", enabled=False,
                       voice_profiles_dir=onnx_profile(tmp_path))
    worker = tts._load_chatterbox_worker()
    assert worker.min_free_vram_mib == MIN_FREE_VRAM_MIB["fast"]
    assert worker.extra_args[-2:] == ("--precision", "fast")


def test_worker_refuses_an_unpinned_export(tmp_path, monkeypatch, capsys):
    from ciel.audio import turbo_onnx_worker

    reference = tmp_path / "voice.npz"
    reference.touch()
    (tmp_path / "inventory.json").write_text(json.dumps(
        {"repository": "ResembleAI/chatterbox-turbo-ONNX", "revision": "other"}))
    monkeypatch.setattr(sys, "argv", ["worker", "--model", str(tmp_path), "--reference",
                                      str(reference), "--device", "cpu"])
    assert turbo_onnx_worker.main() == 1
    assert "not the pinned revision" in json.loads(capsys.readouterr().out)["error"]


def test_worker_generates_a_cue_whose_recording_cannot_load(tmp_path, monkeypatch):
    import argparse
    import importlib

    from ciel.audio import turbo_onnx_worker

    # The worker imports its engine as a sibling module, not as ciel.audio.turbo_onnx.
    turbo_onnx = importlib.import_module("turbo_onnx")

    spoken = []

    class Engine:
        def __init__(self, *_args, **_kwargs):
            pass

        def synthesize(self, text, _voice, _rng):
            spoken.append(text)
            return np.full(2400, 0.05, dtype=np.float32)

    monkeypatch.setattr(turbo_onnx, "check_revision", lambda _model: None)
    monkeypatch.setattr(turbo_onnx, "TurboOnnx", Engine)
    monkeypatch.setattr(turbo_onnx.VoiceConditioning, "load", classmethod(lambda cls, _p: None))
    broken = tmp_path / "sigh.wav"
    broken.write_bytes(b"not audio")
    args = argparse.Namespace(model=tmp_path, reference=tmp_path / "voice.npz", device="cpu",
                              precision="exact", threads=1, min_free_vram_mib=0,
                              sigh_audio=broken, groan_audio=None)
    loaded = turbo_onnx_worker.load_engine(args)
    assert loaded["vocal_cues_enabled"] is True and loaded["free_vram_before_load_mib"] is None
    spoken.clear()
    loaded["renderer"].render("[sigh] Fine.")
    assert spoken == ["[sigh]", "Fine."]


def test_engine_uses_int8_compute_only_for_the_language_model(tmp_path, monkeypatch):
    from ciel.audio import turbo_onnx

    requested = {}

    class Item:
        def __init__(self, name, kind="tensor(float)"):
            self.name, self.type, self.shape = name, kind, [1, 16, 0, 64]

    class Session:
        def __init__(self, name):
            self.name = name

        def get_inputs(self):
            if self.name == "language_model":
                return [Item("inputs_embeds"), Item("past_key_values.0.key", "tensor(float16)")]
            return [Item("speaker_features")]

        def get_outputs(self):
            return [Item("logits"), Item("present.0.key")]

    def create(path, _threads, **kwargs):
        requested[path.name] = kwargs["int8_compute"]
        return Session(path.name)

    monkeypatch.setattr(turbo_onnx, "graph_path", lambda _dir, name, _dtype: Path(name))
    monkeypatch.setattr(turbo_onnx, "create_session", create)
    monkeypatch.setattr("tokenizers.Tokenizer.from_file", lambda _path: object())
    turbo_onnx.TurboOnnx(tmp_path, turbo_onnx.PRESETS["cpu"]["exact"])
    assert requested == {"embed_tokens": False, "language_model": True,
                         "conditional_decoder": False}


def test_setup_checks_onnx_assets_when_that_backend_is_selected(tmp_path):
    from ciel import setup_wizard

    config = {
        "TTS_VOICE": "ciel", "TTS_VOICE_PROFILES": str(tmp_path / "profiles"),
        "TTS_TURBO_BACKEND": "onnx", "TTS_ONNX_MODEL": str(tmp_path / "onnx"),
        "TTS_ONNX_PYTHON": str(tmp_path / "env/bin/python"),
        "TTS_CHATTERBOX_PYTHON": str(tmp_path / "missing-clone/bin/python"),
    }
    profile = tmp_path / "profiles/ciel"
    profile.mkdir(parents=True)
    (profile / "voice.json").write_text(json.dumps({
        "engine": "chatterbox_turbo",
        "onnx_conditioning": str(tmp_path / "voice.npz"),
        "reference_transcript": str(tmp_path / "reference.txt"),
    }))
    problems = setup_wizard.custom_voice_asset_problems(config)
    assert any("onnx_conditioning" in problem for problem in problems)
    assert any("language_model_fp16.onnx" in problem for problem in problems)
    assert not any("missing-clone" in problem or "reference_audio" in problem
                   for problem in problems)
    for problem in problems:
        path = Path(problem.split(": ", 1)[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test asset")
    assert setup_wizard.custom_voice_asset_problems(config) == []
    config["TTS_ONNX_PRECISION"] = "medium"
    assert "Unknown ONNX device or precision setting" in (
        setup_wizard.custom_voice_asset_problems(config))


def test_fetch_records_patterns_and_cpu_flag_refreshes_the_inventory(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("fetch_voice_model",
                                                  root / "scripts/fetch_voice_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    api = MagicMock()
    api.model_info.return_value = SimpleNamespace(sha=module.ONNX_REVISION, siblings=[
        SimpleNamespace(rfilename=name, size=1) for name in (
            "tokenizer.json", "onnx/language_model_fp16.onnx", "onnx/language_model_q4.onnx",
            "onnx/language_model.onnx")])
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda: api, hf_hub_download=MagicMock()))

    def fetch(*extra):
        monkeypatch.setattr(sys, "argv", ["fetch", "chatterbox-turbo-onnx", "--root",
                                          str(tmp_path), "--inventory-only", *extra])
        module.main()
        return json.loads((tmp_path / "chatterbox-turbo-onnx/inventory.json").read_text())

    base = fetch()
    assert [f["path"] for f in base["files"]] == ["tokenizer.json",
                                                  "onnx/language_model_fp16.onnx"]
    fetch()
    assert api.model_info.call_count == 1  # unchanged request reuses the inventory
    cpu = fetch("--cpu")
    assert api.model_info.call_count == 2
    assert "onnx/language_model_q4.onnx" in [f["path"] for f in cpu["files"]]
    assert "onnx/language_model.onnx" not in [f["path"] for f in cpu["files"]]
    monkeypatch.setattr(sys, "argv", ["fetch", "chatterbox-turbo", "--cpu"])
    with pytest.raises(SystemExit):
        module.main()


def test_generated_cues_use_fixed_seeds_and_skip_unusable_draws():
    from ciel.audio import turbo_onnx_worker

    draws = []

    def synthesize(text, rng):
        seed = int(rng.integers(1 << 30))  # identifies the seed without exposing it
        draws.append((text, seed))
        audible = len(draws) == 2  # the first draw is silent, the second usable
        return np.full(2400, 0.05 if audible else 0.0, dtype=np.float32)

    event = turbo_onnx_worker.cue_events(synthesize, {}, 24000)
    assert event("[sigh]").max() == pytest.approx(0.05)
    first = [seed for _, seed in draws]
    draws.clear()
    event("[sigh]")
    assert [seed for _, seed in draws] == first  # same seeds every session
    assert len(first) == 2 and first[0] != first[1]


def test_worker_warm_up_survives_a_transient_failure_but_not_a_lasting_one():
    from ciel.audio import turbo_onnx_worker

    calls = []

    def flaky(text):
        calls.append(text)
        if len(calls) == 1:
            raise RuntimeError("CUDNN_BACKEND_API_FAILED")
        return np.zeros(10, dtype=np.float32)

    turbo_onnx_worker.warm_up(flaky, pause=0)
    assert calls == ["Okay.", "Okay."]

    def broken(_text):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        turbo_onnx_worker.warm_up(broken, attempts=3, pause=0)


def test_worker_client_logs_startup_once_not_on_every_request(tmp_path, caplog):
    import logging

    script = tmp_path / "bin" / "worker.py"
    script.parent.mkdir()
    script.write_text(
        "import json, sys\n"
        "print(json.dumps({'ready': True, 'vocal_cues_enabled': False}), flush=True)\n"
        "sys.stdin.read()\n", encoding="utf-8",
    )
    reference = tmp_path / "voice.npz"
    reference.touch()
    worker = ChatterboxTurboWorker(sys.executable, script, tmp_path, reference, "text",
                                   startup_timeout=20, event_reference=tmp_path / "style.wav")
    try:
        with caplog.at_level(logging.INFO):
            worker.start()
            worker.start()
            worker.start()
    finally:
        worker.close(force=True)
    assert sum("Vocal effect reference unavailable" in r.message for r in caplog.records) == 1
    assert sum("Chatterbox Turbo ready" in r.message for r in caplog.records) == 1
