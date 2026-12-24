"""Persistent ONNX Runtime process for Ciel's Chatterbox Turbo voice (no PyTorch).

Speaks the same line protocol as ``turbo_worker.py`` so ``ChatterboxTurboWorker``
drives either one. Runs in its own environment (``onnxruntime-gpu``); it imports
only sibling modules, never the CIEL package or its dependencies.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from turbo_worker import emit, idle_requests  # noqa: E402


def free_vram_mib() -> int | None:
    """Free memory on the first GPU, or None when the driver tool is unavailable."""
    try:
        report = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
        return int(report.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def trim_memory() -> None:
    """Return freed heap pages to the OS while idle; model weights stay loaded."""
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            trim = ctypes.CDLL(None).malloc_trim
            trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
            trim(0)
        except (AttributeError, OSError):
            pass


CUE_ATTEMPTS = 4
WARMUP_ATTEMPTS = 3
WARMUP_RETRY_SECONDS = 1.0


def warm_up(generate, *, attempts: int = WARMUP_ATTEMPTS,
            pause: float = WARMUP_RETRY_SECONDS) -> None:
    """Voice one short line so the first reply is fast; retry a transient GPU failure.

    Ciel loads speech recognition at the same moment, and cuDNN can briefly fail while
    memory is short. Only a failure on every attempt marks the voice unavailable.
    """
    for attempt in range(1, attempts + 1):
        try:
            generate("Okay.")
            return
        except Exception:
            if attempt == attempts:
                raise
            traceback.print_exc(file=sys.stderr)
            time.sleep(pause)


def cue_events(synthesize, recordings: dict[str, Path], sample_rate: int):
    """Effect source for ``VocalCueRenderer``: a recording, else a seeded generation.

    Generated cues vary a lot between draws (some nearly silent, some as loud as
    speech). Fixed seeds keep a worker's cue the same every session, as the PyTorch
    worker does; a draw the renderer would drop is replaced by the next seed.
    """
    import numpy as np
    from vocal_cues import CUE_SEEDS, load_cue_audio, usable_cue

    def event(text: str) -> np.ndarray:
        path = recordings.get(text.strip("[]"))
        if path is not None:
            try:
                return load_cue_audio(path, sample_rate)
            except Exception:
                # Same as the PyTorch worker: a broken cue clip is generated instead.
                traceback.print_exc(file=sys.stderr)
        base = CUE_SEEDS.get(text.casefold(), 0)
        for seed in range(base, base + CUE_ATTEMPTS):
            audio = synthesize(text, np.random.default_rng(seed))
            if usable_cue(audio, sample_rate):
                break
        return audio

    return event


def load_engine(args: argparse.Namespace) -> dict:
    """Load the graphs and voice, then warm kernels so the first reply is not slow."""
    import numpy as np
    from turbo_onnx import PRESETS, SAMPLE_RATE, TurboOnnx, VoiceConditioning, check_revision
    from vocal_cues import VocalCueRenderer

    check_revision(args.model)
    free = free_vram_mib() if args.device == "cuda" else None
    if free is not None and free < args.min_free_vram_mib:
        raise RuntimeError(
            f"The ONNX Turbo voice needs {args.min_free_vram_mib} MiB free; "
            f"only {free} MiB is available"
        )
    engine = TurboOnnx(args.model, PRESETS[args.device][args.precision], device=args.device,
                       threads=args.threads)
    voice = VoiceConditioning.load(args.reference)
    rng = np.random.default_rng()
    cues = {key: path for key, path in (("sigh", args.sigh_audio), ("groan", args.groan_audio))
            if path is not None and path.is_file()}

    def generate(text: str) -> np.ndarray:
        return engine.synthesize(text, voice, rng)

    event = cue_events(lambda text, seeded: engine.synthesize(text, voice, seeded), cues,
                       SAMPLE_RATE)
    warm_up(generate)
    return {"renderer": VocalCueRenderer(generate, event, SAMPLE_RATE),
            "sample_rate": SAMPLE_RATE, "free_vram_before_load_mib": free,
            # Cues always render here: recordings when present, else seeded generation.
            # (The PyTorch-only event-style reference is not used by this backend.)
            "vocal_cues_enabled": True, "cue_recordings": sorted(cues)}


def serve(renderer, sample_rate: int) -> None:
    import numpy as np

    for line in idle_requests(sys.stdin, trim_memory):
        output = None
        request = {}
        try:
            request = json.loads(line)
            if request.get("command") == "shutdown":
                break
            request_id, text = request["id"], request["text"]
            started = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                audio = np.asarray(renderer.render(text), dtype=np.float32).reshape(-1)
            if not audio.size or not np.isfinite(audio).all():
                raise ValueError("Model returned empty or non-finite audio")
            with tempfile.NamedTemporaryFile(
                prefix="ciel-turbo-onnx-", suffix=".npy", delete=False
            ) as temporary:
                output = Path(temporary.name)
            np.save(output, audio, allow_pickle=False)
            emit({"id": request_id, "audio_path": str(output), "sample_rate": sample_rate,
                  "synthesis_seconds": time.perf_counter() - started})
        except Exception as err:
            if output is not None:
                output.unlink(missing_ok=True)
            emit({"id": request.get("id"), "error": f"{type(err).__name__}: {err}"})
            traceback.print_exc(file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="ONNX export directory")
    parser.add_argument("--reference", type=Path, required=True,
                        help="Voice conditioning .npz exported from PyTorch Turbo")
    parser.add_argument("--event-reference", type=Path, help="Accepted for compatibility")
    parser.add_argument("--sigh-audio", type=Path)
    parser.add_argument("--groan-audio", type=Path)
    parser.add_argument("--min-free-vram-mib", type=int, default=2100)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("exact", "fast"), default="exact")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not args.reference.is_file():
        emit({"ready": False, "error": f"Voice conditioning not found: {args.reference}"})
        return 2
    os.environ.update(HF_HUB_OFFLINE="1")
    protocol = sys.stdout
    try:
        with contextlib.redirect_stdout(sys.stderr):
            started = time.perf_counter()
            loaded = load_engine(args)
            load_seconds = time.perf_counter() - started
        sys.stdout = protocol
        emit({"ready": True, "pid": os.getpid(), "sample_rate": loaded["sample_rate"],
              "model_load_seconds": load_seconds, "conditioning_seconds": 0.0,
              "free_vram_before_load_mib": loaded["free_vram_before_load_mib"],
              "backend": "onnx", "device": args.device, "precision": args.precision,
              "vocal_cues_enabled": loaded["vocal_cues_enabled"]})
    except Exception as err:
        sys.stdout = protocol
        emit({"ready": False, "error": f"{type(err).__name__}: {err}"})
        traceback.print_exc(file=sys.stderr)
        return 1
    serve(loaded["renderer"], loaded["sample_rate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
