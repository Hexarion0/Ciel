"""Offline Chatterbox Turbo ONNX audition; never changes Ciel's runtime voice.

Commands, each writing only into a new or its own run directory:

- ``references``: screen the clean Clem Whispers source for reference windows.
- ``run``: synthesize the fixed evaluation texts with ONNX Runtime on CPU.
- ``baseline``: synthesize the same texts with the PyTorch Turbo worker (clone env).
- ``page``: build a blind, level-matched listening page from completed runs.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from scripts.tts_finetune.common import EVALUATION_TEXTS, ROOT, digest, dump

SOURCE_ROOT = ROOT / "data/voice/source/ciel"
# Measured quietest of the four permitted sources (median 50 ms level -70 dBFS
# versus -47 to -60 dBFS); no rain bed or constant ambience between lines.
CLEAN_SOURCE = "lSaNBdJbhds"
INTRO_END = 118.0
MODEL_DIR = ROOT / "data/voice/models/chatterbox-turbo-onnx"
PYTORCH_MODEL_DIR = ROOT / "data/voice/models/chatterbox-turbo"
MAX_REFERENCE_SECONDS = 10.0  # Turbo's decoder conditioning keeps only the first 10 s.
MIN_REFERENCE_SECONDS = 6.0  # Turbo rejects prompts of 5 s or less.


def decode_mono(media: Path) -> tuple[np.ndarray, int]:
    """Decode one archived stream to float mono at its native rate."""
    import subprocess

    rate = 48000
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(media), "-ac", "1",
         "-ar", str(rate), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).copy(), rate


def window_score(metrics: dict) -> float:
    """Favour clear voiced speech and a low noise floor; listening still decides."""
    return (
        metrics["voiced_fraction_proxy"] * 0.45
        + metrics["active_fraction_proxy"] * 0.2
        + min(metrics["level_spread_db"] / 30, 1) * 0.35
        - max(0.0, metrics["quiet_floor_dbfs_proxy"] + 60) / 20
        - metrics["clipping_fraction"] * 1000
    )


def deep_candidate(metrics: dict) -> bool:
    """Clear, voiced, clean speech whose pitch can be trusted for a deep-voice ranking."""
    pitch = metrics["pitch_median_hz_proxy"]
    return (pitch is not None and pitch >= 120 and metrics["voiced_fraction_proxy"] >= 0.45
            and metrics["quiet_floor_dbfs_proxy"] <= -60 and metrics["rms_dbfs"] >= -40
            and metrics["clipping_fraction"] == 0)


def references(output: Path, count: int, *, deep: bool = False) -> Path:
    """Write the best non-overlapping clean windows as 24 kHz candidates.

    ``deep`` ranks qualifying windows by lowest median pitch instead of overall score.
    """
    from scripts.voice_bank.analyze import permission, windows
    from scripts.voice_bank.audio import metrics, prepare, vtt_words, write_new_audio

    rights = permission(SOURCE_ROOT)
    if output.exists():
        raise FileExistsError(f"Use a new run directory: {output}")
    media = SOURCE_ROOT / f"source-{CLEAN_SOURCE}.webm"
    wave, rate = decode_mono(media)
    words = vtt_words(SOURCE_ROOT / f"source-{CLEAN_SOURCE}.en-orig.vtt")
    proposals = windows(words, wave.size / rate, INTRO_END)
    for row in proposals:
        row["metrics"] = metrics(wave[round(row["start"] * rate):round(row["end"] * rate)], rate)
        row["score"] = window_score(row["metrics"])
    if deep:
        ordered = sorted((row for row in proposals if deep_candidate(row["metrics"])),
                         key=lambda row: row["metrics"]["pitch_median_hz_proxy"])
    else:
        ordered = sorted(proposals, key=lambda item: item["score"], reverse=True)
    prefix = "deep" if deep else "clean"
    picked: list[dict] = []
    for row in ordered:
        if any(abs(row["start"] - other["start"]) < 16 for other in picked):
            continue
        chunk = wave[round(row["start"] * rate):round(row["end"] * rate)]
        prepared, operations = prepare(chunk, rate)
        seconds = prepared.size / 24000
        if not MIN_REFERENCE_SECONDS <= seconds <= MAX_REFERENCE_SECONDS:
            continue
        name = f"{prefix}-{len(picked) + 1:02d}"
        path = output / "references" / f"{name}.wav"
        write_new_audio(path, prepared, 24000)
        picked.append({**row, "name": name, "wav": str(path.relative_to(output)),
                       "wav_sha256": digest(path), "prepared_seconds": seconds,
                       "processing": operations})
        if len(picked) == count:
            break
    manifest = {
        "status": "awaiting_listening", "permission": rights,
        "source_id": CLEAN_SOURCE, "source_url": f"https://www.youtube.com/watch?v={CLEAN_SOURCE}",
        "source_sha256": digest(media), "excluded_intro_seconds": INTRO_END,
        "windows_screened": len(proposals), "ranking": "lowest pitch" if deep else "score",
        "candidates": picked,
        "limits": "Caption boundaries and waveform proxies only; listening decides.",
    }
    dump(output / "references.json", manifest)
    return output / "references.json"


def lower(run_dir: Path, name: str, semitones: float, formants: str = "preserved") -> Path:
    """Add a pitch-lowered copy of a candidate (tempo unchanged).

    A processed option for a deeper voice than the speaker uses in the source; the
    original candidate is kept and the processing is recorded in references.json.
    ``formants="shifted"`` lowers the vocal-tract resonances too: darker and fuller,
    but further from the speaker's own timbre.
    """
    if formants not in ("preserved", "shifted"):
        raise ValueError("formants must be preserved or shifted")
    import subprocess

    import soundfile as sf

    if not 0 < semitones <= 6:
        raise ValueError("Lower by more than 0 and at most 6 semitones")
    source = run_dir / "references" / f"{name}.wav"
    label = f"{semitones:g}".replace(".", "_")
    target = source.with_name(f"{name}-low{label}{'-dark' if formants == 'shifted' else ''}.wav")
    if target.exists():
        raise FileExistsError(target)
    scale = 2 ** (-semitones / 12)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(source), "-af",
                    f"rubberband=pitch={scale:.6f}:formant={formants}:pitchq=quality",
                    "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(target)], check=True)
    if abs(sf.info(target).duration - sf.info(source).duration) > 0.05:
        raise ValueError("Pitch lowering changed the clip's duration")
    manifest_path = run_dir / "references.json"
    manifest = json.loads(manifest_path.read_text())
    original = next(row for row in manifest["candidates"] if row["name"] == name)
    manifest["candidates"].append({
        **original, "name": target.stem, "wav": str(target.relative_to(run_dir)),
        "wav_sha256": digest(target),
        "processing": {**original["processing"], "pitch_shift_semitones": -semitones,
                       "formants": formants, "tool": "ffmpeg rubberband"},
    })
    dump(manifest_path, manifest)
    return target


CONFIGS = {
    "preset-cuda": {"embed_tokens": "fp16", "language_model": "fp16", "conditional_decoder": "q4"},
    "q8": {"embed_tokens": "q8", "language_model": "q8", "conditional_decoder": "q8"},
    "q4": {"embed_tokens": "q4", "language_model": "q4", "conditional_decoder": "q4"},
    "q4-lm": {"embed_tokens": "q4", "language_model": "q4", "conditional_decoder": "q8"},
    "q8-fp32-decoder": {"embed_tokens": "q8", "language_model": "q8",
                        "conditional_decoder": "fp32"},
    "fp16": {"embed_tokens": "fp16", "language_model": "fp16", "conditional_decoder": "fp16"},
    "q4f16": {"embed_tokens": "q4f16", "language_model": "q4f16",
              "conditional_decoder": "q4f16"},
    # fp16 activations overflow in the exported decoder (all-NaN audio on CUDA), so
    # GPU configurations pair a half-precision language model with an fp32-activation
    # decoder.
    "q4f16-lm-q4-decoder": {"embed_tokens": "q4f16", "language_model": "q4f16",
                            "conditional_decoder": "q4"},
    "q4f16-lm-fp32-decoder": {"embed_tokens": "q4f16", "language_model": "q4f16",
                              "conditional_decoder": "fp32"},
    "fp16-lm-q4-decoder": {"embed_tokens": "fp16", "language_model": "fp16",
                           "conditional_decoder": "q4"},
    "fp16-lm-fp32-decoder": {"embed_tokens": "fp16", "language_model": "fp16",
                             "conditional_decoder": "fp32"},
}


def process_vram_mib() -> float | None:
    """This process's GPU memory as the driver reports it (None without CUDA)."""
    import subprocess

    try:
        report = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in report.splitlines():
        pid, _, used = line.partition(",")
        if pid.strip() == str(os.getpid()):
            return float(used)
    return None


def condition(run_dir: Path, names: list[str]) -> None:
    """Export production-exact conditioning with PyTorch Turbo (run in the clone env).

    See ``scripts/export_turbo_conditioning.py`` for why PyTorch, not the export's
    own speech encoder, prepares the voice.
    """
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    from scripts.export_turbo_conditioning import export

    model = ChatterboxTurboTTS.from_local(str(PYTORCH_MODEL_DIR), device="cpu")
    inventory = json.loads((PYTORCH_MODEL_DIR / "inventory.json").read_text())
    for name in names:
        cache = run_dir / "conditioning" / f"{name}.npz"
        record = export(model, run_dir / "references" / f"{name}.wav", cache)
        dump(cache.with_suffix(".json"), {**record, "pytorch_revision": inventory.get("revision")})
        print(f"{name}: {record['prompt_tokens']} prompt tokens")


def styled(run_dir: Path, voice: str, styles: dict[str, Path]) -> None:
    """Variants keeping ``voice``'s voice with each style clip's delivery (clone env)."""
    import shutil

    from chatterbox.tts_turbo import ChatterboxTurboTTS

    from scripts.export_turbo_conditioning import export

    model = ChatterboxTurboTTS.from_local(str(PYTORCH_MODEL_DIR), device="cpu")
    revision = json.loads((PYTORCH_MODEL_DIR / "inventory.json").read_text()).get("revision")
    manifest_path = run_dir / "references.json"
    manifest = json.loads(manifest_path.read_text())
    original = next(row for row in manifest["candidates"] if row["name"] == voice)
    for label, style in styles.items():
        name = f"{voice}-style-{label}"
        target = run_dir / "references" / f"{name}.wav"
        if target.exists():
            raise FileExistsError(target)
        shutil.copy2(run_dir / "references" / f"{voice}.wav", target)
        cache = run_dir / "conditioning" / f"{name}.npz"
        record = export(model, target, cache, style)
        dump(cache.with_suffix(".json"), {**record, "pytorch_revision": revision})
        manifest["candidates"].append({**original, "name": name,
                                       "wav": str(target.relative_to(run_dir)),
                                       "style_label": label, "style_reference": str(style)})
        print(f"{name}: voice {voice}, delivery from {style}")
    dump(manifest_path, manifest)


def conditioning(run_dir: Path, name: str):
    """Load a PyTorch-exported conditioning cache that matches the reference."""
    from ciel.audio.turbo_onnx import VoiceConditioning

    reference = run_dir / "references" / f"{name}.wav"
    cache = run_dir / "conditioning" / f"{name}.npz"
    record = json.loads(cache.with_suffix(".json").read_text())
    if record["reference_sha256"] != digest(reference) or record["cache_sha256"] != digest(cache):
        raise ValueError(f"Conditioning for {name} is stale; run the condition command again")
    return VoiceConditioning.load(cache)


class VramSampler:
    """Poll this process's GPU memory in the background and keep the maximum."""

    def __init__(self, interval: float = 0.25) -> None:
        import threading

        self.peak: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, args=(interval,), daemon=True)

    def _poll(self, interval: float) -> None:
        while not self._stop.wait(interval):
            used = process_vram_mib()
            if used is not None:
                self.peak = max(self.peak or 0.0, used)

    def __enter__(self) -> VramSampler:
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join()


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def synthesize_row(engine, voice, text: str, seed: int) -> tuple[np.ndarray, dict]:
    """Time token sampling and decoding separately; CPU time shows busy cores."""
    rng = np.random.default_rng(seed)
    wall, cpu = time.perf_counter(), time.process_time()
    tokens = engine.speech_tokens(text, voice, rng)
    sampled = time.perf_counter()
    audio = engine.decode(tokens, voice)
    finished = time.perf_counter()
    seconds = audio.size / 24000
    return audio, {
        "speech_tokens": int(tokens.size), "token_seconds": sampled - wall,
        "decode_seconds": finished - sampled, "synthesis_seconds": finished - wall,
        "audio_seconds": seconds, "rtf": (finished - wall) / max(seconds, 1e-9),
        "tokens_per_second": tokens.size / max(sampled - wall, 1e-9),
        "busy_cores": (time.process_time() - cpu) / max(finished - wall, 1e-9),
    }


def run(run_dir: Path, label: str, names: list[str], texts: list[str], threads: int,
        spinning: bool, device: str = "cpu", tag: str = "", temperature: float = 0.8) -> Path:
    """Synthesize the fixed texts per reference with one ONNX configuration."""
    import soundfile as sf

    from ciel.audio.turbo_onnx import REVISION, Sampling, TurboOnnx

    suffix = f"-t{threads}{'-spin' if spinning else ''}" if device == "cpu" else ""
    output = run_dir / f"onnx-{label}-{device}{suffix}{'-' + tag if tag else ''}"
    if output.exists():
        raise FileExistsError(f"Use a new configuration label: {output}")
    voices = {name: conditioning(run_dir, name) for name in names}
    started = time.perf_counter()
    engine = TurboOnnx(MODEL_DIR, CONFIGS[label], device=device, threads=threads,
                       spinning=spinning, sampling=Sampling(temperature=temperature))
    load_seconds = time.perf_counter() - started
    engine.synthesize("Okay, ready.", voices[names[0]], np.random.default_rng(0))  # warm-up
    warm_vram = process_vram_mib()
    rows = []
    sampler = VramSampler() if device == "cuda" else None
    if sampler is not None:
        sampler.__enter__()
    for name in names:
        for index, key in enumerate(texts):
            audio, row = synthesize_row(engine, voices[name], EVALUATION_TEXTS[key], 1000 + index)
            path = output / name / f"{key}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, audio, 24000, subtype="FLOAT")
            rows.append({"reference": name, "sentence": key, "audio": str(path.relative_to(output)),
                         **row})
            print(f"{label} {name} {key}: {row['synthesis_seconds']:.2f}s for "
                  f"{row['audio_seconds']:.2f}s (RTF {row['rtf']:.2f}, "
                  f"{row['tokens_per_second']:.0f} tok/s)", flush=True)
    if sampler is not None:
        sampler.__exit__(None, None, None)
    result = {
        "status": "complete_awaiting_listening", "engine": f"onnxruntime-{device}",
        "vram_after_warmup_mib": warm_vram, "vram_after_run_mib": process_vram_mib(),
        "vram_peak_mib": sampler.peak if sampler is not None else None,
        "label": label, "dtypes": CONFIGS[label], "revision": REVISION, "threads": threads,
        "temperature": temperature,
        "spinning": spinning, "load_seconds": load_seconds, "peak_rss_mib": peak_rss_mib(),
        "texts": {key: EVALUATION_TEXTS[key] for key in texts}, "rows": rows,
        "cpu": os.cpu_count(),
    }
    dump(output / "result.json", result)
    return output / "result.json"


def baseline(run_dir: Path, names: list[str], texts: list[str], threads: int,
             device: str = "cpu") -> Path:
    """Current engine: PyTorch Turbo with production defaults, run in the clone env.

    CPU never competes with a running Ciel worker for VRAM; CUDA reproduces the
    production worker exactly (fp32 weights, sampling and watermarking).
    """
    import soundfile as sf
    import torch
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    output = run_dir / ("pytorch-fp32" if device == "cpu" else "pytorch-cuda")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(threads)
    model = ChatterboxTurboTTS.from_local(str(PYTORCH_MODEL_DIR), device=device)
    rows = []
    for name in names:
        with torch.inference_mode():
            model.prepare_conditionals(str(run_dir / "references" / f"{name}.wav"),
                                       exaggeration=0.0)
            model.generate("Okay, ready.")  # warm-up, as the ONNX runs do
        warm_vram = process_vram_mib()
        sampler = VramSampler() if device == "cuda" else None
        if sampler is not None:
            sampler.__enter__()
        for index, key in enumerate(texts):
            torch.manual_seed(1000 + index)
            started = time.perf_counter()
            with torch.inference_mode():
                audio = model.generate(EVALUATION_TEXTS[key]).numpy().reshape(-1)
                if device == "cuda":
                    torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            path = output / name / f"{key}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, audio, model.sr, subtype="FLOAT")
            rows.append({"reference": name, "sentence": key, "audio": str(path.relative_to(output)),
                         "synthesis_seconds": seconds, "audio_seconds": audio.size / model.sr,
                         "rtf": seconds / max(audio.size / model.sr, 1e-9)})
            print(f"pytorch {name} {key}: RTF {rows[-1]['rtf']:.2f}", flush=True)
        if sampler is not None:
            sampler.__exit__(None, None, None)
    dump(output / "result.json", {
        "status": "complete_awaiting_listening", "engine": f"pytorch-{device}-fp32",
        "label": "pytorch", "threads": threads, "peak_rss_mib": peak_rss_mib(),
        "vram_after_warmup_mib": warm_vram, "vram_after_run_mib": process_vram_mib(),
        "vram_peak_mib": sampler.peak if sampler is not None else None,
        "texts": {key: EVALUATION_TEXTS[key] for key in texts}, "rows": rows,
    })
    return output / "result.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    refs = sub.add_parser("references")
    refs.add_argument("--output", required=True, type=Path)
    refs.add_argument("--count", default=4, type=int)
    refs.add_argument("--deep", action="store_true", help="Rank by lowest pitch")
    runner = sub.add_parser("run")
    runner.add_argument("--run-dir", required=True, type=Path)
    runner.add_argument("--config", required=True, choices=sorted(CONFIGS))
    runner.add_argument("--references", required=True, help="Comma-separated names")
    runner.add_argument("--texts", default=",".join(EVALUATION_TEXTS))
    runner.add_argument("--threads", default=4, type=int)
    runner.add_argument("--spinning", action="store_true")
    runner.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    runner.add_argument("--tag", default="", help="Suffix for the output directory")
    runner.add_argument("--temperature", default=0.8, type=float)
    sty = sub.add_parser("styled")
    sty.add_argument("--run-dir", required=True, type=Path)
    sty.add_argument("--voice", required=True)
    sty.add_argument("--style", action="append", required=True, help="label=path/to/clip.wav")
    low = sub.add_parser("lower")
    low.add_argument("--run-dir", required=True, type=Path)
    low.add_argument("--reference", required=True)
    low.add_argument("--semitones", required=True, type=float)
    low.add_argument("--formants", default="preserved", choices=("preserved", "shifted"))
    cond = sub.add_parser("condition")
    cond.add_argument("--run-dir", required=True, type=Path)
    cond.add_argument("--references", required=True, help="Comma-separated names")
    base = sub.add_parser("baseline")
    base.add_argument("--run-dir", required=True, type=Path)
    base.add_argument("--references", required=True, help="Comma-separated names")
    base.add_argument("--texts", default=",".join(EVALUATION_TEXTS))
    base.add_argument("--threads", default=4, type=int)
    base.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.command == "references":
        print(references(args.output, args.count, deep=args.deep))
    elif args.command == "run":
        print(run(args.run_dir, args.config, args.references.split(","),
                  args.texts.split(","), args.threads, args.spinning, args.device, args.tag,
                  args.temperature))
    elif args.command == "styled":
        styled(args.run_dir, args.voice,
               {label: Path(path) for label, path in (v.split("=", 1) for v in args.style)})
    elif args.command == "lower":
        print(lower(args.run_dir, args.reference, args.semitones, args.formants))
    elif args.command == "condition":
        condition(args.run_dir, args.references.split(","))
    elif args.command == "baseline":
        print(baseline(args.run_dir, args.references.split(","), args.texts.split(","),
                       args.threads, args.device))


if __name__ == "__main__":
    main()
