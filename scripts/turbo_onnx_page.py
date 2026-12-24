"""Listening page for the Turbo ONNX audition: choose a clip, then a blind engine A/B.

Usage (from the repository root, after the ``run`` and ``baseline`` commands):

    .venv/bin/python -m scripts.turbo_onnx_page --run-dir RUN \
        --choice-run onnx-preset-cuda-cuda --reference clean-01 \
        --engine current=pytorch-cuda="Current (PyTorch)" \
        --engine exact=onnx-preset-cuda-cuda="Lighter, exact (ONNX fp16)"
"""

from __future__ import annotations

import argparse
import html
import json
import secrets
from pathlib import Path

import numpy as np

from scripts.tts_finetune.common import EVALUATION_TEXTS, dump

CHOICE_TEXTS = ("conversational", "warm", "amused")
HEADROOM_DB = 1.0


def audio_rows(result_path: Path) -> dict[tuple[str, str], Path]:
    """Map (reference, sentence) to audio for one completed run."""
    result = json.loads(result_path.read_text())
    if result["status"] != "complete_awaiting_listening":
        raise ValueError(f"Run is not complete: {result_path}")
    return {(row["reference"], row["sentence"]): result_path.parent / row["audio"]
            for row in result["rows"]}


def level_matched(paths: list[Path]) -> list[tuple[np.ndarray, int]]:
    """Attenuate louder clips to the quietest one (with peak headroom); never amplify."""
    import pyloudnorm
    import soundfile as sf

    clips = [sf.read(path, dtype="float32") for path in paths]
    levels = [pyloudnorm.Meter(rate).integrated_loudness(wave) for wave, rate in clips]
    if not np.isfinite(levels).all():
        raise ValueError("Cannot level-match silent or non-finite audio")
    target = min(levels)
    for (wave, _), level in zip(clips, levels, strict=True):
        peak_db = 20 * np.log10(max(float(np.max(np.abs(wave))), 1e-12))
        target = min(target, level - HEADROOM_DB - peak_db)
    return [(wave * 10 ** ((target - level) / 20), rate)
            for (wave, rate), level in zip(clips, levels, strict=True)]


def write_set(output: Path, names: list[str], paths: list[Path]) -> None:
    import soundfile as sf

    for name, (wave, rate) in zip(names, level_matched(paths), strict=True):
        sf.write(output / name, wave, rate, subtype="PCM_16")


def player(path: str, label: str) -> str:
    return (f'<div class="clip"><span>{html.escape(label)}</span>'
            f'<audio controls preload="none" src="{html.escape(path)}"></audio></div>')


def voice_pitch(paths: list[Path]) -> float | None:
    """Median pitch of Ciel's lines in one voice (screening proxy; lower is deeper)."""
    import soundfile as sf

    from scripts.voice_bank.audio import metrics

    values = [metrics(*sf.read(path, dtype="float32"))["pitch_median_hz_proxy"] for path in paths]
    values = [value for value in values if value]
    return float(np.median(values)) if values else None


def choice_section(output: Path, run_dir: Path, candidate: dict, references: list[str],
                   lines: tuple[str, ...] = CHOICE_TEXTS) -> str:
    """Part 1: every candidate clip with the same lines, level-matched per line.

    Natural clips come first, then pitch-processed ones, each ordered deepest first.
    """
    import shutil

    manifest = json.loads((run_dir / "references.json").read_text())
    rows = {row["name"]: row for row in manifest["candidates"]}
    shifts = {name: rows.get(name, {}).get("processing", {}).get("pitch_shift_semitones")
              for name in references}
    pitch = {name: voice_pitch([candidate[(name, key)] for key in lines])
             for name in references}
    references = sorted(references, key=lambda name: (shifts[name] is not None,
                                                      pitch[name] or 0.0))
    blocks = []
    for name in references:
        shutil.copy2(run_dir / "references" / f"{name}.wav", output / f"source-{name}.wav")
    for key in lines:
        names = [f"choice-{name}-{key}.wav" for name in references]
        write_set(output, names, [candidate[(name, key)] for name in references])
    for name in references:
        clips = [player(f"source-{name}.wav", "Original clip")]
        clips += [player(f"choice-{name}-{key}.wav", f"Ciel: {key}") for key in lines]
        facts = [f"Ciel's pitch about {pitch[name]:.0f} Hz" if pitch[name] else ""]
        if shifts[name] is not None:
            facts.append(f"clip lowered {-shifts[name]:g} semitones (processed)")
        if rows.get(name, {}).get("style_label"):
            facts.append(f"delivery borrowed from {rows[name]['style_label']}")
        blocks.append(
            f'<section class="card"><h3>{html.escape(name)}</h3>'
            f'<p class="facts">{html.escape(" · ".join(fact for fact in facts if fact))}</p>'
            f'<p class="caption">“{html.escape(rows.get(name, {}).get("caption", ""))}”</p>'
            f'{"".join(clips)}'
            f'<label><input type="radio" name="clip" value="{html.escape(name)}"> '
            f"Use this voice</label></section>"
        )
    return "".join(blocks)


def blind_section(output: Path, rounds_in: dict[str, dict[str, Path]]) -> tuple[str, list]:
    """Part 2: per line, every engine in a random order under neutral letters."""
    rounds, blocks = [], []
    for index, (key, engines) in enumerate(rounds_in.items(), start=1):
        order = list(engines.items())
        secrets.SystemRandom().shuffle(order)
        letters = "abcdefgh"[:len(order)]
        names = [f"round-{index}-{letter}.wav" for letter in letters]
        write_set(output, names, [path for _, path in order])
        rounds.append({"round": index, "sentence": key,
                       **{letter: label for letter, (label, _) in zip(letters, order)}})
        clips = "".join(player(name, letter.upper()) for name, letter in zip(names, letters))
        options = "".join(
            f'<label><input type="radio" name="r{index}" value="{value}"> {label}</label>'
            for value, label in [*((letter, f"{letter.upper()} sounds best") for letter in letters),
                                 ("same", "Can't tell")]
        )
        blocks.append(
            f'<section class="card" data-round="{index}"><h3>Round {index}</h3>'
            f'<p class="caption">“{html.escape(EVALUATION_TEXTS[key])}”</p>{clips}'
            f'<div class="choices">{options}</div><p class="reveal"></p></section>'
        )
    return "".join(blocks), rounds


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ciel voice: lighter engine audition</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;
color:#1d1d1f;background:#fafaf7}}h1{{font-size:1.5rem}}h2{{margin-top:2.5rem}}
.card{{background:#fff;border:1px solid #ddd;border-radius:10px;padding:1rem 1.2rem;margin:1rem 0}}
.card h3{{margin:0 0 .3rem}}.facts{{margin:0;color:#245;font-size:.9rem}}
.caption{{color:#555;font-style:italic;margin:.2rem 0 .8rem}}
.clip{{display:flex;align-items:center;gap:.8rem;margin:.35rem 0}}
.clip span{{width:9rem;font-size:.9rem;color:#444}}audio{{flex:1}}
.choices{{display:flex;gap:1.2rem;flex-wrap:wrap;margin-top:.6rem}}.reveal{{color:#245;font-weight:600}}
button{{font:inherit;padding:.5rem 1rem;border-radius:8px;border:1px solid #888;background:#fff;
cursor:pointer;margin-right:.6rem}}textarea{{width:100%;min-height:5rem;font:inherit}}
</style></head><body>
<h1>Ciel voice audition</h1>
<p>All voices come from the clean Clem Whispers recording. Each set of clips is matched
for loudness, so pick on sound, not volume. A lower pitch number means a deeper voice.</p>
<h2>Which clip should Ciel sound like?</h2>
<p>Each card has the original clip and Ciel saying the same lines in that voice.</p>
{choice}
{blind}
<h2>Notes</h2><textarea id="notes" placeholder="Anything that sounded off?"></textarea>
<p>{reveal}<button id="save">Download my answers</button></p>
<script>
const rounds = {rounds};
const labels = {labels};
const pick = name =>
  (document.querySelector(`input[name="${{name}}"]:checked`) || {{}}).value || null;
const reveal = document.getElementById("reveal");
if (reveal) reveal.onclick = () => {{
  for (const r of rounds) {{
    document.querySelector(`[data-round="${{r.round}}"] .reveal`).textContent =
      Object.keys(r).filter(k => k.length === 1)
        .map(k => `${{k.toUpperCase()}} = ${{labels[r[k]]}}`).join(", ");
  }}
}};
document.getElementById("save").onclick = () => {{
  const answers = {{clip: pick("clip"), notes: document.getElementById("notes").value,
    rounds: rounds.map(r => ({{...r, choice: pick(`r${{r.round}}`)}}))}};
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(answers, null, 2)],
    {{type: "application/json"}}));
  link.download = "ciel-voice-answers.json"; link.click();
}};
</script></body></html>
"""


def build(run_dir: Path, choice_run: str, engines: dict[str, tuple[str, str]],
          reference: str, lines: tuple[str, ...] = CHOICE_TEXTS) -> Path:
    """``engines`` maps a key to (directory, label shown after reveal)."""
    output = run_dir / "listening"
    if output.exists():
        raise FileExistsError(f"Listening page already exists: {output}")
    output.mkdir()
    choice_rows = audio_rows(run_dir / choice_run / "result.json")
    engine_rows = {key: audio_rows(run_dir / directory / "result.json")
                   for key, (directory, _) in engines.items()}
    references = sorted({name for name, _ in choice_rows})
    rounds_in = {
        text: {key: rows[(reference, text)] for key, rows in engine_rows.items()}
        for text in EVALUATION_TEXTS
        if all((reference, text) in rows for rows in engine_rows.values())
    }
    choice = choice_section(output, run_dir, choice_rows, references, lines)
    blind, rounds = blind_section(output, rounds_in) if engines else ("", [])
    if blind:
        blind = ("<h2>Does the lighter engine sound as good?</h2><p>Each round has the same "
                 "line from each engine, in a random order. Pick the one you like best, then "
                 f"reveal at the end.</p>{blind}")
    labels = {key: label for key, (_, label) in engines.items()}
    page = PAGE.format(choice=choice, blind=blind, rounds=json.dumps(rounds),
                       labels=json.dumps(labels),
                       reveal='<button id="reveal">Reveal engines</button>' if rounds else "")
    (output / "index.html").write_text(page, encoding="utf-8")
    dump(output / "assignments.json", {"choice_run": choice_run, "engines": engines,
                                       "reference": reference, "rounds": rounds})
    return output / "index.html"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--choice-run", required=True, help="Run that voiced every clip")
    parser.add_argument("--engine", action="append", default=[],
                        help="key=directory=label, once per engine in the blind rounds")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--lines", default=",".join(CHOICE_TEXTS),
                        help="Comma-separated line keys shown for each clip")
    args = parser.parse_args()
    engines = {}
    for value in args.engine:
        key, directory, label = value.split("=", 2)
        engines[key] = (directory, label)
    print(build(args.run_dir, args.choice_run, engines, args.reference,
                tuple(args.lines.split(","))))


if __name__ == "__main__":
    main()
