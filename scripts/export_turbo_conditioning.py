"""Export a reference's Turbo voice conditioning for the ONNX backend.

Run once per reference with the PyTorch Turbo environment (``tts_chatterbox_python``):

    data/voice/envs/clone/bin/python scripts/export_turbo_conditioning.py \
        --reference data/voice/references/ciel/reference-1.wav \
        --output data/voice/references/ciel/reference-1.turbo-onnx.npz

PyTorch computes conditioning exactly as the production worker does. The ONNX
export's own speech encoder keeps fewer prompt tokens (150 instead of up to 375)
and a different speaker embedding, which moves the voice. Only the small ``.npz``
is needed afterwards; the ONNX backend never loads PyTorch.

``--style-reference`` takes the speaking style (Turbo's prompt speech tokens) from a
second clip and everything else from ``--reference``: the speaker embedding and the
decoder's voice. It is how Ciel's vocal cues borrow a style while keeping the voice
(``vocal_cues.generate_styled_cue``). Use it when the voice clip's delivery is flatter
than wanted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

DEFAULT_MODEL = Path("data/voice/models/chatterbox-turbo")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(model, reference: Path, output: Path, style_reference: Path | None = None) -> dict:
    """Prepare conditionals like the worker, then save the four arrays ONNX needs."""
    from dataclasses import replace

    import numpy as np
    import torch

    with torch.inference_mode():
        if style_reference is not None:
            model.prepare_conditionals(str(style_reference), exaggeration=0.0)
            style_tokens = model.conds.t3.cond_prompt_speech_tokens
        model.prepare_conditionals(str(reference), exaggeration=0.0)
        if style_reference is not None:
            model.conds = replace(model.conds, t3=replace(
                model.conds.t3, cond_prompt_speech_tokens=style_tokens,
                cond_prompt_speech_emb=None,
            ))
        cond = model.t3.prepare_conditioning(model.conds.t3)
    gen = model.conds.gen
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp.npz")
    np.savez(temporary, cond_emb=cond.float().cpu().numpy(),
             prompt_token=gen["prompt_token"].long().cpu().numpy(),
             speaker_embeddings=gen["embedding"].float().cpu().numpy(),
             speaker_features=gen["prompt_feat"].float().cpu().numpy())
    temporary.replace(output)
    record = {"reference_sha256": sha256(reference), "encoder": "pytorch-turbo",
              "cache_sha256": sha256(output), "prompt_tokens": int(gen["prompt_token"].shape[1])}
    if style_reference is not None:
        record["style_reference_sha256"] = sha256(style_reference)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="Reference WAV (5-10 s)")
    parser.add_argument("--output", required=True, type=Path, help="Conditioning .npz to write")
    parser.add_argument("--style-reference", type=Path,
                        help="Optional clip whose speaking style replaces the voice clip's")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    model = ChatterboxTurboTTS.from_local(str(args.model), device="cpu")
    inventory = json.loads((args.model / "inventory.json").read_text())
    record = {**export(model, args.reference, args.output, args.style_reference),
              "pytorch_revision": inventory.get("revision")}
    args.output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
