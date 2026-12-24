"""Fetch the pinned production Chatterbox Turbo model files (PyTorch or ONNX export)."""

from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path

TURBO_REVISION = "749d1c1a46eb10492095d68fbcf55691ccf137cd"
ONNX_REVISION = "d21799bd0354adb85e348b8a0442a8405110a2cf"

CANDIDATES = {
    "chatterbox-turbo": (
        "ResembleAI/chatterbox-turbo",
        TURBO_REVISION,
        [
            "t3_turbo_v1.safetensors",
            "s3gen_meanflow.safetensors",
            "ve.safetensors",
            "*.json",
            "*.txt",
        ],
    ),
    # The GPU "exact" and "fast" presets in ciel.audio.turbo_onnx (about 1.2 GB);
    # --cpu adds the CPU presets' language models (CPU_PATTERNS, about 0.7 GB).
    "chatterbox-turbo-onnx": (
        "ResembleAI/chatterbox-turbo-ONNX",
        ONNX_REVISION,
        [
            "tokenizer.json",
            "*config.json",
            "onnx/embed_tokens_fp16.onnx*",
            "onnx/language_model_fp16.onnx*",
            "onnx/embed_tokens_q4f16.onnx*",
            "onnx/language_model_q4f16.onnx*",
            "onnx/conditional_decoder_q4.onnx*",
        ],
    ),
}
CPU_PATTERNS = {
    "chatterbox-turbo-onnx": [
        "onnx/embed_tokens_quantized.onnx*",
        "onnx/language_model_quantized.onnx*",
        "onnx/embed_tokens_q4.onnx*",
        "onnx/language_model_q4.onnx*",
    ],
}


def main() -> None:
    """Pin repository revision and inventory sizes before a bounded download."""
    from huggingface_hub import HfApi, hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=CANDIDATES)
    parser.add_argument("--root", type=Path, default=Path("data/voice/models"))
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--analysis-only", action="store_true", help="Fetch just speaker encoder")
    parser.add_argument("--max-bytes", type=int, default=6_000_000_000)
    parser.add_argument("--cpu", action="store_true", help="Also fetch ONNX CPU-preset graphs")
    args = parser.parse_args()
    repo, revision, base_patterns = CANDIDATES[args.candidate]
    if args.cpu and args.candidate not in CPU_PATTERNS:
        parser.error("--cpu applies only to chatterbox-turbo-onnx")
    patterns = base_patterns + (CPU_PATTERNS[args.candidate] if args.cpu else [])
    directory = args.root / args.candidate
    directory.mkdir(parents=True, exist_ok=True)
    inventory_path = directory / "inventory.json"
    inventory = {}
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text())
    # Inventories written before patterns were recorded cover the base patterns.
    if (inventory.get("repository") != repo or inventory.get("revision") != revision
            or inventory.get("patterns", base_patterns) != patterns):
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        files = [
            {"path": s.rfilename, "bytes": s.size or 0}
            for s in info.siblings
            if any(fnmatch.fnmatch(s.rfilename, p) for p in patterns)
        ]
        inventory = {
            "repository": repo,
            "revision": info.sha,
            "patterns": patterns,
            "files": files,
            "selected_bytes": sum(f["bytes"] for f in files),
        }
        inventory_path.write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps(inventory, indent=2), flush=True)
    if args.inventory_only:
        return
    files = inventory["files"]
    if args.analysis_only:
        files = [f for f in files if f["path"] == "ve.safetensors"]
    if sum(f["bytes"] for f in files) > args.max_bytes:
        parser.error(
            "Selected files exceed the download budget; inspect inventory before proceeding"
        )
    for file in files:
        hf_hub_download(
            repo,
            file["path"],
            revision=inventory["revision"],
            local_dir=directory,
            cache_dir=args.root.parent / "cache/huggingface",
        )
        print(f"Verified download: {file['path']}", flush=True)


if __name__ == "__main__":
    main()
