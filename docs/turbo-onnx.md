# Lighter Turbo voice: ONNX Runtime backend

`tts_turbo_backend: "onnx"` runs the same Chatterbox Turbo model as the PyTorch worker,
through ONNX Runtime instead of PyTorch. The voice, sampling settings, and sentence
pipeline do not change. What changes is the cost of running it (measured below).

The export is `ResembleAI/chatterbox-turbo-ONNX`, pinned to revision
`d21799bd0354adb85e348b8a0442a8405110a2cf`. The worker is
`src/ciel/audio/turbo_onnx_worker.py`; the engine is `src/ciel/audio/turbo_onnx.py`.

## What was checked against PyTorch Turbo

Each check fed both runtimes the same reference, text, and tokens.

- **Language model.** First-step logits from the fp16 graph on CUDA match PyTorch
  exactly (cosine 1.00000; the same top 20 tokens). The 8-bit CPU graph is nearly
  exact (0.99994; same top 20). The 4-bit graphs drift (about 0.98; 15 of the top
  20); only the `fast` preset uses them.
- **Decoder.** Its output varies from run to run (the vocoder adds noise), in PyTorch
  too. For identical speech tokens, three runs each of the q4 and fp32 decoders on CPU
  and on CUDA landed 0.39–0.50 from a PyTorch decode in log-mel distance (means
  0.41–0.45); a second PyTorch decode with another seed landed 0.41. So q4 is within
  PyTorch's own variation. The fp16 decoder overflows to NaN on CUDA and is not used.
- **Voice conditioning.** The export's speech encoder keeps only 150 prompt tokens
  (PyTorch keeps up to 375) and gives a different decoder speaker embedding (cosine
  0.92). Its audio drifted well outside noise (log-mel distance 0.81). So the
  conditioning is exported once from PyTorch Turbo instead (see Setup).
- **Prompt.** The export's tokenizer adds two start-of-speech tokens; PyTorch uses one.
  The engine builds the PyTorch prompt.
- **Sampling.** Same processors in the same order: temperature 0.8, top-k 1000,
  top-p 0.95, repetition penalty 1.2.

## Measurements (GTX 1660 SUPER, i5-10400F)

Measured on 2026-11-23 with the same reference clip, seven fixed lines, and nothing
else using the GPU. `tts_onnx_precision` picks between the two ONNX columns.

| | PyTorch worker | ONNX `exact` | ONNX `fast` |
| --- | ---: | ---: | ---: |
| Worker VRAM between replies | about 2.5 GB | 1.5 GB | 0.93 GB |
| Process VRAM peak over the seven lines | 3.3 GB | 1.9 GB | 1.35 GB |
| Worker RAM | 2.4 GB | 1.7 GB | 1.7 GB |
| Ready after start | about 13 s | 5 s | about 5 s |
| Real-time factor, median (range) | 0.41 (0.37–0.48) | 0.55 (0.49–0.83) | 0.42 (0.35–0.48) |
| "Yes. I'm here." synthesis | 0.82 s | 1.20 s | 0.87 s |
| Environment + model on disk | 6.0 GB + 2.8 GB | 2.5 GB + 1.2 GB (both presets) | same |
| Language model vs PyTorch | — | identical logits | slight drift |

The PyTorch VRAM between replies is the production worker as observed while Ciel ran
(it releases its reference encoders); the other PyTorch rows come from the audition run.
Speech recognition is not included in any column.

`exact` is slower per token than PyTorch because the fp16 export leaves each layer's
bias and residual additions as separate GPU kernels (about 39% of each step); `fast`
uses 4-bit layers with those fused. Both stay well ahead of playback, so sentences
still play back to back. Every engine's output transcribed correctly (word error rate
0–5% per clip with Whisper medium.en, the same range as PyTorch; most differences are
"alright" versus "all right").

## Setup

1. Create the worker environment (about 2.5 GB, including its own CUDA 13 libraries):

   ```bash
   uv venv data/voice/envs/turbo-onnx --python 3.14
   uv pip install --python data/voice/envs/turbo-onnx/bin/python \
       -r scripts/voice_requirements/turbo_onnx.txt
   ```

2. Fetch the pinned GPU graphs for both presets (about 1.2 GB):

   ```bash
   .venv/bin/python scripts/fetch_voice_model.py chatterbox-turbo-onnx
   ```

   This also writes `inventory.json`. The worker refuses to start on any other export
   revision, because the prompt and decoder workarounds below are specific to it.

3. Export the voice conditioning once per reference. This step needs the PyTorch Turbo
   environment and model; nothing else does:

   ```bash
   data/voice/envs/clone/bin/python scripts/export_turbo_conditioning.py \
       --reference data/voice/references/ciel/reference-1.wav \
       --output data/voice/references/ciel/reference-1.turbo-onnx.npz
   ```

   If the voice clip's delivery is flat, add `--style-reference other-clip.wav`: the
   speaking style comes from that clip and the voice from `--reference`. With the
   deep `deep-02` voice and a livelier clip of the same speaker, pitch movement rose
   30% (3.23 against 2.48 semitones over 12 lines) while the median pitch stayed low
   (168 against 163 Hz).

4. Add the file to the voice profile (`voice_profiles/ciel/voice.json`):

   ```json
   "onnx_conditioning": "data/voice/references/ciel/reference-1.turbo-onnx.npz"
   ```

5. Select the backend in `config.json`, then run `ciel doctor`:

   ```json
   "tts_turbo_backend": "onnx",
   "tts_onnx_precision": "exact"
   ```

   Use `"fast"` for the lighter 4-bit language model if it sounds the same to you.

The worker does not start with less free VRAM than `tts_onnx_min_free_vram_mb`; unset,
that is 2100 MB for `exact` and 1500 MB for `fast` (each preset's measured peak plus
headroom).

`tts_onnx_device` is `cuda` by default. `cpu` works, but on the i5-10400F it runs
slower than real time (about 1.0–1.4×), so replies would start late and stall. It needs
the CPU graphs (`fetch_voice_model.py chatterbox-turbo-onnx --cpu`). On CPU the
language model runs with int8 activations: same logits as PyTorch, and about ten times
faster than the export's default for 8-bit weights.

## Differences from the PyTorch worker

- No Perth watermark. The ONNX export makes it optional, and the watermarker needs
  PyTorch. Audio is only played locally.
- `[sigh]` and `[groan]` use the profile's cue recordings, as before. The optional
  event-style reference is not used, so a cue without a recording is generated in
  the main voice from fixed seeds (a draw that comes out nearly silent moves to the
  next seed), so it sounds the same every session. Re-record or remove cue clips if
  you change the speaker. On both backends a cue stays at least 12 dB (sigh) or 9 dB
  (groan) below the speech it comes with; generated sighs ranged from nearly silent
  to as loud as speech.
- When the decoder's token count is a multiple of 32, cuDNN on this card rejects one
  convolution. The engine adds one silence token (40 ms) at the end in that case. Any
  other decoder failure on CUDA is retried once with one more silence token, and the
  worker retries its warm-up line twice, a second apart: at Ciel's startup, speech
  recognition loads at the same time and cuDNN can fail while memory is short.
  The requirements pin cuDNN 9.24 (no failures over 1,202 decoded lengths); 9.28.1
  failed inside Ciel.
- ONNX Runtime's Python wrapper would otherwise rebuild a failing CUDA session on CPU
  without saying so. The engine turns that fallback off, so a failure is reported and
  Ciel switches to its usual fallback voice.

## Reproducing the audition

`scripts/turbo_onnx_audition.py` screens reference clips, exports conditioning, runs
both engines, and measures them; `scripts/turbo_onnx_page.py` builds a blind,
loudness-matched listening page. Runs are written under `data/voice/shootouts/`
(ignored by Git).
