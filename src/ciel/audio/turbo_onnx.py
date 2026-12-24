"""Chatterbox Turbo on ONNX Runtime: the accepted voice model without PyTorch.

The pinned export (``ResembleAI/chatterbox-turbo-ONNX``) splits Turbo into four
graphs. Synthesis runs three of them. Voice conditioning is not taken from the
export's speech encoder: it keeps only 150 prompt tokens (PyTorch Turbo keeps up
to 375) and its decoder speaker embedding differs, which moves the voice away
from the accepted model. Conditioning is exported once from PyTorch Turbo
(``scripts/export_turbo_conditioning.py``) and loaded as a ``.npz``.

Sampling and text normalization match ``chatterbox-tts==0.1.7``'s
``ChatterboxTurboTTS.generate`` defaults, which the PyTorch worker uses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY = "ResembleAI/chatterbox-turbo-ONNX"
REVISION = "d21799bd0354adb85e348b8a0442a8405110a2cf"
SAMPLE_RATE = 24000
START_SPEECH_TOKEN = 6561
STOP_SPEECH_TOKEN = 6562
SILENCE_TOKEN = 4299
END_OF_TEXT = 50256
INT8_COMPUTE = 4  # MatMulNBits accuracy_level: int8 activations.
GRAPHS = ("embed_tokens", "language_model", "conditional_decoder")
DEVICES = ("cpu", "cuda")
# Measured against PyTorch Turbo on identical inputs. "exact": the fp16 (GPU) and
# 8-bit (CPU) language models give the same first-step logits (cosine 1.0000 and
# 0.9999). "fast": 4-bit language models run about twice as fast per token but drift
# slightly (cosine about 0.985). The q4 decoder's audio differs no more than
# PyTorch's own run-to-run noise; the fp16 decoder overflows to NaN on CUDA.
PRESETS = {
    "cuda": {
        "exact": {"embed_tokens": "fp16", "language_model": "fp16", "conditional_decoder": "q4"},
        "fast": {"embed_tokens": "q4f16", "language_model": "q4f16", "conditional_decoder": "q4"},
    },
    "cpu": {
        "exact": {"embed_tokens": "q8", "language_model": "q8", "conditional_decoder": "q4"},
        "fast": {"embed_tokens": "q4", "language_model": "q4", "conditional_decoder": "q4"},
    },
}
PRECISIONS = ("exact", "fast")
# Free VRAM a worker needs to start: measured peak over the audition lines plus
# headroom (exact 1.9 GB peak, fast 1.35 GB).
MIN_FREE_VRAM_MIB = {"exact": 2100, "fast": 1500}
_SUFFIXES = {"fp32": "", "fp16": "_fp16", "q8": "_quantized", "q4": "_q4", "q4f16": "_q4f16"}
_PUNCTUATION = (
    ("…", ", "), (":", ","), ("—", "-"), ("–", "-"), (" ,", ","),
    ("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'"),
)


@dataclass(frozen=True)
class Sampling:
    """Turbo's PyTorch generation defaults."""

    temperature: float = 0.8
    top_k: int = 1000
    top_p: float = 0.95
    repetition_penalty: float = 1.2
    max_new_tokens: int = 1000


@dataclass(frozen=True)
class VoiceConditioning:
    """Everything synthesis needs from one reference recording."""

    cond_emb: np.ndarray
    prompt_token: np.ndarray
    speaker_embeddings: np.ndarray
    speaker_features: np.ndarray

    def save(self, path: Path) -> None:
        """Write atomically so an interrupted save never leaves a partial cache."""
        temporary = path.with_name(path.name + ".tmp.npz")
        np.savez(temporary, **asdict(self))
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> VoiceConditioning:
        with np.load(path, allow_pickle=False) as data:
            voice = cls(**{field.name: data[field.name] for field in fields(cls)})
        voice.validate()
        return voice

    def validate(self) -> None:
        """Reject caches that would fail deep inside a graph with an opaque error."""
        if self.cond_emb.ndim != 3 or self.cond_emb.shape[0] != 1:
            raise ValueError("cond_emb must have shape (1, positions, 1024)")
        if self.prompt_token.ndim != 2 or not np.issubdtype(self.prompt_token.dtype, np.integer):
            raise ValueError("prompt_token must be an integer array of shape (1, tokens)")
        if self.speaker_embeddings.shape != (1, 192):
            raise ValueError("speaker_embeddings must have shape (1, 192)")
        if self.speaker_features.ndim != 3 or self.speaker_features.shape[2] != 80:
            raise ValueError("speaker_features must have shape (1, frames, 80)")


def normalize_text(text: str) -> str:
    """Same cleanup as Chatterbox's ``punc_norm`` so prompts tokenize identically."""
    if not text:
        raise ValueError("Text to synthesize is empty")
    if text[0].islower():
        text = text[0].upper() + text[1:]
    text = " ".join(text.split())
    for old, new in _PUNCTUATION:
        text = text.replace(old, new)
    text = text.rstrip(" ")
    if not text.endswith((".", "!", "?", "-", ",")):
        text += "."
    return text


def process_logits(logits: np.ndarray, history: np.ndarray, sampling: Sampling) -> np.ndarray:
    """Apply Turbo's processors in its order: temperature, top-k, top-p, repetition."""
    scores = np.asarray(logits, dtype=np.float64).copy()
    if sampling.temperature > 0 and sampling.temperature != 1.0:
        scores /= sampling.temperature
    if 0 < sampling.top_k < scores.size:
        kth = np.partition(scores, -sampling.top_k)[-sampling.top_k]
        scores[scores < kth] = -np.inf
    if sampling.top_p < 1.0:
        order = np.argsort(scores, kind="stable")
        ordered = scores[order]
        probabilities = np.exp(ordered - ordered[-1])
        cumulative = np.cumsum(probabilities / probabilities.sum())
        remove = cumulative <= 1.0 - sampling.top_p
        remove[-1] = False  # Always keep the most likely token.
        scores[order[remove]] = -np.inf
    if sampling.repetition_penalty != 1.0 and history.size:
        seen = np.unique(history)
        values = scores[seen]
        scores[seen] = np.where(values < 0, values * sampling.repetition_penalty,
                                values / sampling.repetition_penalty)
    return scores


def sample_token(scores: np.ndarray, rng: np.random.Generator) -> int:
    """Draw one token from processed scores (``-inf`` entries have zero probability)."""
    finite = np.isfinite(scores)
    if not finite.any():
        raise ValueError("Every speech token was filtered out")
    weights = np.where(finite, np.exp(scores - scores[finite].max()), 0.0)
    cumulative = np.cumsum(weights)
    return int(np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right"))


def graph_filename(name: str, dtype: str) -> str:
    """File name of one exported graph, e.g. ``language_model_fp16.onnx``."""
    if dtype not in _SUFFIXES:
        raise ValueError(f"Unknown ONNX dtype {dtype!r}; choose from {sorted(_SUFFIXES)}")
    return f"{name}{_SUFFIXES[dtype]}.onnx"


def required_files(device: str, precision: str) -> tuple[str, ...]:
    """Model-directory files one preset needs: inventory, tokenizer, graphs, weights."""
    files = ["inventory.json", "tokenizer.json"]
    for name, dtype in PRESETS[device][precision].items():
        graph = f"onnx/{graph_filename(name, dtype)}"
        files += [graph, graph + "_data"]
    return tuple(files)


def check_revision(model_dir: Path) -> None:
    """Refuse other exports: the prompt and padding workarounds are specific to this one."""
    import json

    inventory = model_dir / "inventory.json"
    try:
        data = json.loads(inventory.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ValueError(f"Missing or unreadable ONNX model inventory: {inventory}") from err
    if data.get("repository") != REPOSITORY or data.get("revision") != REVISION:
        raise ValueError("The local Turbo ONNX export is not the pinned revision")


def graph_path(model_dir: Path, name: str, dtype: str) -> Path:
    """Locate one exported graph; its weights sit beside it as ``.onnx_data``."""
    path = model_dir / "onnx" / graph_filename(name, dtype)
    if not path.is_file() or not path.with_name(path.name + "_data").is_file():
        raise FileNotFoundError(f"Missing ONNX graph or weights: {path}")
    return path


def int8_compute_graph(path: Path) -> bytes | None:
    """Return the graph with int8-compute ``MatMulNBits`` nodes, or None if unneeded.

    The export leaves ``accuracy_level`` unset. On CPU, 8-bit weights then take a
    path that dequantizes every matrix per call (about 330 ms per token here);
    level 4 (int8 activations) runs the same weights in about 30 ms. Only the
    small graph is rewritten in memory; the downloaded files are never modified.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    changed = False
    for node in model.graph.node:
        if node.op_type == "MatMulNBits" and not any(
            attribute.name == "accuracy_level" for attribute in node.attribute
        ):
            node.attribute.append(onnx.helper.make_attribute("accuracy_level", INT8_COMPUTE))
            changed = True
    return model.SerializeToString() if changed else None


def _providers(device: str, *, exact_arena: bool = True) -> list[Any]:
    """CUDA options that keep VRAM low; it is shared with speech recognition.

    Exact-size arena growth suits the decoder's large, short-lived activations. The
    language model must double instead: its cache grows one token per step, so
    exact-size blocks are never reused and memory runs out within ~400 tokens.
    """
    if device == "cpu":
        return ["CPUExecutionProvider"]
    return [("CUDAExecutionProvider", {
        "device_id": 0,
        "arena_extend_strategy": "kSameAsRequested" if exact_arena else "kNextPowerOfTwo",
        "cudnn_conv_algo_search": "HEURISTIC",
        "cudnn_conv_use_max_workspace": "0",
    }), "CPUExecutionProvider"]


def create_session(
    path: Path, threads: int, *, device: str = "cpu", spinning: bool = False,
    exact_arena: bool = True, int8_compute: bool = False,
):
    """One graph session; disabled spinning keeps idle CPU threads from burning cores.

    ``int8_compute`` applies only on CPU. It is measured for the language model (same
    logits, 10x faster for 8-bit weights), so the engine requests it only there.
    """
    import onnxruntime as ort

    if device not in DEVICES:
        raise ValueError(f"Unknown device {device!r}; choose from {DEVICES}")
    if device == "cuda" and hasattr(ort, "preload_dlls"):
        # Load the CUDA/cuDNN wheels installed beside onnxruntime-gpu, so no system
        # CUDA toolkit or LD_LIBRARY_PATH is needed. Repeated calls are harmless.
        ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry(
        "session.intra_op.allow_spinning", "1" if spinning else "0"
    )
    graph = int8_compute_graph(path) if device == "cpu" and int8_compute else None
    if graph is None:
        session = ort.InferenceSession(
            str(path), options, providers=_providers(device, exact_arena=exact_arena))
    else:
        # In-memory graphs resolve their external ``.onnx_data`` weights from this folder.
        options.add_session_config_entry(
            "session.model_external_initializers_file_folder_path", str(path.parent)
        )
        session = ort.InferenceSession(
            graph, options, providers=_providers(device, exact_arena=exact_arena))
    if device == "cuda":
        if "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError("ONNX Runtime could not start CUDA for the Turbo voice")
        # Otherwise one failing kernel silently rebuilds the session on CPU for good.
        session.disable_fallback()
    return session


def _input_dtype(session: Any, name: str) -> type:
    kind = next(item.type for item in session.get_inputs() if item.name == name)
    return np.float16 if kind == "tensor(float16)" else np.float32


class _CpuCache:
    """Past keys/values as host arrays."""

    def __init__(self, session: Any, inputs: list[Any], outputs: list[str]) -> None:
        self.session, self.outputs = session, ["logits", *outputs]
        self.values = {
            item.name: np.zeros((1, item.shape[1], 0, item.shape[3]),
                                dtype=_input_dtype(session, item.name))
            for item in inputs
        }

    def step(self, feed: dict[str, np.ndarray]) -> np.ndarray:
        logits, *present = self.session.run(self.outputs, {**feed, **self.values})
        self.values = dict(zip(self.values, present, strict=True))
        return logits


class _CudaCache:
    """Past keys/values kept on the GPU between steps; only logits come back."""

    def __init__(self, session: Any, inputs: list[Any], outputs: list[str]) -> None:
        import onnxruntime as ort

        self.session, self.present = session, outputs
        self.values = {
            item.name: ort.OrtValue.ortvalue_from_numpy(
                np.zeros((1, item.shape[1], 0, item.shape[3]),
                         dtype=_input_dtype(session, item.name)), "cuda", 0)
            for item in inputs
        }

    def step(self, feed: dict[str, np.ndarray]) -> np.ndarray:
        binding = self.session.io_binding()
        for name, value in feed.items():
            binding.bind_cpu_input(name, value)
        for name, value in self.values.items():
            binding.bind_ortvalue_input(name, value)
        binding.bind_output("logits", "cpu")
        for name in self.present:
            binding.bind_output(name, "cuda", 0)
        self.session.run_with_iobinding(binding)
        logits, *present = binding.get_outputs()
        self.values = dict(zip(self.values, present, strict=True))
        return logits.numpy()


class TurboOnnx:
    """Three resident graphs and a tokenizer; one utterance per ``synthesize`` call."""

    def __init__(
        self, model_dir: Path, dtypes: dict[str, str], *, device: str = "cpu",
        threads: int = 4, spinning: bool = False, sampling: Sampling | None = None,
    ) -> None:
        from tokenizers import Tokenizer

        missing = set(GRAPHS) - dtypes.keys()
        if missing:
            raise ValueError(f"Missing dtype for graphs: {sorted(missing)}")
        self.device = device
        self.sampling = sampling or Sampling()
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.sessions = {
            name: create_session(graph_path(model_dir, name, dtypes[name]), threads,
                                 device=device, spinning=spinning,
                                 exact_arena=name != "language_model",
                                 int8_compute=name == "language_model")
            for name in GRAPHS
        }
        lm = self.sessions["language_model"]
        self._cache_inputs = [item for item in lm.get_inputs() if "past_key_values" in item.name]
        self._present = [item.name.replace("past_key_values", "present")
                         for item in self._cache_inputs]
        unknown = set(self._present) - {item.name for item in lm.get_outputs()}
        if unknown:
            raise ValueError(f"Unexpected language-model cache outputs: {sorted(unknown)[:2]}")
        self._embeds_dtype = _input_dtype(lm, "inputs_embeds")
        decoder = self.sessions["conditional_decoder"]
        self._speaker_dtype = _input_dtype(decoder, "speaker_features")

    def text_ids(self, text: str) -> np.ndarray:
        ids = self.tokenizer.encode(normalize_text(text), add_special_tokens=False).ids
        return np.asarray([ids], dtype=np.int64)

    def _embed(self, ids: np.ndarray) -> np.ndarray:
        return self.sessions["embed_tokens"].run(None, {"input_ids": ids})[0]

    def prompt_embeds(self, text: str) -> np.ndarray:
        """Text then one start-of-speech embedding, exactly as PyTorch Turbo builds it.

        The export embeds the last two ids of every call with the speech table and
        maps ``<|endoftext|>`` to the start token. Its tokenizer appends two, which
        would add a second start token; append two and keep only the first.
        """
        ids = np.concatenate((self.text_ids(text), [[END_OF_TEXT, END_OF_TEXT]]), axis=1)
        return self._embed(ids)[:, :-1]

    def _new_cache(self) -> _CpuCache | _CudaCache:
        kind = _CudaCache if self.device == "cuda" else _CpuCache
        return kind(self.sessions["language_model"], self._cache_inputs, self._present)

    def speech_tokens(
        self, text: str, voice: VoiceConditioning, rng: np.random.Generator,
    ) -> np.ndarray:
        """Autoregressively sample speech tokens; the stop token is not returned."""
        embeds = np.concatenate(
            (voice.cond_emb.astype(self._embeds_dtype),
             self.prompt_embeds(text).astype(self._embeds_dtype)), axis=1,
        )
        cache = self._new_cache()
        length = embeds.shape[1]
        positions = np.arange(length, dtype=np.int64)[np.newaxis, :]
        history = np.asarray([START_SPEECH_TOKEN], dtype=np.int64)
        generated: list[int] = []
        for _ in range(self.sampling.max_new_tokens):
            logits = cache.step({
                "inputs_embeds": embeds,
                "attention_mask": np.ones((1, length), dtype=np.int64),
                "position_ids": positions,
            })
            token = sample_token(process_logits(logits[0, -1], history, self.sampling), rng)
            if token == STOP_SPEECH_TOKEN:
                break
            generated.append(token)
            history = np.asarray(generated, dtype=np.int64)
            embeds = self._embed(np.asarray([[token]], dtype=np.int64)).astype(self._embeds_dtype)
            positions = np.asarray([[length]], dtype=np.int64)
            length += 1
        return np.asarray(generated, dtype=np.int64)

    def decode(self, tokens: np.ndarray, voice: VoiceConditioning) -> np.ndarray:
        """Prompt tokens + speech tokens + three silence tokens, as Turbo decodes them.

        On CUDA, cuDNN occasionally rejects one convolution for a particular length or
        while memory is short (seen at startup while speech recognition was loading).
        One retry with a single extra trailing silence token changes the length; a
        second failure is raised so Ciel voices that sentence with its fallback.
        """
        tokens = tokens[tokens < START_SPEECH_TOKEN]
        try:
            return self._decode(tokens, voice, 0)
        except Exception:
            if self.device != "cuda":
                raise
            return self._decode(tokens, voice, 1)

    def _decode(self, tokens: np.ndarray, voice: VoiceConditioning, extra: int) -> np.ndarray:
        count = 3 + extra
        if self.device == "cuda" and (voice.prompt_token.shape[1] + tokens.size + count) % 32 == 0:
            # cuDNN rejects the decoder's upsampling convolution when the token count
            # is a multiple of 32 (heuristic query failure on this export). One more
            # trailing silence token adds 40 ms of silence after the speech.
            count += 1
        silence = np.full(count, SILENCE_TOKEN, dtype=np.int64)
        sequence = np.concatenate((voice.prompt_token[0], tokens, silence))[np.newaxis, :]
        wave = self.sessions["conditional_decoder"].run(None, {
            "speech_tokens": sequence.astype(np.int64),
            "speaker_embeddings": voice.speaker_embeddings.astype(self._speaker_dtype),
            "speaker_features": voice.speaker_features.astype(self._speaker_dtype),
        }, self._release_after_run())[0]
        return np.asarray(wave, dtype=np.float32).reshape(-1)

    def _release_after_run(self):
        """Vocoder activations scale with utterance length; return them after each one.

        Without this the memory arena keeps the largest utterance's peak for good.
        """
        if self.device != "cuda":
            return None
        import onnxruntime as ort

        options = ort.RunOptions()
        options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        return options

    def synthesize(
        self, text: str, voice: VoiceConditioning, rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        audio = self.decode(self.speech_tokens(text, voice, rng or np.random.default_rng()), voice)
        if not audio.size or not np.isfinite(audio).all():
            raise ValueError("Decoder returned empty or non-finite audio")
        return audio
