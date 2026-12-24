"""ONNX Turbo engine logic, checked with fake graph sessions (no model files needed)."""

from types import SimpleNamespace

import numpy as np
import pytest

from ciel.audio import turbo_onnx
from ciel.audio.turbo_onnx import (
    END_OF_TEXT,
    SILENCE_TOKEN,
    START_SPEECH_TOKEN,
    STOP_SPEECH_TOKEN,
    Sampling,
    TurboOnnx,
    VoiceConditioning,
    normalize_text,
    process_logits,
    sample_token,
)


@pytest.mark.parametrize(("text", "expected"), [
    ("hello there", "Hello there."),
    ("Wait…   what:  really?", "Wait,  what, really?"),
    ("“Quoted” — it’s fine", '"Quoted" - it\'s fine.'),
    ("Already done!", "Already done!"),
    ("A list ,", "A list,"),
])
def test_text_normalization_matches_chatterbox(text, expected):
    assert normalize_text(text) == expected


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        normalize_text("")


def test_processors_apply_turbo_order_and_semantics():
    logits = np.array([4.0, 3.0, 2.0, 1.0, -1.0, -2.0])
    sampling = Sampling(temperature=0.5, top_k=4, top_p=1.0, repetition_penalty=2.0)
    scores = process_logits(logits, np.array([0, 3, 3]), sampling)
    # Temperature doubles, top-4 keeps 8/6/4/2, then the penalty halves seen positives.
    np.testing.assert_allclose(scores[:4], [4.0, 6.0, 4.0, 1.0])
    assert np.isneginf(scores[4:]).all()


def test_repetition_penalty_pushes_negative_scores_further_down():
    scores = process_logits(np.array([-1.0, 0.5]), np.array([0]),
                            Sampling(temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.2))
    np.testing.assert_allclose(scores, [-1.2, 0.5])


def test_top_p_keeps_the_smallest_set_reaching_the_mass():
    probabilities = np.array([0.5, 0.3, 0.15, 0.05])
    scores = process_logits(np.log(probabilities), np.array([], dtype=np.int64),
                            Sampling(temperature=1.0, top_k=0, top_p=0.9, repetition_penalty=1.0))
    assert np.isfinite(scores[:3]).all() and np.isneginf(scores[3])


def test_top_p_always_keeps_the_most_likely_token():
    scores = process_logits(np.array([10.0, 0.0, 0.0]), np.array([], dtype=np.int64),
                            Sampling(temperature=1.0, top_k=0, top_p=0.01, repetition_penalty=1.0))
    assert np.isfinite(scores[0]) and np.isneginf(scores[1:]).all()


def test_sampling_never_draws_filtered_tokens_and_is_seeded():
    scores = np.array([-np.inf, 0.0, 1.0, -np.inf])
    draws = [sample_token(scores, np.random.default_rng(seed)) for seed in range(200)]
    assert set(draws) == {1, 2}
    assert sample_token(scores, np.random.default_rng(7)) == sample_token(
        scores, np.random.default_rng(7))
    with pytest.raises(ValueError):
        sample_token(np.full(3, -np.inf), np.random.default_rng(0))


class FakeEmbed:
    """Mimics the export: the last two ids use the speech table, 50256 -> start token."""

    def __init__(self):
        self.calls = []

    def run(self, _outputs, feed):
        ids = feed["input_ids"]
        self.calls.append(ids.copy())
        text, speech = ids[:, :-2], np.where(ids[:, -2:] == END_OF_TEXT, START_SPEECH_TOKEN,
                                             ids[:, -2:])
        rows = np.concatenate((text.astype(np.float32), -speech.astype(np.float32)), axis=1)
        return [np.repeat(rows[..., None], 2, axis=2)]


def engine(device="cpu"):
    """A TurboOnnx with fake graphs and tokenizer; ``__init__`` needs real model files."""
    model = object.__new__(TurboOnnx)
    model.device = device
    model.sampling = Sampling()
    model.tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens: SimpleNamespace(ids=[11, 12, 13]))
    model.sessions = {"embed_tokens": FakeEmbed()}
    model._embeds_dtype = np.float32
    model._speaker_dtype = np.float32
    return model


def test_prompt_has_text_then_exactly_one_start_token():
    model = engine()
    embeds = model.prompt_embeds("hi")
    np.testing.assert_array_equal(model.sessions["embed_tokens"].calls[0],
                                  [[11, 12, 13, END_OF_TEXT, END_OF_TEXT]])
    np.testing.assert_array_equal(embeds[0, :, 0], [11, 12, 13, -START_SPEECH_TOKEN])


class FakeCache:
    """Return logits that force a fixed token sequence, then the stop token."""

    def __init__(self, tokens):
        self.tokens = [*tokens, STOP_SPEECH_TOKEN]
        self.feeds = []

    def step(self, feed):
        self.feeds.append(feed)
        logits = np.full((1, 1, STOP_SPEECH_TOKEN + 1), -1e4, dtype=np.float32)
        logits[0, 0, self.tokens[len(self.feeds) - 1]] = 1e4
        return logits


def test_generation_advances_positions_and_omits_stop_token():
    model = engine()
    cache = FakeCache([5, 9, 5])
    model._new_cache = lambda: cache
    voice = VoiceConditioning(np.zeros((1, 2, 2), np.float32), np.zeros((1, 4), np.int64),
                              np.zeros((1, 192), np.float32), np.zeros((1, 8, 80), np.float32))
    tokens = model.speech_tokens("hi", voice, np.random.default_rng(0))
    np.testing.assert_array_equal(tokens, [5, 9, 5])
    prompt = 2 + 4  # conditioning + three text ids + one start token
    np.testing.assert_array_equal(cache.feeds[0]["position_ids"], [np.arange(prompt)])
    assert [feed["position_ids"].item() for feed in cache.feeds[1:]] == [6, 7, 8]
    assert [feed["attention_mask"].shape[1] for feed in cache.feeds] == [6, 7, 8, 9]
    assert cache.feeds[1]["inputs_embeds"][0, 0, 0] == -5  # the sampled token, speech table


class FakeDecoder:
    def __init__(self):
        self.tokens = None

    def run(self, _outputs, feed, _options=None):
        self.tokens = feed["speech_tokens"]
        return [np.ones((1, 480), dtype=np.float32)]


@pytest.mark.parametrize(("device", "new", "silence"), [
    ("cpu", 22, 3),   # 7 + 22 + 3 = 32 is fine on CPU
    ("cuda", 22, 4),  # but cuDNN fails on a multiple of 32, so pad once
    ("cuda", 23, 3),
])
def test_decoder_input_adds_silence_and_avoids_cudnn_failure(device, new, silence):
    model = engine(device)
    decoder = FakeDecoder()
    model.sessions["conditional_decoder"] = decoder
    voice = VoiceConditioning(np.zeros((1, 3, 4), np.float32), np.arange(7)[None],
                              np.zeros((1, 192), np.float32), np.zeros((1, 14, 80), np.float32))
    tokens = np.append(np.arange(new) + 100, START_SPEECH_TOKEN)  # out-of-range is dropped
    audio = model.decode(tokens, voice)
    sent = decoder.tokens[0]
    assert audio.dtype == np.float32 and audio.size == 480
    np.testing.assert_array_equal(sent[:7], np.arange(7))
    np.testing.assert_array_equal(sent[7:7 + new], np.arange(new) + 100)
    assert list(sent[7 + new:]) == [SILENCE_TOKEN] * silence


def test_conditioning_round_trip_and_validation(tmp_path):
    voice = VoiceConditioning(np.ones((1, 5, 1024), np.float32), np.arange(4)[None],
                              np.ones((1, 192), np.float32), np.ones((1, 8, 80), np.float32))
    path = tmp_path / "voice.npz"
    voice.save(path)
    loaded = VoiceConditioning.load(path)
    np.testing.assert_array_equal(loaded.prompt_token, voice.prompt_token)
    assert not list(tmp_path.glob("*.tmp*"))
    with pytest.raises(ValueError):
        VoiceConditioning(np.ones((1, 5, 1024), np.float32), np.arange(4)[None],
                          np.ones((1, 10), np.float32), np.ones((1, 8, 80), np.float32)).validate()


def test_graph_path_rejects_unknown_dtype_and_missing_weights(tmp_path):
    with pytest.raises(ValueError):
        turbo_onnx.graph_path(tmp_path, "language_model", "int3")
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "language_model_fp16.onnx").touch()
    with pytest.raises(FileNotFoundError):
        turbo_onnx.graph_path(tmp_path, "language_model", "fp16")


def test_cpu_graphs_get_int8_compute_only_where_unset(tmp_path):
    onnx = pytest.importorskip("onnx")
    helper = onnx.helper
    nodes = [
        helper.make_node("MatMulNBits", ["x", "w"], ["y"], domain="com.microsoft", bits=8),
        helper.make_node("MatMulNBits", ["y", "w"], ["z"], domain="com.microsoft",
                         accuracy_level=1),
    ]
    graph = helper.make_graph(nodes, "g", [], [])
    path = tmp_path / "g.onnx"
    onnx.save(helper.make_model(graph), path)
    patched = onnx.load_from_string(turbo_onnx.int8_compute_graph(path))
    levels = [next(a.i for a in node.attribute if a.name == "accuracy_level")
              for node in patched.graph.node]
    assert levels == [turbo_onnx.INT8_COMPUTE, 1]
    plain = tmp_path / "plain.onnx"
    onnx.save(helper.make_model(helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])], "p", [], [])), plain)
    assert turbo_onnx.int8_compute_graph(plain) is None


class FlakyDecoder:
    """Fails once (as cuDNN occasionally does on CUDA), then decodes."""

    def __init__(self, failures):
        self.failures, self.lengths = failures, []

    def run(self, _outputs, feed, _options=None):
        self.lengths.append(feed["speech_tokens"].shape[1])
        if len(self.lengths) <= self.failures:
            raise RuntimeError("CUDNN_BACKEND_API_FAILED")
        return [np.ones((1, 480), dtype=np.float32)]


def voice_with_prompt(tokens):
    return VoiceConditioning(np.zeros((1, 3, 4), np.float32), np.arange(tokens)[None],
                             np.zeros((1, 192), np.float32), np.zeros((1, 14, 80), np.float32))


def test_cuda_decoder_failure_retries_once_with_a_different_length():
    model = engine("cuda")
    model.sessions["conditional_decoder"] = decoder = FlakyDecoder(failures=1)
    assert model.decode(np.arange(20) + 100, voice_with_prompt(7)).size == 480
    assert decoder.lengths == [30, 31]


def test_decoder_failure_is_raised_after_the_retry_and_on_cpu():
    model = engine("cuda")
    model.sessions["conditional_decoder"] = FlakyDecoder(failures=2)
    with pytest.raises(RuntimeError):
        model.decode(np.arange(20) + 100, voice_with_prompt(7))
    cpu = engine("cpu")
    cpu.sessions["conditional_decoder"] = decoder = FlakyDecoder(failures=1)
    with pytest.raises(RuntimeError):
        cpu.decode(np.arange(20) + 100, voice_with_prompt(7))
    assert decoder.lengths == [30]
