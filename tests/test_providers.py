# tests/test_providers.py
"""Unit and optional live integration tests for OVAT model providers.

Two tiers:
  1. Contract/unit tests (fast, no models or server required): class shapes,
     ABC guarantees, URL construction, client initialization.
  2. Integration tests (require exported OpenVINO models): automatically
     skipped when local models are unavailable.

OVMS providers verify client setup cleanly offline; full server round-trips
are covered by live integration suites.
"""
import json
import os

import pytest

from ovat.core.device_manager import DeviceManager
from ovat.core.model_manager import ModelManager
from ovat.core.model_server import ModelServer
from ovat.providers.base import (
    LLMProvider,
    EmbeddingsProvider,
    RetrieverProvider,
    VLMProvider,
)
from ovat.providers import llm_genai
from ovat.providers.llm_genai import GenAILLMProvider
from ovat.providers.embeddings_genai import GenAIEmbeddingsProvider
from ovat.providers.retriever_sqlitevec import SQLiteVecRetrieverProvider
from ovat.providers.vlm_genai import GenAIVLMProvider
from ovat.providers.llm_ovms import OVMSLLMProvider
from ovat.providers.embeddings_ovms import OVMSEmbeddingsProvider

# Where the real OpenVINO test models live. OVAT_TEST_MODELS_DIR makes these
# integration tests runnable on ANY machine (AI PC, a mentor's box); the old
# hardcoded personal path meant they silently skipped everywhere but one Mac.
MODELS_DIR = os.environ.get(
    "OVAT_TEST_MODELS_DIR", "/Users/lagmator22/OpenvinoDemo/OvaSearch/models"
)
LLM_MODEL = os.path.join(MODELS_DIR, "TinyLlama-1.1B-Chat-v1.0-INT4")
EMB_MODEL = os.path.join(MODELS_DIR, "bge-small-en-v1.5")
VLM_MODEL = os.path.join(MODELS_DIR, "Qwen2-VL-2B-Instruct-INT4")
DOG_IMG = os.environ.get(
    "OVAT_TEST_IMAGE", "/Users/lagmator22/OpenvinoDemo/OvaSearch/data/dog.jpg"
)

needs_llm = pytest.mark.skipif(not os.path.isdir(LLM_MODEL), reason="local LLM model not present")
needs_emb = pytest.mark.skipif(not os.path.isdir(EMB_MODEL), reason="local embedding model not present")
needs_vlm = pytest.mark.skipif(
    not (os.path.isdir(VLM_MODEL) and os.path.isfile(DOG_IMG)),
    reason="local VLM model or test image not present",
)


# ───────────────────────── DeviceManager (Layer 9) ─────────────────────────

def test_device_manager_runs():
    dm = DeviceManager()
    s = dm.summary()
    assert "CPU" in s["available"]
    assert s["whisper"] == "CPU"


def test_routing_falls_back_to_cpu():
    dm = DeviceManager()
    if dm.available == ["CPU"]:
        assert dm.get_llm_device() == "CPU"
        assert dm.get_embedding_device() == "CPU"


def test_summary_has_all_keys():
    dm = DeviceManager()
    assert set(dm.summary().keys()) == {"available", "llm", "embeddings", "whisper"}


# ───────────────────── Contract tests for sockets/plugs ────────────────────

def test_abcs_cannot_be_instantiated():
    for abc in (LLMProvider, EmbeddingsProvider, RetrieverProvider, VLMProvider):
        with pytest.raises(TypeError):
            abc()


def test_plugs_are_subclasses_of_their_sockets():
    assert issubclass(GenAILLMProvider, LLMProvider)
    assert issubclass(GenAIEmbeddingsProvider, EmbeddingsProvider)
    assert issubclass(SQLiteVecRetrieverProvider, RetrieverProvider)
    assert issubclass(GenAIVLMProvider, VLMProvider)
    assert issubclass(OVMSLLMProvider, LLMProvider)
    assert issubclass(OVMSEmbeddingsProvider, EmbeddingsProvider)


# ──────────── OVMS plugs + core classes (construct only, no server) ─────────

def test_ovms_providers_construct_without_server():
    # Building the OpenAI client doesn't connect; safe without OVMS running.
    OVMSLLMProvider(base_url="http://localhost:8000/v3", model="x")
    OVMSEmbeddingsProvider(base_url="http://localhost:8000/v3", model="y")


def test_model_server_builds_urls():
    s = ModelServer("my-model", port=9001)
    assert s.base_url == "http://localhost:9001/v3"
    assert s.health_url == "http://localhost:9001/v2/health/ready"
    assert s.process is None


def test_model_manager_stores_binary():
    assert ModelManager("ovms").ovms == "ovms"


# ──────────────── Integration tests (load real models, may skip) ───────────

@needs_llm
def test_genai_llm_returns_contract_shape():
    p = GenAILLMProvider(LLM_MODEL, max_new_tokens=16)
    r = p.chat([{"role": "user", "content": "Say hello."}])
    assert r["finish_reason"] == "stop"
    assert isinstance(r["content"], str) and len(r["content"]) > 0
    assert r["tool_calls"] is None


@needs_emb
def test_genai_embeddings_have_right_dim():
    vectors = GenAIEmbeddingsProvider(EMB_MODEL).embed(["hello", "world"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 384


@needs_emb
def test_retriever_finds_relevant_doc():
    retriever = SQLiteVecRetrieverProvider(GenAIEmbeddingsProvider(EMB_MODEL), dim=384)
    retriever.add(["Python is a language used for AI.", "The Eiffel Tower is in Paris."])
    hits = retriever.retrieve("what do people code machine learning in?", top_k=1)
    assert hits[0]["text"] == "Python is a language used for AI."


@needs_vlm
def test_genai_vlm_describes_image():
    out = GenAIVLMProvider(VLM_MODEL, max_new_tokens=32).generate(
        "Describe this image in one sentence.", [DOG_IMG]
    )
    assert "dog" in out.lower()
    # "dog" alone passed against broken output: on an ARM Mac the CPU's f16
    # default turned the answer into "The image features a dog!!!!!!...",
    # which still contains the word.
    assert "!!!" not in out, out


# f16 on an ARM CPU turns Qwen2-VL's answer into "!!!!": NaN logits, token 0.

class _FakeCore:
    def __init__(self, precision):
        self.precision = precision

    def get_property(self, device, name):
        assert (device, name) == ("CPU", "INFERENCE_PRECISION_HINT")
        return self.precision


def test_an_f16_cpu_is_kept_in_f32_for_the_vision_model():
    import openvino as ov

    from ovat.providers.vlm_genai import _precision_properties

    assert _precision_properties("CPU", _FakeCore(ov.Type.f16)) == {
        "INFERENCE_PRECISION_HINT": "f32"}


def test_a_cpu_that_is_not_f16_and_other_devices_keep_their_defaults():
    import openvino as ov

    from ovat.providers.vlm_genai import _precision_properties

    assert _precision_properties("CPU", _FakeCore(ov.Type.f32)) == {}
    assert _precision_properties("CPU", _FakeCore(ov.Type.bf16)) == {}
    assert _precision_properties("GPU", _FakeCore(ov.Type.f16)) == {}


def test_the_vision_pipeline_is_built_with_those_properties(monkeypatch):
    from ovat.providers import vlm_genai

    seen = {}

    def fake_pipeline(path, device, **props):
        seen.update(path=path, device=device, props=props)
        return object()

    monkeypatch.setattr(vlm_genai.ov_genai, "VLMPipeline", fake_pipeline)
    monkeypatch.setattr(vlm_genai, "_precision_properties",
                        lambda device: {"INFERENCE_PRECISION_HINT": "f32"})
    vlm_genai.GenAIVLMProvider("some/model", "CPU")
    assert seen["props"] == {"INFERENCE_PRECISION_HINT": "f32"}


class _RecordingVLMPipe:
    """Records what the vision provider hands VLMPipeline.generate."""

    def __init__(self):
        self.chat_open = False
        self.calls = []

    def start_chat(self):
        self.chat_open = True

    def finish_chat(self):
        self.chat_open = False

    def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs,
                           "in_chat": self.chat_open})
        return "A description."


def _vision_provider(monkeypatch, model_path):
    from ovat.providers import vlm_genai

    pipe = _RecordingVLMPipe()
    monkeypatch.setattr(vlm_genai.ov_genai, "VLMPipeline",
                        lambda path, device, **props: pipe)
    return vlm_genai.GenAIVLMProvider(model_path, "CPU"), pipe


def _png(tmp_path):
    from PIL import Image

    path = tmp_path / "pixel.png"
    Image.new("RGB", (4, 4), "blue").save(path)
    return str(path)


def test_a_unified_vision_model_describes_without_thinking(tmp_path,
                                                           monkeypatch):
    """Measured on the AI PC with Qwen3.5-4B on the GPU: the tool returned the
    model's reasoning ("The user wants a description... 1. Identify") cut at
    the 200-token cap, so the agent never got a description. Turning thinking
    off in the chat template gave the description in 13-138 tokens (0.7-4.3 s)
    instead of 255-452 tokens (8.3-13.9 s) for the reasoning to finish."""
    import openvino_genai as ov_genai

    provider, pipe = _vision_provider(monkeypatch, _unified_export(tmp_path))
    provider.generate("Describe this image.", [_png(tmp_path)])

    (call,) = pipe.calls
    prompt = call["prompt"]
    assert isinstance(prompt, ov_genai.ChatHistory), (
        "a unified model was asked with a plain string, so its template "
        "thinks first")
    assert prompt.get_extra_context() == {"enable_thinking": False}
    assert prompt.get_messages()[-1]["content"] == "Describe this image."
    assert len(call["kwargs"]["images"]) == 1


def test_a_plain_vision_model_keeps_its_chat_session_path(tmp_path,
                                                          monkeypatch):
    """Qwen2-VL has no thinking switch; its path must not change."""
    folder = tmp_path / "Qwen2-VL-2B-Instruct-INT4"
    folder.mkdir()
    for name in ("openvino_language_model.xml",
                 "openvino_text_embeddings_model.xml",
                 "openvino_vision_embeddings_model.xml"):
        (folder / name).write_text("")
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen2_vl"}))

    provider, pipe = _vision_provider(monkeypatch, str(folder))
    provider.generate("Describe this image.", [_png(tmp_path)])

    (call,) = pipe.calls
    assert call["prompt"] == "Describe this image."
    assert call["in_chat"] is True


# The generation cap: a number caps the answer, None means "until EOS".

class _FakePipe:
    """Records the kwargs GenAILLMProvider hands openvino_genai."""

    def __init__(self):
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append(kwargs)
        return "generated"


def _fake_genai_provider(monkeypatch, **kwargs):
    pipe = _FakePipe()
    monkeypatch.setattr(llm_genai.ov_genai, "LLMPipeline",
                        lambda path, device: pipe)
    return GenAILLMProvider("model-dir", **kwargs), pipe


def test_generation_is_capped_by_default(monkeypatch):
    """The default must stay a real cap, not openvino_genai's 2**64-1.

    A base model or a bad chat template can fail to emit EOS, and uncapped
    that means minutes of CPU generation with the UI frozen.
    """
    provider, pipe = _fake_genai_provider(monkeypatch)
    assert provider.max_new_tokens == 256
    provider.chat([{"role": "user", "content": "hi"}])
    assert pipe.calls[-1]["max_new_tokens"] == 256


def test_none_omits_the_cap_entirely(monkeypatch):
    # Passing None through would not be read as a number: the argument has to
    # be absent for openvino_genai to mean "no cap".
    provider, pipe = _fake_genai_provider(monkeypatch, max_new_tokens=None)
    provider.chat([{"role": "user", "content": "hi"}])
    assert "max_new_tokens" not in pipe.calls[-1]


def test_the_cap_is_re_read_per_call_so_it_can_be_retuned_live(monkeypatch):
    # This is what lets the TUI's /tokens work without a ~30s model reload.
    provider, pipe = _fake_genai_provider(monkeypatch)
    provider.chat([{"role": "user", "content": "hi"}])
    provider.max_new_tokens = 1024
    provider.chat([{"role": "user", "content": "hi"}])
    provider.max_new_tokens = None
    provider.chat([{"role": "user", "content": "hi"}])
    assert pipe.calls[0]["max_new_tokens"] == 256
    assert pipe.calls[1]["max_new_tokens"] == 1024
    assert "max_new_tokens" not in pipe.calls[2]


def test_the_cap_applies_on_the_streaming_path_too(monkeypatch):
    provider, pipe = _fake_genai_provider(monkeypatch, max_new_tokens=64)
    provider.chat([{"role": "user", "content": "hi"}], on_token=lambda t: False)
    assert pipe.calls[-1]["max_new_tokens"] == 64
    assert "streamer" in pipe.calls[-1]        # still streaming


# Unified multimodal models load through VLMPipeline, not LLMPipeline.

def _unified_export(tmp_path, name="Qwen3.5-0.8B-int4-ov"):
    """The real Qwen3.5 file layout (verified against the downloaded repo)."""
    folder = tmp_path / name
    folder.mkdir()
    for f in ("openvino_language_model.xml",
              "openvino_text_embeddings_model.xml",
              "openvino_vision_embeddings_model.xml"):
        (folder / f).write_text("")
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5",
         "architectures": ["Qwen3_5ForConditionalGeneration"]}))
    return str(folder)


class _FakeVLMPipe(_FakePipe):
    """VLMPipeline has the chat-session calls LLMPipeline does not."""

    def __init__(self):
        super().__init__()
        self.chat_open = False

    def start_chat(self):
        self.chat_open = True

    def finish_chat(self):
        self.chat_open = False


def test_a_unified_model_loads_through_vlm_pipeline(tmp_path, monkeypatch):
    """MEASURED, not guessed: on the real Qwen3.5-0.8B, LLMPipeline builds
    fine and then dies at generate() with

        Port for tensor name input_ids was not found.

    VLMPipeline answers the same prompt in 1.3s. Choosing the wrong one is a
    C++ traceback on the user's first question, so the choice is asserted.
    """
    vlm_pipe = _FakeVLMPipe()

    def _boom(*a, **k):
        raise AssertionError("LLMPipeline cannot generate from this export")

    monkeypatch.setattr(llm_genai.ov_genai, "LLMPipeline", _boom)
    monkeypatch.setattr(llm_genai.ov_genai, "VLMPipeline",
                        lambda path, device: vlm_pipe)

    provider = GenAILLMProvider(_unified_export(tmp_path), max_new_tokens=32)
    out = provider.chat([{"role": "user", "content": "hi"}])

    assert out["content"] == "generated"
    assert vlm_pipe.calls[-1]["max_new_tokens"] == 32
    # VLMPipeline.generate REQUIRES images; omitting it is a TypeError.
    assert vlm_pipe.calls[-1]["images"] == []


def test_a_plain_text_export_still_uses_llm_pipeline(tmp_path, monkeypatch):
    """The fix must not reroute ordinary text models through VLMPipeline."""
    folder = tmp_path / "Llama-3.2-3B-Instruct-INT4"
    folder.mkdir()
    (folder / "openvino_model.xml").write_text("")
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))

    pipe = _FakePipe()
    monkeypatch.setattr(llm_genai.ov_genai, "LLMPipeline",
                        lambda path, device: pipe)
    monkeypatch.setattr(llm_genai.ov_genai, "VLMPipeline",
                        lambda *a, **k: pytest.fail("should not be used"))

    provider = GenAILLMProvider(str(folder), max_new_tokens=16)
    provider.chat([{"role": "user", "content": "hi"}])
    assert "images" not in pipe.calls[-1]        # the text path, unchanged


def test_model_manager_always_passes_the_repository_path(monkeypatch):
    """`ovms --list_models` alone has no repository to list and exits
    non-zero, which is why `ovat models list` never worked."""
    calls = []

    class Result:
        returncode = 0
        stdout = "Qwen3-8B-int4-ov\n"
        stderr = ""

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return Result()

    monkeypatch.setattr("ovat.core.model_manager.subprocess.run", fake_run)
    mgr = ModelManager("ovms")

    assert mgr.list_models("C:/models") == ["Qwen3-8B-int4-ov"]
    assert "--model_repository_path" in calls[-1]
    assert "C:/models" in calls[-1]

    mgr.pull("OpenVINO/x", "C:/models")
    assert "--model_repository_path" in calls[-1]


def test_model_manager_reports_a_refusal_as_a_readable_error(monkeypatch):
    class Result:
        returncode = 1
        stdout = ""
        stderr = "  no such repository  "

    monkeypatch.setattr("ovat.core.model_manager.subprocess.run",
                        lambda cmd, **kw: Result())
    with pytest.raises(RuntimeError, match="no such repository"):
        ModelManager("ovms").list_models()


def test_a_v1_url_against_ovms_names_the_path_and_the_fix():
    """OVMS serves /v3. A /v1 base_url is plano's listener path.

    Copy the plano example, run without plano, and OVMS answers every request
    with `400 {'error': 'Invalid request URL'}` -- a message that names neither
    the path nor the fix, while the server itself is perfectly healthy. Hit in
    the TUI chat screen on a real AI PC.
    """
    from ovat.providers.llm_ovms import OVMSLLMProvider

    provider = OVMSLLMProvider(base_url="http://localhost:8000/v1", model="m")
    explained = provider._explain(
        Exception("Error code: 400 - {'error': 'Invalid request URL'}"))

    message = str(explained)
    assert "/v1" in message and "/v3" in message
    assert "plano" in message
    assert "http://localhost:8000/v3" in message      # the corrected URL


def test_an_unrelated_failure_is_passed_through_untouched():
    """Only URL errors get the URL explanation. A connection refused rewritten
    as advice about /v3 would send the reader somewhere useless."""
    from ovat.providers.llm_ovms import OVMSLLMProvider

    provider = OVMSLLMProvider(base_url="http://localhost:8000/v3", model="m")
    original = Exception("Connection refused")
    assert provider._explain(original) is original


def test_the_npu_prompt_cap_error_names_the_setting_that_fixes_it():
    """OVMS reports it as a Mediapipe graph failure, which is unactionable.

    Verbatim from an AI PC serving on NPU:

        Error code: 400 - {'error': 'Mediapipe execution failed. MP status -
        INVALID_ARGUMENT: CalculatorGraph::Run() failed: Calculator::Process()
        for node "LLMExecutor" failed: Input length exceeds the maximum
        allowed length'}

    Nothing there says "prompt too long", let alone which knob raises the cap.
    Errors are for users: the same fact, in a sentence, naming the fix.
    """
    from ovat.providers.llm_ovms import OVMSLLMProvider

    provider = OVMSLLMProvider(base_url="http://localhost:8000/v3", model="m")
    raw = Exception(
        "Error code: 400 - {'error': 'Mediapipe execution failed. MP status - "
        "INVALID_ARGUMENT: CalculatorGraph::Run() failed: \\nCalculator::"
        "Process() for node \"LLMExecutor\" failed: Input length exceeds the "
        "maximum allowed length'}")

    explained = str(provider._explain(raw))
    assert "ovms_max_prompt_len" in explained
    assert "1024" in explained
    # and it must not send the reader off shortening their question, which is
    # the obvious wrong move: the tool schemas are most of the prompt
    assert "tool schema" in explained


def test_an_unrelated_error_is_passed_through_untouched():
    """Only errors this can actually explain get rewritten."""
    from ovat.providers.llm_ovms import OVMSLLMProvider

    provider = OVMSLLMProvider(base_url="http://localhost:8000/v3", model="m")
    original = Exception("connection reset by peer")
    assert provider._explain(original) is original


class _RecordingPipe(_FakePipe):
    """Also records WHAT was asked, not only the generation kwargs."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def generate(self, inputs, **kwargs):
        self.inputs.append(inputs)
        return super().generate(inputs, **kwargs)


def test_the_conversation_reaches_the_model_as_a_conversation(monkeypatch):
    """_format flattened the messages into "role: content" lines and passed
    ONE string, and LLMPipeline then applied the model's chat template on top.
    Rendered with a real tokenizer (TinyLlama), the whole conversation --
    system prompt included -- arrived as a single USER message full of fake
    role labels, ending in a dangling "assistant:" inside that user turn.

    A ChatHistory hands the pipeline the real roles, so the template it
    applies is the one the model was trained on."""
    pipe = _RecordingPipe()
    monkeypatch.setattr(llm_genai.ov_genai, "LLMPipeline",
                        lambda path, device: pipe)
    provider = GenAILLMProvider("model-dir")
    messages = [{"role": "system", "content": "be terse"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "again"}]
    provider.chat(messages)

    sent = pipe.inputs[-1]
    assert isinstance(sent, llm_genai.ov_genai.ChatHistory), (
        f"the model was sent a {type(sent).__name__}, not a conversation")
    assert [(m["role"], m["content"]) for m in sent.get_messages()] == \
        [(m["role"], m["content"]) for m in messages]


def test_the_thinking_switch_reaches_the_local_model(monkeypatch):
    """The local engine is where the cap ran out: /chat on the AI PC."""
    pipe = _RecordingPipe()
    monkeypatch.setattr(llm_genai.ov_genai, "LLMPipeline",
                        lambda path, device: pipe)
    GenAILLMProvider("model-dir", enable_thinking=False).chat(
        [{"role": "user", "content": "hi"}])
    assert pipe.inputs[-1].get_extra_context() == {"enable_thinking": False}


def test_a_unified_model_gets_the_switch_too(tmp_path, monkeypatch):
    """Qwen3.5 is the model the switch is FOR. Setting it moves the unified
    path onto a ChatHistory as well; leaving it unset keeps that path exactly
    as verified on the AI PC."""
    vlm_pipe = _FakeVLMPipe()
    vlm_pipe.inputs = []
    original = vlm_pipe.generate

    def generate(inputs, **kwargs):
        vlm_pipe.inputs.append(inputs)
        return original(inputs, **kwargs)

    vlm_pipe.generate = generate
    monkeypatch.setattr(llm_genai.ov_genai, "VLMPipeline",
                        lambda path, device: vlm_pipe)
    folder = _unified_export(tmp_path)

    GenAILLMProvider(folder, enable_thinking=False).chat(
        [{"role": "user", "content": "hi"}])
    sent = vlm_pipe.inputs[-1]
    assert isinstance(sent, llm_genai.ov_genai.ChatHistory)
    assert sent.get_extra_context() == {"enable_thinking": False}

    GenAILLMProvider(folder).chat([{"role": "user", "content": "hi"}])
    assert isinstance(vlm_pipe.inputs[-1], str), "the verified path changed"


def _chunk(content=None, tool_calls=None, finish_reason=None, usage=None):
    from types import SimpleNamespace
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choices = ([SimpleNamespace(delta=delta, finish_reason=finish_reason)]
               if (content is not None or tool_calls is not None
                   or finish_reason is not None) else [])
    return SimpleNamespace(choices=choices, usage=usage)


def test_ovms_provider_streams_content_and_rebuilds_the_reply():
    from types import SimpleNamespace
    provider = OVMSLLMProvider(base_url="http://localhost:8000/v3", model="m")
    called = {}

    def fake_create(**kwargs):
        called.update(kwargs)
        return iter([
            _chunk(content="New hires "),
            _chunk(content="get 20 days.", finish_reason="stop"),
            _chunk(usage=SimpleNamespace(prompt_tokens=40,
                                         completion_tokens=6)),
        ])

    provider.client.chat.completions.create = fake_create
    tokens = []
    out = provider.chat([{"role": "user", "content": "hi"}],
                        on_token=tokens.append)
    assert called["stream"] is True
    assert called["stream_options"] == {"include_usage": True}
    assert tokens == ["New hires ", "get 20 days."]
    assert out["content"] == "New hires get 20 days."
    assert out["finish_reason"] == "stop"
    assert out["tool_calls"] is None
    assert out["usage"] == {"prompt_tokens": 40, "completion_tokens": 6}


def test_ovms_provider_accumulates_streamed_tool_calls_by_index():
    from types import SimpleNamespace
    provider = OVMSLLMProvider(base_url="http://localhost:8000/v3", model="m")

    def tc(index, id=None, name=None, arguments=None):
        return SimpleNamespace(
            index=index, id=id,
            function=SimpleNamespace(name=name, arguments=arguments))

    provider.client.chat.completions.create = lambda **kw: iter([
        _chunk(tool_calls=[tc(0, id="call_1", name="search_docs",
                              arguments='{"qu')]),
        _chunk(tool_calls=[tc(0, arguments='ery": "leave"}')]),
        _chunk(finish_reason="tool_calls"),
    ])
    tokens = []
    out = provider.chat([{"role": "user", "content": "hi"}],
                        on_token=tokens.append)
    assert tokens == []
    assert len(out["tool_calls"]) == 1
    call = out["tool_calls"][0]
    assert call.id == "call_1"
    assert call.function.name == "search_docs"
    assert call.function.arguments == '{"query": "leave"}'


def test_streamed_tool_calls_without_a_server_id_get_unique_ids():
    """The fallback id was "call_0", "call_1" on EVERY reply, so when a
    server sent no ids, two turns of one conversation carried the same
    tool-call id and their results could not be told apart."""
    from types import SimpleNamespace
    provider = OVMSLLMProvider(base_url="http://localhost:8000/v3", model="m")

    def tc(index):
        return SimpleNamespace(
            index=index, id=None,
            function=SimpleNamespace(name="search_docs", arguments="{}"))

    provider.client.chat.completions.create = lambda **kw: iter([
        _chunk(tool_calls=[tc(0), tc(1)]),
        _chunk(finish_reason="tool_calls"),
    ])
    ids = []
    for _ in range(2):                       # two replies, as in two turns
        out = provider.chat([{"role": "user", "content": "hi"}],
                            on_token=lambda piece: None)
        ids += [call.id for call in out["tool_calls"]]
    assert len(set(ids)) == 4, ids
    assert all(i.startswith("call_") for i in ids)


def test_ovms_provider_does_not_stream_on_npu_so_usage_survives():
    from ovat.agent.factory import build_llm
    from ovat.config.workflow import WorkflowConfig
    npu_llm = build_llm(WorkflowConfig(model={"name": "m", "device": "NPU"}))
    gpu_llm = build_llm(WorkflowConfig(model={"name": "m", "device": "GPU"}))
    assert npu_llm.stream is False
    assert gpu_llm.stream is True


def test_the_whisper_pipeline_is_built_with_the_cpu_precision_rule(monkeypatch, tmp_path):
    """On Apple Silicon the default f16 made Whisper answer 'Today!!!!!...'."""
    import openvino_genai as ov_genai
    from ovat.core import precision
    from ovat.tools import transcribe
    seen = {}

    class FakePipeline:
        def __init__(self, *args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs
    monkeypatch.setattr(ov_genai, "WhisperPipeline", FakePipeline)
    monkeypatch.setattr(precision, "precision_properties",
                        lambda device, core=None: {"INFERENCE_PRECISION_HINT": "f32"})
    monkeypatch.setattr(transcribe, "_pipelines", {})
    transcribe._load_cached_pipeline((str(tmp_path), "CPU"))
    assert seen["kwargs"] == {"INFERENCE_PRECISION_HINT": "f32"}


def test_ovms_providers_and_close_agent_close_http_clients():
    """OVMSLLMProvider and OVMSEmbeddingsProvider own httpx connection pools via
    OpenAI() and must close them when close() or close_agent() runs."""
    from ovat.agent.factory import build_agent, close_agent
    from ovat.config.workflow import WorkflowConfig

    llm = OVMSLLMProvider(base_url="http://localhost:8000/v3", model="x")
    emb = OVMSEmbeddingsProvider(base_url="http://localhost:8000/v3", model="y")
    closed = []
    llm.client.close = lambda: closed.append("llm")
    emb.client.close = lambda: closed.append("emb")
    llm.close()
    emb.close()
    assert closed == ["llm", "emb"]

    agent = build_agent(WorkflowConfig(model={"name": "m"}), skip_rag=True)
    agent_closed = []
    agent.llm.client.close = lambda: agent_closed.append("agent_llm")
    close_agent(agent)
    assert agent_closed == ["agent_llm"]


def test_a_runaway_list_of_tool_calls_is_cut_off_while_it_streams():
    """68 calls took a 4B model two minutes to write, and none past the
    eighth would run. Hanging up ends the generation on the server."""
    from types import SimpleNamespace

    from ovat.providers.base import MAX_CALLS_PER_REPLY
    provider = OVMSLLMProvider(base_url="http://localhost:8000/v3", model="m")
    sent, closed = [], []

    class Stream:
        def __iter__(self):
            for i in range(68):
                sent.append(i)
                yield _chunk(tool_calls=[SimpleNamespace(
                    index=i, id=f"c{i}", function=SimpleNamespace(
                        name="read_file", arguments="{}"))])

        def close(self):
            closed.append(True)

    provider.client.chat.completions.create = lambda **kw: Stream()
    out = provider.chat([{"role": "user", "content": "hi"}],
                        on_token=lambda piece: None)
    assert len(out["tool_calls"]) == MAX_CALLS_PER_REPLY
    assert out["finish_reason"] == "tool_calls"
    assert len(sent) == MAX_CALLS_PER_REPLY + 1 and closed == [True]
