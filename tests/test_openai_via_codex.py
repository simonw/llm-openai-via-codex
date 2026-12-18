import json
from unittest.mock import patch

import llm
from llm.parts import ToolCallPart, ToolResultPart
import pytest

from llm_openai_via_codex import (
    AsyncCodexResponsesModel,
    BorrowKeyError,
    CodexResponsesModel,
    _fetch_codex_models,
    DEFAULT_MODELS,
)


def test_plugin_is_installed():
    import llm_openai_via_codex


def test_models_are_registered():
    with patch("llm_openai_via_codex._fetch_codex_models", return_value=DEFAULT_MODELS):
        model_ids = [model.model_id for model in llm.get_models()]
    # At least the default models should be registered (or fetched ones)
    # Check the prefix is correct
    codex_models = [m for m in model_ids if m.startswith("openai-codex/")]
    assert len(codex_models) > 0


def test_model_id_prefix():
    model = CodexResponsesModel("gpt-5.4")
    assert model.model_id == "openai-codex/gpt-5.4"
    assert model.model_name == "gpt-5.4"
    assert str(model) == "OpenAI Codex: openai-codex/gpt-5.4"


def test_model_needs_no_key():
    model = CodexResponsesModel("gpt-5.4")
    assert model.needs_key is None


def test_model_can_stream():
    model = CodexResponsesModel("gpt-5.4")
    assert model.can_stream is True


def test_build_kwargs_basic():
    model = CodexResponsesModel("gpt-5.4")
    prompt = llm.Prompt(model=model, prompt="Hello")
    kwargs = model._build_kwargs(prompt, None)
    assert kwargs["model"] == "gpt-5.4"
    assert kwargs["store"] is False
    assert kwargs["stream"] is True
    assert "reasoning" not in kwargs
    assert kwargs["instructions"] == "You are a helpful assistant."
    assert kwargs["input"] == [{"role": "user", "content": "Hello"}]


def test_build_kwargs_with_system():
    model = CodexResponsesModel("gpt-5.4")
    prompt = llm.Prompt(model=model, prompt="Hello", system="Be brief.")
    kwargs = model._build_kwargs(prompt, None)
    assert kwargs["instructions"] == "Be brief."


@pytest.mark.parametrize("model_class", [CodexResponsesModel, AsyncCodexResponsesModel])
def test_chain_with_messages_only(model_class):
    # Datasette Agent includes the current question in messages, along
    # with a second text part describing any tables the user tagged.
    model = model_class("gpt-5.4")
    history = [llm.user("Count #books.", "\n\nTable: books(id, title)")]
    chain = model.chain(None, messages=history, system="Use SQL.")
    first = {"role": "user", "content": "Count #books.\n\nTable: books(id, title)"}
    kwargs = model._build_kwargs(chain.prompt, chain.conversation)
    assert kwargs["instructions"] == "Use SQL."
    assert kwargs["input"] == [first]

    history.extend([llm.assistant("Three."), llm.user("List them.")])
    chain = model.chain(None, messages=history, system="Use SQL.")
    assert model._build_kwargs(chain.prompt, chain.conversation)["input"] == [
        first,
        {"role": "assistant", "content": "Three."},
        {"role": "user", "content": "List them."},
    ]


def test_tool_history_without_spurious_user_message():
    model = CodexResponsesModel("gpt-5.4")
    chain = model.chain(
        None,
        messages=[
            llm.system("Use tools."),
            llm.user("Count books."),
            llm.assistant(
                "Checking.",
                ToolCallPart(
                    name="count", arguments={"table": "books"}, tool_call_id="c1"
                ),
            ),
            llm.tool_message(
                ToolResultPart(name="count", output="3", tool_call_id="c1")
            ),
        ],
    )
    kwargs = model._build_kwargs(chain.prompt, chain.conversation)
    assert kwargs["instructions"] == "Use tools."
    assert kwargs["input"] == [
        {"role": "user", "content": "Count books."},
        {"role": "assistant", "content": "Checking."},
        {
            "type": "function_call",
            "name": "count",
            "arguments": json.dumps({"table": "books"}),
            "call_id": "c1",
        },
        {"type": "function_call_output", "call_id": "c1", "output": "3"},
    ]


def test_history_with_image_and_new_prompt():
    model = CodexResponsesModel("gpt-5.4")
    image = llm.Attachment(url="https://example.org/cat.jpg", type="image/jpeg")
    chain = model.chain(
        "What color?",
        messages=[llm.user("Identify", image), llm.assistant("A cat.")],
    )
    assert model._build_kwargs(chain.prompt, chain.conversation)["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Identify"},
                {"type": "input_image", "image_url": image.url, "detail": "low"},
            ],
        },
        {"role": "assistant", "content": "A cat."},
        {"role": "user", "content": "What color?"},
    ]


@pytest.mark.parametrize("multi", [False, True], ids=["schema", "schema-multi"])
def test_build_kwargs_with_schema(multi):
    model = CodexResponsesModel("gpt-5.4")
    schema = llm.schema_dsl("name, count int", multi=multi)
    prompt = llm.Prompt(model=model, prompt="Count the animals", schema=schema)
    kwargs = model._build_kwargs(prompt, None)
    assert kwargs["text"]["format"] == {
        "type": "json_schema",
        "name": "output",
        "schema": schema,
        "strict": False,
    }


def test_build_kwargs_with_options():
    model = CodexResponsesModel("gpt-5.4")
    prompt = llm.Prompt(model=model, prompt="Hello")
    prompt.options = model.Options(temperature=0.5, max_output_tokens=100, top_p=0.9)
    kwargs = model._build_kwargs(prompt, None)
    assert kwargs["temperature"] == 0.5
    assert kwargs["max_output_tokens"] == 100
    assert kwargs["top_p"] == 0.9


@pytest.mark.parametrize("effort", ["none", "low", "medium", "high", "xhigh", "max"])
def test_build_kwargs_reasoning_effort(effort):
    model = CodexResponsesModel("gpt-5.4")
    prompt = llm.Prompt(model=model, prompt="Hello")
    prompt.options = model.Options(reasoning_effort=effort)
    kwargs = model._build_kwargs(prompt, None)
    assert kwargs["reasoning"] == {"effort": effort}


def test_fetch_codex_models_fallback():
    with patch(
        "llm_openai_via_codex.borrow_codex_key",
        side_effect=BorrowKeyError("no auth"),
    ):
        models = _fetch_codex_models()
    assert models == DEFAULT_MODELS
