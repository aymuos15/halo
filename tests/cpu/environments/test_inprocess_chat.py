"""The in-process chat backend: its reasoning and tool-call parsing against vLLM's ``qwen3`` and ``hermes`` parsers,
and, on a tiny random-init Qwen3 built from a config, greedy parity with ``generate``, the repetition penalty greedy and
beside padding, a model generation config that leaves the request alone, seeded sampling that holds alone and in a
batch, the token cap, special-token tool calls, the refused request fields and a PEFT adapter's load."""

import asyncio
import json

import pytest
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from halo.environments.rollouts.inprocess_chat import (
    InProcessChatClient,
    load_inprocess_chat_client,
    parse_hermes_tool_calls,
    split_reasoning,
)
from tests.common.tiny_tool_chat import (
    build_scripted_tool_chat,
    build_tiny_lora_adapter,
    build_tiny_tool_chat_checkpoint,
)

TOOLS = [{"type": "function", "function": {"name": "sh", "parameters": {"type": "object", "properties": {}}}}]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return build_tiny_tool_chat_checkpoint(tmp_path_factory.mktemp("tiny-chat"))


@pytest.fixture(scope="module")
def client(checkpoint):
    return load_inprocess_chat_client(str(checkpoint), None, 4)


def _ask(client, *requests: dict) -> list:
    """Every request issued together, so they share the batcher's rounds."""

    async def run():
        return await asyncio.gather(*[client.chat.completions.create(**request) for request in requests])

    return asyncio.run(run())


def _request(text: str, *, temperature: float = 1.0, seed: int | None = 0, max_tokens: int = 12, **extra) -> dict:
    body = {"seed": seed, **extra} if seed is not None else extra
    return {
        "model": "tiny",
        "messages": [{"role": "user", "content": text}],
        "tools": TOOLS,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "extra_body": body,
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>plan</think>answer", ("plan", "answer")),
        ("plan</think>answer", ("plan", "answer")),  # the template opened the reasoning
        ("<think>cut mid-thought", ("", "cut mid-thought")),
        ("plain answer", ("", "plain answer")),
    ],
)
def test_reasoning_splits_as_the_qwen3_parser_does(text, expected):
    assert split_reasoning(text) == expected


def test_hermes_calls_are_read_closed_or_cut_and_a_bad_block_keeps_the_turn_as_text():
    two = 'Look first.\n<tool_call>\n{"name": "sh", "arguments": {"command": "ls"}}\n</tool_call>\n<tool_call>{"name": "sql", "arguments": {"query": "SELECT 1"'
    content, calls = parse_hermes_tool_calls(two + "}}", "call-x")
    assert content == "Look first.\n"
    assert [c["function"]["name"] for c in calls] == ["sh", "sql"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "ls"}
    assert [c["id"] for c in calls] == ["call-x-0", "call-x-1"]

    assert parse_hermes_tool_calls(two, "call-x") == (two, [])  # the cut call is not JSON
    assert parse_hermes_tool_calls('<tool_call>{"name": "sh", "arguments": {}}</tool_call>', "c")[0] is None
    assert parse_hermes_tool_calls("no call here", "c") == ("no call here", [])


def test_greedy_reply_is_the_models_own_greedy_continuation(client):
    (reply,) = _ask(client, _request("ls the work folder", temperature=0.0))
    prompt = client.tokenizer.apply_chat_template(
        [{"role": "user", "content": "ls the work folder"}], tools=TOOLS, add_generation_prompt=True, tokenize=False
    )
    ids = torch.tensor([client.tokenizer(prompt, add_special_tokens=False)["input_ids"]])
    reference = client.model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=12, eos_token_id=1
    )[0, ids.shape[1] :]
    choice = reply.choices[0]
    assert choice.message.content  # every id of the tiny vocabulary decodes to a word
    assert reply.usage.completion_tokens == len(reference)
    text_ids = reference[:-1] if reference[-1] == client.tokenizer.eos_token_id else reference
    assert choice.message.content == client.tokenizer.decode(text_ids, skip_special_tokens=False)
    assert reply.usage.prompt_tokens == ids.shape[1]


def _greedy_ids(model, tokenizer, text: str, max_new_tokens: int, **generation) -> list[int]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tools=TOOLS, add_generation_prompt=True, tokenize=False
    )
    ids = torch.tensor([tokenizer(prompt, add_special_tokens=False)["input_ids"]])
    out = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, **generation,
    )  # fmt: skip
    return out[0, ids.shape[1] :].tolist()


def test_a_greedy_turn_takes_the_repetition_penalty(client):
    """vLLM penalizes before it takes the argmax, so ``--temperature 0`` honours the penalty as sampling does."""
    text = "ls the work folder"
    (penalized,) = _ask(client, _request(text, temperature=0.0, max_tokens=24, repetition_penalty=3.0))
    reference = _greedy_ids(client.model, client.tokenizer, text, 24, repetition_penalty=3.0)
    assert reference != _greedy_ids(client.model, client.tokenizer, text, 24)  # the penalty bites here
    assert penalized.usage.completion_tokens == len(reference)
    eos = client.tokenizer.eos_token_id
    assert penalized.choices[0].message.content == client.tokenizer.decode([t for t in reference if t != eos])


def test_a_penalized_row_ignores_the_padding_its_batch_adds():
    """Left padding (EOS here) is no token the row saw: boosting it as seen would end the padded row's turn at once,
    so a row's turn would depend on its batch."""
    model, tokenizer = build_scripted_tool_chat(["ls rm cp"])
    scripted = InProcessChatClient(model, tokenizer, model_name="scripted", max_batch_size=2)
    short = _request("ls", temperature=0.01, max_tokens=8, repetition_penalty=0.4)
    long = {**short, "messages": [{"role": "user", "content": "cp a long list of files to the backup folder now"}]}
    (alone,) = _ask(scripted, short)
    batched = _ask(scripted, long, short)[1]
    assert alone.choices[0].message.content == "ls rm cp"
    assert batched.choices[0].message.content == alone.choices[0].message.content


def test_the_models_generation_config_does_not_reach_a_turn(checkpoint, client):
    """A request sets its own sampling; a release's suppressed tokens or penalty are not the server's."""
    (plain,) = _ask(client, _request("ls the work folder", temperature=0.0))
    model = Qwen3ForCausalLM.from_pretrained(checkpoint).eval()
    first = client.tokenizer(plain.choices[0].message.content.split()[0], add_special_tokens=False)["input_ids"]
    model.generation_config.suppress_tokens = first
    model.generation_config.repetition_penalty = 5.0
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    configured = InProcessChatClient(model, tokenizer, model_name="tiny", max_batch_size=1)
    (reply,) = _ask(configured, _request("ls the work folder", temperature=0.0))
    assert reply.choices[0].message.content == plain.choices[0].message.content


def test_a_tool_call_written_in_special_tokens_is_read():
    """``<tool_call>`` is a special token in some templates; dropping special tokens would leave the call as text."""
    call = '<tool_call>{"name": "sh", "arguments": {"command": "ls"}}</tool_call>'
    model, tokenizer = build_scripted_tool_chat([call])
    scripted = InProcessChatClient(model, tokenizer, model_name="scripted", max_batch_size=1)
    (reply,) = _ask(scripted, _request("list it", temperature=0.0))
    message = reply.choices[0].message
    assert reply.choices[0].finish_reason == "tool_calls" and message.content is None
    assert [(c.function.name, json.loads(c.function.arguments)) for c in message.tool_calls] == [
        ("sh", {"command": "ls"})
    ]
    assert reply.usage.completion_tokens == 4  # the three pieces and the EOS


def test_seeded_sampling_repeats_alone_and_in_a_batch_and_moves_with_the_seed(client):
    alone = _ask(client, _request("rm the cache", seed=3))[0].choices[0].message.content
    again = _ask(client, _request("rm the cache", seed=3))[0].choices[0].message.content
    batched = _ask(
        client, _request("cp a long list of files to the backup folder now", seed=3), _request("rm the cache", seed=3)
    )
    other_seed = _ask(client, _request("rm the cache", seed=4))[0].choices[0].message.content
    assert alone and alone == again == batched[1].choices[0].message.content
    assert other_seed != alone


def test_a_turn_at_its_cap_reports_length(client):
    (reply,) = _ask(client, _request("mkdir it", temperature=0.0, max_tokens=3))
    assert reply.usage.completion_tokens == 3
    assert reply.choices[0].finish_reason == "length"


@pytest.mark.parametrize("field", [{"logprobs": True}, {"thinking_token_budget": 64}, {"provider": {"order": ["x"]}}])
def test_a_field_the_backend_cannot_honour_is_refused(client, field):
    with pytest.raises(ValueError, match="cannot honour"):
        _ask(client, _request("ls", **field))


def test_a_template_without_hermes_calls_is_refused(client):
    tokenizer = type(client.tokenizer).from_pretrained(client.tokenizer.name_or_path)
    tokenizer.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    with pytest.raises(ValueError, match="tool_call"):
        InProcessChatClient(client.model, tokenizer, model_name="tiny", max_batch_size=1)


def test_an_adapter_loads_over_its_base_and_changes_the_reply(checkpoint, client, tmp_path):
    adapter = build_tiny_lora_adapter(checkpoint, tmp_path / "adapter")
    tuned = load_inprocess_chat_client(str(checkpoint), str(adapter), 4)
    request = _request("ls the work folder", temperature=0.0)
    assert _ask(tuned, request)[0].choices[0].message.content != _ask(client, request)[0].choices[0].message.content
    with pytest.raises(ValueError, match="records"):
        load_inprocess_chat_client(str(tmp_path / "elsewhere"), str(adapter), 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
