"""An in-process stand-in for the OpenAI-compatible chat endpoint the eval runner drives: a transformers model renders
each request with its chat template and tools, generates the live episodes' turns in batches, and answers in the
chat-completions shape vLLM's ``qwen3`` reasoning parser and ``hermes`` tool-call parser produce, so an environment
eval runs on a host with no inference server."""

import asyncio
import functools
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from openai import NotGiven
from openai.types.chat import ChatCompletion
from peft import PeftConfig
from transformers import (
    GenerationConfig,
    LogitsProcessor,
    LogitsProcessorList,
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from halo.checkpoint.tools.bf16_conversion import load_model
from halo.inference.response import FINISH_REASON_LENGTH
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer

logger = logging.getLogger(__name__)

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TOOL_CALL_OPEN = "<tool_call>"
# vLLM's hermes parser: a closed call, or one the turn's end cut open.
_TOOL_CALL_PATTERN = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL)
# Seconds the batcher keeps waiting for more episodes' turns while new ones still arrive.
GATHER_SECONDS = 0.05
_SEED_MASK = (1 << 63) - 1
# Request fields with no effect on a local generation: the endpoint's model name and its HTTP timeout.
_INERT_FIELDS = frozenset({"model", "timeout"})
_REQUEST_FIELDS = frozenset({"messages", "tools", "max_tokens", "temperature", "top_p", "extra_body"})
_EXTRA_BODY_FIELDS = frozenset(
    {"top_k", "min_p", "repetition_penalty", "stop_token_ids", "seed", "chat_template_kwargs", "reasoning_effort"}
)


def split_reasoning(text: str) -> tuple[str, str]:
    """``(reasoning, content)`` as vLLM's ``qwen3`` reasoning parser splits a turn: everything before ``</think>`` (an
    opening ``<think>`` dropped) is reasoning, and a turn that never closes its reasoning is all content."""
    _, opened, rest = text.partition(THINK_OPEN)
    text = rest if opened else text
    reasoning, closed, content = text.partition(THINK_CLOSE)
    return (reasoning, content) if closed else ("", text)


def parse_hermes_tool_calls(content: str, call_id_prefix: str) -> tuple[str | None, list[dict[str, Any]]]:
    """``(content, tool_calls)`` as vLLM's ``hermes`` parser reads a turn's content: the text before the first
    ``<tool_call>`` and each call's JSON in the OpenAI shape. A block that is not JSON leaves the whole turn as content
    with no call, as the parser does."""
    if TOOL_CALL_OPEN not in content:
        return content, []
    try:
        parsed = [json.loads(closed or cut.strip()) for closed, cut in _TOOL_CALL_PATTERN.findall(content)]
        calls = [
            {
                "id": f"{call_id_prefix}-{index}",
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)},
            }
            for index, call in enumerate(parsed)
        ]
    except (json.JSONDecodeError, KeyError, TypeError):
        return content, []
    return content[: content.find(TOOL_CALL_OPEN)] or None, calls


def _template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each call's JSON arguments parsed back to an object, as vLLM hands them to the chat template."""
    rendered = []
    for message in messages:
        calls = message.get("tool_calls")
        if calls:
            message = {**message, "tool_calls": [_parsed_arguments(call) for call in calls]}
        rendered.append(message)
    return rendered


def _parsed_arguments(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function") or {}
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return call
    return {**call, "function": {**function, "arguments": arguments}}


@dataclass(frozen=True)
class _Request:
    prompt_ids: list[int]
    max_tokens: int
    sampler: tuple[float, float, int, float, float]
    """``(temperature, top_p, top_k, min_p, repetition_penalty)``; requests batch together only under one sampler."""
    stop_token_ids: tuple[int, ...]
    row_seed: int
    digest: str
    keeps_special_tokens: bool
    """A request with tools decodes its special tokens, as vLLM's ``hermes`` parser has it decode them."""


class _SeededSampler(LogitsProcessor):
    """Draws each row's token from its own generator after the sampler's warpers and masks every other token, so a
    greedy ``generate`` emits the draw: a row's tokens follow from its seed and prompt, not from the batch it rides in."""

    def __init__(self, warpers: LogitsProcessorList, generators: list[torch.Generator]):
        self.warpers = warpers
        self.generators = generators

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        probs = self.warpers(input_ids, scores).softmax(dim=-1)
        picks = torch.stack(
            [torch.multinomial(row, 1, generator=gen) for row, gen in zip(probs, self.generators, strict=True)]
        )
        return torch.full_like(scores, float("-inf")).scatter_(1, picks, 0.0)


class _UnpaddedRepetitionPenalty(LogitsProcessor):
    """The repetition penalty over each row's own tokens: a row's left padding is no token it saw."""

    def __init__(self, penalty: float, pad_widths: list[int]):
        self.penalty = RepetitionPenaltyLogitsProcessor(penalty)
        self.pad_widths = pad_widths

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        rows = zip(input_ids, scores, self.pad_widths, strict=True)
        return torch.cat([self.penalty(ids[None, width:], row[None]) for ids, row, width in rows])


def _processors(sampler: tuple[float, float, int, float, float], pad_widths: list[int]) -> LogitsProcessorList:
    """In vLLM's order: the penalty, then for a sampled turn temperature and the top-k, top-p and min-p filters, each
    left out when off; a greedy turn takes the penalty alone."""
    temperature, top_p, top_k, min_p, repetition_penalty = sampler
    warpers = LogitsProcessorList()
    if repetition_penalty != 1.0:
        warpers.append(_UnpaddedRepetitionPenalty(repetition_penalty, pad_widths))
    if temperature == 0.0:
        return warpers
    warpers.append(TemperatureLogitsWarper(temperature))
    if top_k > 0:
        warpers.append(TopKLogitsWarper(top_k))
    if top_p < 1.0:
        warpers.append(TopPLogitsWarper(top_p))
    if min_p > 0.0:
        warpers.append(MinPLogitsWarper(min_p))
    return warpers


class InProcessChatClient:
    """Exposes the one call the eval runner makes, ``chat.completions.create``. Turns arriving together, one per live
    episode, generate as one left-padded batch of at most ``max_batch_size`` rows. With a ``seed`` in the request body
    each row samples from a generator seeded by the seed and the rendered prompt, as vLLM's per-request seed does; a
    padded batch can still move a logit in its last bits, so only ``max_batch_size=1`` is bit-reproducible."""

    def __init__(self, model, tokenizer, *, model_name: str, max_batch_size: int):
        if not tokenizer.chat_template or TOOL_CALL_OPEN not in tokenizer.chat_template:
            raise ValueError(
                f"The chat template of {model_name} renders no {TOOL_CALL_OPEN} block, the hermes tool-call format "
                "this backend parses. Evaluate the model through an endpoint served with its own tool-call parser."
            )
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.max_batch_size = max_batch_size
        generation_eos = model.generation_config.eos_token_id
        eos = generation_eos if isinstance(generation_eos, list) else [generation_eos]
        self._eos_ids = tuple(i for i in (*eos, tokenizer.eos_token_id) if i is not None)
        self._pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self._eos_ids[0]
        # generate() fills every field a request leaves unset from the model's own generation config (its repetition
        # penalty, suppressed tokens, ...), which a served request never applies; the request sets them all here.
        model.generation_config = GenerationConfig(eos_token_id=list(self._eos_ids), pad_token_id=self._pad_id)
        self._pending: list[tuple[_Request, asyncio.Future]] = []
        self._flusher: asyncio.Task | None = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **request: Any) -> ChatCompletion:
        """Raises on a request field this backend cannot honour (token capture, an engine reasoning cap)."""
        prepared = self._prepare(request)
        future = asyncio.get_running_loop().create_future()
        self._pending.append((prepared, future))
        if self._flusher is None or self._flusher.done():
            self._flusher = asyncio.create_task(self._flush())
        return await future

    def _prepare(self, request: dict[str, Any]) -> _Request:
        given = {k: v for k, v in request.items() if not isinstance(v, NotGiven) and k not in _INERT_FIELDS}
        body = given.pop("extra_body", None) or {}
        unsupported = sorted((given.keys() - _REQUEST_FIELDS) | (body.keys() - _EXTRA_BODY_FIELDS))
        if unsupported:
            raise ValueError(
                f"The transformers backend cannot honour the request field(s) {unsupported}. Drop the setting that "
                "sends them (token capture, a reasoning cap, HALO_EVAL_EXTRA_BODY), or evaluate through an endpoint."
            )
        template_kwargs = dict(body.get("chat_template_kwargs") or {})
        if body.get("reasoning_effort") is not None:
            template_kwargs["reasoning_effort"] = body["reasoning_effort"]
        prompt = self.tokenizer.apply_chat_template(
            _template_messages(given["messages"]),
            tools=given.get("tools"),
            add_generation_prompt=True,
            tokenize=False,
            **template_kwargs,
        )
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        seed = body.get("seed")
        row_seed = (
            int.from_bytes(hashlib.sha256(f"{seed}\0{digest}".encode()).digest()[:8]) & _SEED_MASK
            if seed is not None
            else int.from_bytes(os.urandom(8)) & _SEED_MASK
        )
        sampler = (
            float(given.get("temperature", 1.0)),
            float(given.get("top_p", 1.0)),
            int(body.get("top_k", -1)),
            float(body.get("min_p", 0.0)),
            float(body.get("repetition_penalty", 1.0)),
        )
        return _Request(
            prompt_ids=self.tokenizer(prompt, add_special_tokens=False)["input_ids"],
            max_tokens=int(given["max_tokens"]),
            sampler=sampler,
            stop_token_ids=tuple(sorted({*self._eos_ids, *(body.get("stop_token_ids") or ())})),
            row_seed=row_seed,
            digest=digest,
            keeps_special_tokens=bool(given.get("tools")),
        )

    async def _flush(self) -> None:
        while self._pending:
            seen = 0
            while seen != len(self._pending) and len(self._pending) < self.max_batch_size:
                seen = len(self._pending)
                await asyncio.sleep(GATHER_SECONDS)
            batch, self._pending = self._pending[: self.max_batch_size], self._pending[self.max_batch_size :]
            try:
                replies = await asyncio.to_thread(self._generate, [request for request, _ in batch])
            except Exception as exc:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(exc)
                continue
            for (_, future), reply in zip(batch, replies, strict=True):
                if not future.done():
                    future.set_result(reply)

    def _generate(self, requests: list[_Request]) -> list[ChatCompletion]:
        replies: dict[int, ChatCompletion] = {}
        groups: dict[tuple, list[int]] = {}
        for index, request in enumerate(requests):
            groups.setdefault((request.sampler, request.stop_token_ids), []).append(index)
        for (sampler, stop_ids), indices in groups.items():
            group = [requests[i] for i in indices]
            for i, reply in zip(indices, self._generate_group(group, sampler, stop_ids), strict=True):
                replies[i] = reply
        return [replies[i] for i in range(len(requests))]

    @torch.inference_mode()
    def _generate_group(
        self, group: list[_Request], sampler: tuple[float, float, int, float, float], stop_ids: tuple[int, ...]
    ) -> list[ChatCompletion]:
        device = self.model.device
        width = max(len(r.prompt_ids) for r in group)
        input_ids = torch.tensor(
            [[self._pad_id] * (width - len(r.prompt_ids)) + r.prompt_ids for r in group], device=device
        )
        attention_mask = torch.tensor(
            [[0] * (width - len(r.prompt_ids)) + [1] * len(r.prompt_ids) for r in group], device=device
        )
        processors = _processors(sampler, [width - len(r.prompt_ids) for r in group])
        if sampler[0] > 0.0:
            generators = [torch.Generator(device=device).manual_seed(r.row_seed) for r in group]
            processors = LogitsProcessorList([_SeededSampler(processors, generators)])
        config = GenerationConfig(
            do_sample=False,
            max_new_tokens=max(r.max_tokens for r in group),
            eos_token_id=list(stop_ids),
            pad_token_id=self._pad_id,
        )
        output = self.model.generate(
            input_ids=input_ids, attention_mask=attention_mask, generation_config=config, logits_processor=processors
        )
        return [self._reply(r, output[row, width:].tolist(), stop_ids) for row, r in enumerate(group)]

    def _reply(self, request: _Request, ids: list[int], stop_ids: tuple[int, ...]) -> ChatCompletion:
        """The row's ids up to its first stop id (which counts as generated, as vLLM counts it) or its own cap; the stop
        id is left out of the text."""
        end = next((i for i, token in enumerate(ids) if token in stop_ids), None)
        if end is not None and end < request.max_tokens:
            ids, text_ids, finish_reason = ids[: end + 1], ids[:end], "stop"
        else:
            ids = text_ids = ids[: request.max_tokens]
            finish_reason = FINISH_REASON_LENGTH
        reasoning, content = split_reasoning(
            self.tokenizer.decode(text_ids, skip_special_tokens=not request.keeps_special_tokens)
        )
        content, tool_calls = parse_hermes_tool_calls(content, f"call-{request.digest[:12]}")
        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"
        message = {"role": "assistant", "content": content, "reasoning": reasoning or None, "tool_calls": tool_calls}
        return ChatCompletion.model_validate(
            {
                "id": f"chatcmpl-{request.digest[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.model_name,
                "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": len(request.prompt_ids),
                    "completion_tokens": len(ids),
                    "total_tokens": len(request.prompt_ids) + len(ids),
                },
            }
        )


@functools.cache
def load_inprocess_chat_client(model_path: str, adapter: str | None, max_batch_size: int) -> InProcessChatClient:
    """``model_path`` (a Hub id or a directory), with the PEFT ``adapter`` trained on it applied, on the GPU in bf16
    where one is present, else on the CPU in fp32. Cached, so a multi-seed eval loads it once. Raises for an adapter
    whose recorded base is another model."""
    if adapter is not None:
        base = PeftConfig.from_pretrained(adapter).base_model_name_or_path
        if base != model_path:
            raise ValueError(
                f"The adapter at {adapter} records {base!r} as its base, not {model_path!r}: pass --model {base}, "
                "the checkpoint it was trained on."
            )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    source = adapter or model_path
    model = load_model(source, "causal_lm", is_peft=adapter is not None, dtype=dtype, device_map=device).eval()
    tokenizer = resolve_tokenizer(load_processing_class(source))
    logger.info("Loaded %s%s on %s for in-process generation", model_path, f" + {adapter}" if adapter else "", device)
    return InProcessChatClient(model, tokenizer, model_name=model_path, max_batch_size=max_batch_size)
