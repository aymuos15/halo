"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from datasets.arrow_writer import OptimizedTypedSequence
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, TokenizersBackend

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The methods through which a subclass could change what ``tokenizer(text)`` encodes, and the class that defines each.
_ENCODE_PATH = {
    "__call__": PreTrainedTokenizerBase,
    "_encode_plus": TokenizersBackend,
    "_switch_to_input_mode": TokenizersBackend,
}

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def find_batch_encoder(tokenizer: PreTrainedTokenizer):
    """The Rust tokenizer whose ``encode_batch_fast`` gives the ids ``tokenizer(text, add_special_tokens=False,
    truncation=False)`` gives, or None, with the reason logged: a stock fast tokenizer's call only wraps the text in a
    batch of one for the same encoder. ``type()`` reads past a proxy that reports a wrapped tokenizer's class."""
    kind = type(tokenizer)
    if not issubclass(kind, TokenizersBackend):
        reason = "it is not a TokenizersBackend (a slow tokenizer, or a proxy such as the gigatoken backend)"
    elif overridden := [
        name for name, owner in _ENCODE_PATH.items() if getattr(kind, name, None) is not getattr(owner, name, None)
    ]:
        reason = f"it overrides {overridden}"
    elif tokenizer.backend_tokenizer.truncation is not None or tokenizer.backend_tokenizer.padding is not None:
        reason = "its backend has truncation or padding set"
    else:
        return tokenizer.backend_tokenizer
    if is_global_main_process():
        logger.warning(f"Tokenizing text one row at a time through {kind.__name__}: {reason}.")
    return None


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, list]], pa.Table]:
    """Batched map for raw-text (pretraining) documents, returning Arrow: a trailing EOS per document so packing keeps
    boundaries, the typed rejection row for empty or non-string text, columns at the widths ``datasets`` infers.
    ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split`` keeps it, ``bfd`` drops it).
    Raises if the tokenizer's backend gains truncation or padding after the processor is built."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    rejection = build_rejection_row()
    rejected_ids, rejected_mask = rejection["input_ids"], rejection["attention_mask"][0]
    # The map's cache key reads this function's captured values, so the tokenizer stays a direct capture.
    batch_encode = find_batch_encoder(tokenizer) is not None

    def process_batch(batch: dict[str, list]) -> pa.Table:
        texts = batch.get(text_field) or [None] * len(next(iter(batch.values())))
        valid = [i for i, text in enumerate(texts) if isinstance(text, str) and text]
        if batch_encode:
            encoder = tokenizer.backend_tokenizer
            if encoder.truncation is not None or encoder.padding is not None:
                raise ValueError(
                    f"{type(tokenizer).__name__}'s backend gained truncation or padding after the text processor was "
                    "built, which tokenizer(text) would clear: build the processor again from the tokenizer as is."
                )
            # The flag the tokenizer's own call sets on its encoder before every encode.
            encoder.encode_special_tokens = tokenizer.split_special_tokens
            encoded = [e.ids for e in encoder.encode_batch_fast([texts[i] for i in valid], add_special_tokens=False)]
        else:
            encoded = [tokenizer(texts[i], add_special_tokens=False, truncation=False)["input_ids"] for i in valid]
        rows = [rejected_ids] * len(texts)
        for i, ids in zip(valid, encoded, strict=True):
            if cap is not None:
                del ids[cap:]
            if add_eos:
                ids.append(eos_id)
            rows[i] = ids
        input_ids = pa.array(OptimizedTypedSequence(rows, col="input_ids"))
        mask_type = pa.array(OptimizedTypedSequence([[rejected_mask]], col="attention_mask")).type
        mask = np.ones(len(input_ids.values), dtype=mask_type.value_type.to_pandas_dtype())
        rejected = np.setdiff1d(np.arange(len(texts)), valid)
        mask[input_ids.offsets.to_numpy()[rejected]] = rejected_mask
        return pa.table(
            {"input_ids": input_ids, "attention_mask": pa.ListArray.from_arrays(input_ids.offsets, pa.array(mask))}
        )

    return process_batch
