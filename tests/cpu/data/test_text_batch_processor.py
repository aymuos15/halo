#!/usr/bin/env python
"""``build_text_batch_processor`` writes, row for row and column type for column type, what a row-at-a-time map of
``tokenizer(text, add_special_tokens=False)`` plus EOS writes, through the Rust batch encoder or, for a tokenizer it
cannot vouch for, row by row; ``find_batch_encoder`` vouches only for a stock fast tokenizer and says why not."""

import logging

import pytest
from datasets import Dataset
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.pipeline.text_rows import build_text_batch_processor, find_batch_encoder
from tests.common.tiny_models import word_level_tokenizer

_WORDS = ("the", "cat", "sat", "on", "mat", "a", "dog")
_TEXTS = ["the cat sat", "", None, "a dog on the mat the cat", "   ", "zebra cat", "the"] * 3


class _OverridingTokenizer(PreTrainedTokenizerFast):
    """A fast tokenizer whose own encode path the Rust encoder would skip."""

    def _encode_plus(self, *args, **kwargs):
        return super()._encode_plus(*args, **kwargs)


def _row_by_row(texts, tokenizer, max_length, append_eos, truncate) -> Dataset:
    """The reference: one tokenizer call per row through ``Dataset.map``, the rows' Python lists typed by datasets."""
    eos_id = tokenizer.eos_token_id if append_eos else None

    def row(example):
        text = example["text"]
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        cap = max_length - (eos_id is not None)
        ids = (ids[:cap] if truncate else ids) + ([eos_id] if eos_id is not None else [])
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return Dataset.from_dict({"text": texts}).map(row, remove_columns=["text"])


def _batched(texts, tokenizer, max_length, append_eos, truncate) -> Dataset:
    process = build_text_batch_processor(tokenizer, max_length, append_eos=append_eos, truncate=truncate)
    return Dataset.from_dict({"text": texts}).map(process, batched=True, batch_size=4, remove_columns=["text"])


@pytest.mark.parametrize("tokenizer_cls", [PreTrainedTokenizerFast, _OverridingTokenizer], ids=["batch", "row"])
@pytest.mark.parametrize(("max_length", "truncate"), [(64, True), (3, True), (1, True), (3, False)])
@pytest.mark.parametrize("append_eos", [True, False])
def test_batch_processor_writes_the_row_by_row_rows_and_types(tokenizer_cls, max_length, truncate, append_eos):
    tokenizer = tokenizer_cls(tokenizer_object=word_level_tokenizer(_WORDS).backend_tokenizer, eos_token="<eos>")
    expected = _row_by_row(_TEXTS, tokenizer, max_length, append_eos, truncate)
    got = _batched(_TEXTS, tokenizer, max_length, append_eos, truncate)
    assert got.features == expected.features
    assert got.to_dict() == expected.to_dict()


def test_a_batch_with_no_text_column_is_all_rejection_rows():
    process = build_text_batch_processor(word_level_tokenizer(_WORDS), max_length=8, text_field="body")
    table = process({"text": ["the cat", "a dog"]})
    assert table.column("input_ids").to_pylist() == [build_rejection_row()["input_ids"]] * 2
    assert table.column("attention_mask").to_pylist() == [build_rejection_row()["attention_mask"]] * 2


def test_the_tokenizer_keys_the_map_cache():
    """Two tokenizers that write different ids for the same text must not share a cache file."""
    dataset = Dataset.from_dict({"text": ["the cat sat"]})
    names = {
        map_cache_file_name("map", build_text_batch_processor(word_level_tokenizer(words), 16), dataset, "tok", {})
        for words in (_WORDS, tuple(reversed(_WORDS)))
    }
    assert len(names) == 2


def test_find_batch_encoder_vouches_for_a_stock_fast_tokenizer():
    tokenizer = word_level_tokenizer(_WORDS)
    assert find_batch_encoder(tokenizer) is tokenizer.backend_tokenizer


@pytest.mark.parametrize(
    ("build", "reason"),
    [
        (lambda: _OverridingTokenizer(tokenizer_object=word_level_tokenizer(_WORDS).backend_tokenizer), "overrides"),
        (lambda: _with_backend_truncation(word_level_tokenizer(_WORDS)), "truncation or padding"),
    ],
    ids=["overridden-encode", "backend-truncation"],
)
def test_find_batch_encoder_declines_and_says_why(build, reason, caplog):
    with caplog.at_level(logging.WARNING, logger="halo.data.pipeline.text_rows"):
        assert find_batch_encoder(build()) is None
    assert reason in caplog.text


def _with_backend_truncation(tokenizer):
    tokenizer.backend_tokenizer.enable_truncation(max_length=2)
    return tokenizer


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
