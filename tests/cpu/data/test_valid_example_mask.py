#!/usr/bin/env python
"""``valid_example_mask`` agrees with ``is_valid_example`` row for row on integer-list columns, and declines (None)
every dataset it cannot read off Arrow, so the row filter keeps deciding those."""

import pyarrow as pa
import pytest
from datasets import Dataset, concatenate_datasets

from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from halo.data.pipeline.rejected_rows import is_valid_example, valid_example_mask
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.tiny_models import word_level_tokenizer

_ROWS = {
    "input_ids": [[5, 6], [0], [], None, [9], [3, 4, 5], [1]],
    "attention_mask": [[1, 1], [0], [], [1], None, [0, 0, 1], [None]],
}


def _expected(dataset: Dataset) -> list[bool]:
    return [is_valid_example(row) for row in dataset]


def test_mask_matches_row_filter_with_attention_mask():
    dataset = Dataset.from_dict(_ROWS)
    assert valid_example_mask(dataset).tolist() == _expected(dataset)


def test_mask_matches_row_filter_without_attention_mask():
    dataset = Dataset.from_dict({"input_ids": _ROWS["input_ids"]})
    assert valid_example_mask(dataset).tolist() == _expected(dataset)


def test_mask_matches_row_filter_across_arrow_chunks():
    parts = [Dataset.from_dict({key: values[i : i + 3] for key, values in _ROWS.items()}) for i in range(0, 7, 3)]
    dataset = concatenate_datasets(parts)
    assert dataset.data.column("input_ids").num_chunks > 1
    assert valid_example_mask(dataset).tolist() == _expected(dataset)


def test_mask_matches_row_filter_on_a_sliced_table():
    table = pa.table(_ROWS).slice(2, 4)
    dataset = Dataset(table)
    assert valid_example_mask(dataset).tolist() == _expected(dataset)


@pytest.mark.parametrize("mask_type", [pa.int8(), pa.uint8(), pa.int64()])
def test_mask_matches_row_filter_for_signed_unsigned_and_zero_runs(mask_type):
    masks = [[0, 0, 0, 1], [0, 0], [], [2, 0], [0, 0, 0], [0], [None, None, 3]]
    if not pa.types.is_unsigned_integer(mask_type):
        masks += [[0, -1], [-1]]
    ids = [[7] * max(len(mask), 1) for mask in masks]
    dataset = Dataset(pa.table({"input_ids": ids, "attention_mask": pa.array(masks, pa.list_(mask_type))}))
    assert valid_example_mask(dataset).tolist() == _expected(dataset)


def test_mask_matches_row_filter_with_trailing_empty_rows_empty_chunks_and_wide_values():
    chunks = [
        {"input_ids": [[1], [2]], "attention_mask": [[0, 2**62], []]},
        {"input_ids": [[], [3]], "attention_mask": [[], []]},
        {"input_ids": [[4], [5], [6]], "attention_mask": [[-(2**63)], [0, 0], []]},
    ]
    dataset = concatenate_datasets([Dataset(pa.table(c)) for c in chunks])
    assert dataset.data.column("attention_mask").num_chunks == 3
    assert valid_example_mask(dataset).tolist() == _expected(dataset)


@pytest.mark.parametrize(
    "dataset",
    [
        Dataset.from_dict({"input_ids": ["text", ""]}),
        Dataset.from_dict({"input_ids": [[1], [2]], "attention_mask": [["a"], ["b"]]}),
        Dataset.from_dict({"text": ["a"]}),
        Dataset.from_dict(_ROWS).select([3, 0, 1]),
    ],
    ids=["string-ids", "string-mask", "no-filter-field", "indices-mapping"],
)
def test_mask_declines_what_it_cannot_read_off_arrow(dataset):
    assert valid_example_mask(dataset) is None


@pytest.fixture
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


@pytest.mark.usefixtures("_isolated_datasets_cache")
def test_dropped_rows_leave_a_flat_dataset_keyed_apart_from_its_source():
    """Readers of ``.data`` see only kept rows, as after the row filter, and the stamp names the drop."""
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    dataset = Dataset.from_dict({"text": ["the cat", "", "a dog", None]})

    tokenized = tokenize_dataset(dataset, word_level_tokenizer(("the", "cat", "a", "dog")), config)

    assert len(tokenized) == 2
    assert tokenized._indices is None
    assert tokenized.data.num_rows == 2
    assert getattr(tokenized, CACHE_KEY_ATTR).endswith("|drop_rejected")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
