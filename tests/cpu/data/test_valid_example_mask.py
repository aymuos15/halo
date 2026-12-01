#!/usr/bin/env python
"""``valid_example_mask`` agrees with ``is_valid_example`` row for row on integer-list columns, and declines (None)
every dataset it cannot read off Arrow, so the row filter keeps deciding those."""

import pyarrow as pa
import pytest
from datasets import Dataset, concatenate_datasets

from halo.data.pipeline.rejected_rows import is_valid_example, valid_example_mask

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
