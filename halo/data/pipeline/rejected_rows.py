"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape; a non-text part stays content-bearing, so is refused."""
    if not isinstance(content, list):
        return ""
    if any(part.get("type") != "text" for part in content):
        raise ValueError(f"Only text content can be blanked, got parts of type {[p.get('type') for p in content]}.")
    return [{**part, "text": ""} for part in content]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row: dict[str, Any], filter_field: str = "input_ids") -> bool:
    """A content-bearing ``filter_field`` and an ``attention_mask``, where present, that is not all zero."""
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def _is_integer_list(kind: pa.DataType) -> bool:
    return (pa.types.is_list(kind) or pa.types.is_large_list(kind)) and pa.types.is_integer(kind.value_type)


def _rows_with_nonzero(column: pa.ChunkedArray) -> np.ndarray:
    """Per row of an integer-list column, whether it holds a nonzero value: ``any(row)``, a null value counting as 0."""
    parts = []
    for chunk in column.chunks:
        offsets = chunk.offsets.to_numpy()
        values = chunk.values
        if values.null_count:
            values = pc.fill_null(values, 0)
        # A row holds a nonzero value exactly when the bitwise OR of its values is nonzero.
        values = values.to_numpy()[offsets[0] : offsets[-1]]
        filled = offsets[1:] > offsets[:-1]
        rows = np.zeros(len(chunk), dtype=bool)
        if filled.any():
            rows[filled] = np.bitwise_or.reduceat(values, (offsets[:-1] - offsets[0])[filled]) != 0
        parts.append(rows)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=bool)


def _arrow_mask_refusal(dataset: Dataset, filter_field: str) -> str | None:
    """Why :func:`valid_example_mask` cannot read ``dataset`` off Arrow, or None when it can."""
    if not isinstance(dataset, Dataset):
        return f"{type(dataset).__name__} is not a single Dataset"
    if dataset._indices is not None:
        return "it has an indices mapping"
    if filter_field not in dataset.column_names:
        return f"it has no {filter_field!r} column"
    for column in (filter_field, "attention_mask"):
        if column in dataset.column_names and not _is_integer_list(dataset.data.column(column).type):
            return f"{column!r} is {dataset.data.column(column).type}, not a list of integers"
    return None


def valid_example_mask(dataset: Dataset, filter_field: str = "input_ids") -> np.ndarray | None:
    """:func:`is_valid_example` of every row at once, read off the Arrow columns without decoding a row to Python, or
    None, with the reason logged, unless ``filter_field`` and any ``attention_mask`` are integer-list columns of a
    dataset with no indices mapping. Content-bearing is a non-null, non-empty list; a null mask row keeps its row."""
    refusal = _arrow_mask_refusal(dataset, filter_field)
    if refusal is not None:
        if is_local_main_process():
            logger.info(f"Checking rejected rows one at a time: {refusal}.")
        return None
    ids = dataset.data.column(filter_field)
    keep = pc.fill_null(pc.list_value_length(ids), 0).to_numpy(zero_copy_only=False) > 0
    if "attention_mask" in dataset.column_names:
        mask = dataset.data.column("attention_mask")
        keep &= _rows_with_nonzero(mask) | pc.is_null(mask).to_numpy(zero_copy_only=False)
    return keep


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
