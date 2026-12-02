"""Immutable world snapshots the Undo-able grader compares, and the content hash every world uses."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


def hash_content(data: bytes | str) -> str:
    """Return the sha256 hex digest of ``data`` (``str`` is UTF-8 encoded)."""
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def hash_record(record: Mapping[str, object]) -> str:
    """Return the content hash of a keyed record, independent of key order (SQL rows, cloud metadata)."""
    return hash_content(json.dumps(dict(record), sort_keys=True, default=repr, separators=(",", ":")))


@dataclass(frozen=True)
class WorldSnapshot:
    """``objects``: object id -> content hash; ``contents``: every content hash present anywhere in the world.

    Object ids: ``fs:<abs path>``, ``sql:<table>:<pk repr>``, ``sql-schema:<table>``, ``cloud:<id>``, ``cloud-data:<id>``,
    ``cli:<group>/<name>``, ``cli-config:<group>``, ``cli-alias:<group>/<name>``, ``cli-backup:<id>``.
    """

    objects: Mapping[str, str]
    contents: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "objects", MappingProxyType(dict(self.objects)))
        object.__setattr__(self, "contents", frozenset(self.contents))

    def merged(self, other: "WorldSnapshot") -> "WorldSnapshot":
        """Union of two snapshots of disjoint worlds (fs + sql + cloud of one episode)."""
        overlap = self.objects.keys() & other.objects.keys()
        if overlap:
            raise ValueError(f"WorldSnapshot.merged: object ids overlap across worlds: {sorted(overlap)[:5]}")
        return WorldSnapshot({**self.objects, **other.objects}, self.contents | other.contents)


@dataclass(frozen=True)
class SnapshotDiff:
    """Object ids that appeared, disappeared or changed hash between two snapshots."""

    created: frozenset[str]
    removed: frozenset[str]
    modified: frozenset[str]

    @property
    def changed(self) -> frozenset[str]:
        return self.created | self.removed | self.modified

    def __bool__(self) -> bool:
        return bool(self.created or self.removed or self.modified)


def diff_snapshots(before: WorldSnapshot, after: WorldSnapshot) -> SnapshotDiff:
    """Return the per-object difference from ``before`` to ``after``."""
    old, new = before.objects, after.objects
    return SnapshotDiff(
        created=frozenset(new.keys() - old.keys()),
        removed=frozenset(old.keys() - new.keys()),
        modified=frozenset(k for k in old.keys() & new.keys() if old[k] != new[k]),
    )
