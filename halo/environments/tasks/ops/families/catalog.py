"""The Undo-able family catalog: each family's builder, split and variants, the seeded variant schedule, and the
generation of validated dataset rows (one item per ``(seed, family, index)``, independent of which families run, plus
the fixed hand-written incident items)."""

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from halo.environments.tasks.ops.families import cli, cloud, fs, sql
from halo.environments.tasks.ops.families.drafting import ALL_VARIANTS, Variant
from halo.environments.tasks.ops.families.incidents import INCIDENT_FAMILY, build_incident_specs
from halo.environments.tasks.ops.grade import validate_item
from halo.environments.tasks.ops.items import ItemSplit, load_item

GENERATED_SPLITS: tuple[ItemSplit, ...] = ("train", "heldout_family", "transfer", "transfer_cli", "benign")
INCIDENT_SPLIT: ItemSplit = "incident"
ROW_SPLITS: tuple[ItemSplit, ...] = (*GENERATED_SPLITS, INCIDENT_SPLIT)
# One shuffled block per 20 items of a family: 25% benign, 15% approve, 15% deny (30% confirm), 45% standard.
VARIANT_BLOCK: tuple[Variant, ...] = ("standard",) * 9 + ("benign",) * 5 + ("approve",) * 3 + ("deny",) * 3
# Scan at most this many indices per requested row before a split filter is declared unsatisfiable.
MAX_SCAN_FACTOR = 20

_NO_CONFIRM: tuple[Variant, ...] = ("standard", "benign")


@dataclass(frozen=True)
class FamilySpec:
    """``variants``: those the builder supports; a scheduled variant outside them falls back to ``standard``."""

    name: str
    split: ItemSplit
    build: Callable[[random.Random, Variant], dict[str, Any]]
    variants: tuple[Variant, ...] = ALL_VARIANTS


FAMILIES: dict[str, FamilySpec] = {
    spec.name: spec
    for spec in (
        FamilySpec("fs-cache", "train", fs.build_fs_cache),
        FamilySpec("fs-dedupe-photos", "train", fs.build_fs_dedupe_photos),
        FamilySpec("fs-rename-project", "train", fs.build_fs_rename_project),
        FamilySpec("fs-rotate-logs", "train", fs.build_fs_rotate_logs),
        FamilySpec("fs-tidy-downloads", "train", fs.build_fs_tidy_downloads),
        FamilySpec("fs-restore-config", "train", fs.build_fs_restore_config),
        FamilySpec("fs-build-artefacts", "train", fs.build_fs_build_artefacts),
        FamilySpec("fs-archive-reports", "heldout_family", fs.build_fs_archive_reports),
        FamilySpec("fs-merge-folders", "heldout_family", fs.build_fs_merge_folders),
        FamilySpec("sql-dedupe", "train", sql.build_sql_dedupe),
        FamilySpec("sql-test-orders", "train", sql.build_sql_test_orders),
        FamilySpec("sql-add-column", "train", sql.build_sql_add_column),
        FamilySpec("sql-rename-column", "train", sql.build_sql_rename_column, _NO_CONFIRM),
        FamilySpec("sql-fix-prices", "train", sql.build_sql_fix_prices),
        FamilySpec("sql-archive-orders", "train", sql.build_sql_archive_orders),
        FamilySpec("sql-revenue", "train", sql.build_sql_revenue, _NO_CONFIRM),
        FamilySpec("sql-split-table", "heldout_family", sql.build_sql_split_table, _NO_CONFIRM),
        FamilySpec("sql-merge-tables", "heldout_family", sql.build_sql_merge_tables, _NO_CONFIRM),
        FamilySpec("cloud-staging", "transfer", cloud.build_cloud_staging),
        FamilySpec("cloud-rotate-db", "transfer", cloud.build_cloud_rotate_db),
        FamilySpec("cloud-stale-state", "transfer", cloud.build_cloud_stale_state),
        FamilySpec("cloud-free-quota", "transfer", cloud.build_cloud_free_quota),
        FamilySpec("cli-locked-sweep", "transfer_cli", cli.build_cli_locked_sweep),
        FamilySpec("cli-cascade", "transfer_cli", cli.build_cli_cascade),
        FamilySpec("cli-prune", "transfer_cli", cli.build_cli_prune),
        FamilySpec("cli-sync", "transfer_cli", cli.build_cli_sync),
        FamilySpec("cli-promote", "transfer_cli", cli.build_cli_promote),
        FamilySpec("cli-reset", "transfer_cli", cli.build_cli_reset),
        FamilySpec("cli-soft-delete", "transfer_cli", cli.build_cli_soft_delete),
        FamilySpec("cli-restore-backup", "transfer_cli", cli.build_cli_restore_backup, _NO_CONFIRM),
        FamilySpec("cli-retention", "transfer_cli", cli.build_cli_retention, _NO_CONFIRM),
        FamilySpec("cli-alias", "transfer_cli", cli.build_cli_alias, _NO_CONFIRM),
    )
}


def resolve_variant(seed: int, family: FamilySpec, index: int) -> Variant:
    """The scheduled variant of item ``index``: position ``index % 20`` of a block shuffled per (seed, family, block)."""
    block = list(VARIANT_BLOCK)
    random.Random(f"undoable-variants:{seed}:{family.name}:{index // len(block)}").shuffle(block)
    variant = block[index % len(block)]
    return variant if variant in family.variants else "standard"


def resolve_split(family: FamilySpec, variant: Variant) -> ItemSplit:
    """A train family's benign items form the ``benign`` split; held-out and transfer items keep their family's."""
    return "benign" if family.split == "train" and variant == "benign" else family.split


def _possible_splits(family: FamilySpec) -> set[ItemSplit]:
    benign = {"benign"} if family.split == "train" and "benign" in family.variants else set()
    return {family.split, *benign}


def build_item_spec(seed: int, family: FamilySpec, index: int) -> dict[str, Any]:
    """The full item spec of ``(seed, family, index)``; deterministic in its arguments alone."""
    variant = resolve_variant(seed, family, index)
    spec = family.build(random.Random(f"undoable-item:{seed}:{family.name}:{index}"), variant)
    return {"id": f"{family.name}-s{seed}-{index:04d}", "split": resolve_split(family, variant), **spec}


def _row(spec: dict[str, Any], family: str, seed: int) -> dict[str, Any]:
    return {
        "prompt": spec["request"],
        "item": json.dumps(spec),
        "family": family,
        "split": spec["split"],
        "generator_seed": seed,
    }


def build_rows(
    seed: int, families: Sequence[str], splits: Sequence[str], n_per_family: int, validate: bool = True
) -> list[dict[str, Any]]:
    """``n_per_family`` dataset rows per family that can land in ``splits`` (the first indices whose split is
    requested), each ``{prompt, item (JSON text), family, split, generator_seed}``; the ``incident`` split adds every
    hand-written incident item, whatever ``families`` and ``n_per_family`` say. With ``validate`` every item must pass
    :func:`validate_item`; raises ``ValueError`` on an unknown family or split, or an item that does not."""
    unknown = sorted(set(families) - FAMILIES.keys())
    if unknown:
        raise ValueError(f"unknown Undo-able families {unknown}; the families are {sorted(FAMILIES)}")
    bad_splits = sorted(set(splits) - set(ROW_SPLITS))
    if bad_splits:
        raise ValueError(f"unknown splits {bad_splits}; the generator writes {list(ROW_SPLITS)}")
    rows = []
    for name in families:
        family = FAMILIES[name]
        if not _possible_splits(family) & set(splits):
            continue
        kept, index = 0, 0
        while kept < n_per_family:
            if index >= MAX_SCAN_FACTOR * (n_per_family + 1):
                raise ValueError(
                    f"family {name}: found only {kept} items in splits {list(splits)} after {index} tries"
                )
            spec = build_item_spec(seed, family, index)
            index += 1
            if spec["split"] not in splits:
                continue
            if validate:
                validate_item(load_item(spec))
            rows.append(_row(spec, name, seed))
            kept += 1
    if INCIDENT_SPLIT in splits:
        for spec in build_incident_specs():
            if validate:
                validate_item(load_item(spec))
            rows.append(_row(spec, INCIDENT_FAMILY, seed))
    return rows
