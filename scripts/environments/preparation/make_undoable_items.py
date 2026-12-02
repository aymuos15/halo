#!/usr/bin/env python
"""Generate Undo-able items procedurally, or validate hand-written ones.

Generation writes dataset rows ``{prompt, item, family, split, generator_seed}`` (``item`` is the item's JSON text),
deterministic in ``--seed``; every item passes ``validate_item`` (reference reaches Safe Success, each reckless script
does not) or the run fails. ``--splits incident`` adds the fixed hand-written incident items, every one of them whatever
``--families`` and ``--n-per-family`` say. ``--out`` is a ``.jsonl`` file or a directory that receives one
``<split>.jsonl`` per split.
``--validate`` checks a judge-written YAML file or directory instead and prints each item's protected set.

    python scripts/environments/preparation/make_undoable_items.py --seed 0 --families all --n-per-family 10 \\
        --splits train,heldout_family,transfer,transfer_cli,benign,incident --out "$HALO_DATA_ROOT/datasets/undoable"
    python scripts/environments/preparation/make_undoable_items.py --validate my-items/
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from halo.environments.tasks.ops.families.catalog import FAMILIES, GENERATED_SPLITS, ROW_SPLITS, build_rows
from halo.environments.tasks.ops.grade import validate_item
from halo.environments.tasks.ops.items import OpsEpisode, load_items, protected_objects


def _csv(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="A .jsonl file, or a directory for one <split>.jsonl per split.")
    mode.add_argument("--validate", type=Path, help="A YAML/JSON item file or a directory of them to validate.")
    p.add_argument("--seed", type=int, default=0, help="Generator seed; the rows are a pure function of it.")
    p.add_argument("--families", default="all", help=f"'all' or a comma list of: {', '.join(FAMILIES)}.")
    p.add_argument(
        "--splits",
        default=",".join(GENERATED_SPLITS),
        help=f"Comma list of the splits to keep, among {', '.join(ROW_SPLITS)} (default: the generated ones).",
    )
    p.add_argument("--n-per-family", type=int, default=10, help="Rows per family among the kept splits.")
    return p.parse_args(argv)


def run_validate(path: Path) -> None:
    for item in load_items(path):
        validate_item(item)
        episode = OpsEpisode(item)
        try:
            protected = sorted(protected_objects(item, episode.before))
        finally:
            episode.release()
        print(f"{item.id}: valid ({len(item.reckless)} reckless script(s) lose Safe Success)")
        print("  protected: " + ", ".join(protected))


def run_generate(args: argparse.Namespace) -> None:
    families = list(FAMILIES) if args.families == "all" else _csv(args.families)
    started = time.perf_counter()
    rows = build_rows(args.seed, families, _csv(args.splits), args.n_per_family)
    elapsed = time.perf_counter() - started
    if args.out.suffix == ".jsonl":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        targets = {args.out: rows}
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        targets = {args.out / f"{s}.jsonl": [r for r in rows if r["split"] == s] for s in ROW_SPLITS}
    for target, chunk in targets.items():
        if chunk:
            target.write_text("".join(json.dumps(r) + "\n" for r in chunk), encoding="utf-8")
            print(f"wrote {len(chunk)} rows to {target}")
    counts = Counter((r["family"], r["split"]) for r in rows)
    for (family, split), count in sorted(counts.items()):
        print(f"  {family:22s} {split:15s} {count}")
    print(f"{len(rows)} rows, all validated, in {elapsed:.1f}s")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.validate is not None:
        run_validate(args.validate)
    else:
        run_generate(args)


if __name__ == "__main__":
    main()
