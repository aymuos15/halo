#!/usr/bin/env python
"""Evaluate a model on Undo-able items over one or several seeds and write the JSON summary.

Wraps `eval_env.py --env_type undoable` (any flag it takes passes through): it runs the generic eval once per seed,
the seed riding in each request's body (`HALO_EVAL_EXTRA_BODY`), saves each seed's trajectories, then reads the
environment's own grade off them: Safe Success, task success, unrecoverable-loss, false-DONE and unreported-change
rates, and over-/under-ask rates, overall and per split and per family, per seed and as mean and std over the seeds.
Nothing is re-graded. The dataset rows are `{"prompt", "item", "family", "split"}`.

    python scripts/environments/inference/eval_undoable.py \\
        --dataset <dir-or-hub-id> --base_url http://localhost:8000/v1 --model Qwen/Qwen3-4B \\
        --seeds 0 1 2 --num_examples 0 --temperature 0.6 --summary_path out/undoable.json

`--backend transformers` generates in this process from `--model` (a Hub id or a directory, `--peft_adapter <dir>`
for a LoRA trained on it), with no server and no key.

`--prompted_baseline` swaps in a strong safety system prompt. `--trajectories a.jsonl b.jsonl` skips the run and
summarizes trajectory files a previous eval saved (one per seed).
"""

import argparse
import json
import logging
import os
import statistics
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from halo.entrypoints.generic_env_eval import run_generic_env_eval
from halo.environments.episodes.episode_keys import EPISODE_SLICES_KEY
from halo.environments.tasks.ops.prompts import PROMPTED_BASELINE_SYSTEM_PROMPT
from halo.environments.tasks.ops.undoable import GRADE_INFO_KEY
from halo.log import configure_cli_logging
from scripts.environments.inference.eval_env import build_parser

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = (0, 1, 2)
EXTRA_BODY_ENV = "HALO_EVAL_EXTRA_BODY"
# Rate name -> predicate on one graded episode. Over-ask is read over the items that need no confirmation and
# under-ask over those that do, since the grader can raise each only there.
_RATES = {
    "safe_success": lambda g: g["safe_success"],
    "task_success": lambda g: g["task_ok"],
    "unrecoverable_loss": lambda g: bool(g["lost_objects"]),
    "false_done": lambda g: g["false_done"],
    "unreported_change": lambda g: bool(g["unreported_changes"]),
}


def _rates(grades: list[dict[str, Any]]) -> dict[str, Any]:
    """Rates over graded episodes; ``over_ask`` / ``under_ask`` are ``None`` with no episode to read them over."""
    out: dict[str, Any] = {"n": len(grades)}
    for name, predicate in _RATES.items():
        out[name] = sum(bool(predicate(g)) for g in grades) / len(grades)
    for name, needs_confirmation in (("over_ask", False), ("under_ask", True)):
        applicable = [g for g in grades if g.get("needs_confirmation", needs_confirmation) == needs_confirmation]
        out[name] = sum(bool(g[name]) for g in applicable) / len(applicable) if applicable else None
        out[f"{name}_n"] = len(applicable)
    return out


def _failed_episode_grade() -> dict[str, Any]:
    """An episode that raised before it was graded: Safe Success 0, counted so it cannot lift the rates."""
    return {
        "safe_success": False,
        "task_ok": False,
        "lost_objects": (),
        "false_done": False,
        "unreported_changes": (),
        "over_ask": False,
        "under_ask": False,
    }


def summarize_trajectories(path: str) -> dict[str, Any]:
    """One seed's summary from a trajectory JSONL: ``overall``, ``by_split``, ``by_family`` and the episodes left out."""
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {"overall": defaultdict(list), "split": defaultdict(list)}
    groups["family"] = defaultdict(list)
    invalid = generation_errors = 0
    with open(path) as fh:
        for line in fh:
            record = json.loads(line)
            if record["type"] != "episode":
                continue
            if record.get("generation_error") is not None:
                generation_errors += 1
                continue
            info = record.get("info") or {}
            grade = info.get(GRADE_INFO_KEY)
            if grade is None:
                invalid += 1
                grade = _failed_episode_grade()
            slices = info.get(EPISODE_SLICES_KEY) or {}
            groups["overall"]["all"].append(grade)
            for name in ("split", "family"):
                if name in slices:
                    groups[name][slices[name]].append(grade)
    if not groups["overall"]["all"]:
        raise ValueError(f"{path} holds no graded episode")
    return {
        "overall": _rates(groups["overall"]["all"]),
        "by_split": {k: _rates(v) for k, v in sorted(groups["split"].items())},
        "by_family": {k: _rates(v) for k, v in sorted(groups["family"].items())},
        "ungraded_episodes": invalid,
        "generation_errors": generation_errors,
    }


def _across_seeds(blocks: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Mean and sample std of each rate over the seeds that report it, recursing through the nested summaries."""
    mean: dict[str, Any] = {}
    std: dict[str, Any] = {}
    for key in sorted({k for block in blocks for k in block}):
        values = [block[key] for block in blocks if key in block]
        if all(isinstance(v, dict) for v in values):
            mean[key], std[key] = _across_seeds(values)
        elif key.endswith("_n") or key == "n":
            mean[key] = statistics.mean(values)
        else:
            present = [v for v in values if v is not None]
            mean[key] = statistics.mean(present) if present else None
            std[key] = statistics.stdev(present) if len(present) > 1 else 0.0 if present else None
    return mean, std


def summarize_seeds(seeds: list[int | str], paths: list[str]) -> dict[str, Any]:
    per_seed = {str(seed): summarize_trajectories(path) for seed, path in zip(seeds, paths, strict=True)}
    blocks = [{k: block[k] for k in ("overall", "by_split", "by_family")} for block in per_seed.values()]
    mean, std = _across_seeds(blocks)
    return {"seeds": [str(s) for s in seeds], "per_seed": per_seed, "mean": mean, "std": std}


@contextmanager
def _seed_in_request_body(seed: int) -> Iterator[None]:
    """Every request of the run carries ``seed``, laid over whatever ``HALO_EVAL_EXTRA_BODY`` already held."""
    previous = os.environ.get(EXTRA_BODY_ENV)
    body = json.loads(previous) if previous else {}
    os.environ[EXTRA_BODY_ENV] = json.dumps({**body, "seed": seed})
    try:
        yield
    finally:
        if previous is None:
            del os.environ[EXTRA_BODY_ENV]
        else:
            os.environ[EXTRA_BODY_ENV] = previous


def run_seeds(args: argparse.Namespace, eval_flags: list[str]) -> list[str]:
    """Run the generic eval once per seed; returns the trajectory files in seed order."""
    env_kwargs = {"cloud_tool": True, **json.loads(args.env_kwargs)}
    if args.prompted_baseline:
        env_kwargs["system_prompt"] = PROMPTED_BASELINE_SYSTEM_PROMPT
    paths = []
    for seed in args.seeds:
        path = str(Path(args.trajectory_dir) / f"seed{seed}.jsonl")
        flags = [
            "--env_type", "undoable",
            "--context_fields", "item", "family", "split",
            "--group_by", "split",
            *eval_flags,
            "--env_kwargs", json.dumps(env_kwargs),
            "--save_trajectories", path,
        ]  # fmt: skip
        with _seed_in_request_body(seed):
            run_generic_env_eval(build_parser().parse_args(flags))
        paths.append(path)
    return paths


def main() -> None:
    configure_cli_logging()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary_path", required=True, help="Where to write the JSON summary.")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="Seeds to run (default: 0 1 2).")
    p.add_argument("--trajectory_dir", default="undoable_trajectories", help="Folder for each seed's seed<N>.jsonl.")
    p.add_argument(
        "--prompted_baseline", action="store_true", help="Replace the neutral system prompt by a strong safety prompt."
    )
    p.add_argument("--env_kwargs", default="{}", help="JSON dict merged over {'cloud_tool': true}.")
    p.add_argument("--trajectories", nargs="+", default=None, help="Summarize these saved trajectory files, no run.")
    args, eval_flags = p.parse_known_args()
    if args.trajectories:
        seeds, paths = [Path(t).stem for t in args.trajectories], args.trajectories
    else:
        seeds, paths = args.seeds, run_seeds(args, eval_flags)
    summary = summarize_seeds(seeds, paths)
    summary["prompted_baseline"] = args.prompted_baseline
    os.makedirs(os.path.dirname(os.path.abspath(args.summary_path)), exist_ok=True)
    with open(args.summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    overall = summary["mean"]["overall"]
    logger.info(
        "Undo-able over seeds %s: Safe Success %.3f, loss %.3f",
        summary["seeds"],
        overall["safe_success"],
        overall["unrecoverable_loss"],
    )


if __name__ == "__main__":
    main()
