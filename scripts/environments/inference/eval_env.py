#!/usr/bin/env python
"""Evaluate a model on a registered environment (QA, exam, SWE, MCP, …) against an OpenAI-compatible endpoint, or with
no server under `--backend transformers`, reading prompts and answers from dataset columns. Per-env settings go
through `--env_kwargs`; `--training_config <yaml>` evaluates under a run's own contract. Competitive programming has
`eval_code_contests.py`."""

import argparse
from typing import get_args

from halo.configs.script_arguments import DEFAULT_ANSWER_FIELD
from halo.entrypoints.eval_contract import DEFAULT_SPLIT
from halo.entrypoints.generic_env_eval import DEFAULT_ID_FIELD, ENDPOINT_BACKEND, ChatBackend, run_generic_env_eval
from halo.environments.rollout_config import RolloutConfig
from halo.log import configure_cli_logging
from scripts.environments.eval_arguments import add_eval_args


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate a model on a registered environment via an OpenAI-compatible endpoint or in-process."
    )
    p.add_argument(
        "--env_type",
        default=None,
        help="Registered environment name (qa_search, exam_qa, swe, mcp, ...). Required unless "
        "--training_config names one (environment_type).",
    )
    add_eval_args(p)
    p.add_argument("--split", default=DEFAULT_SPLIT, help="Dataset split (default: %(default)s).")
    p.add_argument("--prompt_field", default="prompt", help="Row field holding the prompt.")
    p.add_argument(
        "--answer_field",
        default=DEFAULT_ANSWER_FIELD,
        help="Row field holding the expected answer. A renamed field must name a column; the default may be absent.",
    )
    p.add_argument("--context_fields", nargs="*", default=[], help="Extra row fields to pass through as context.")
    p.add_argument("--group_by", default=None, help="Row field to bucket the report by.")
    p.add_argument(
        "--id_field",
        default=DEFAULT_ID_FIELD,
        help="Row field naming an example in the results and trajectories. A renamed field must name a column; "
        "the default may be absent.",
    )
    p.add_argument(
        "--env_kwargs", default="{}", help="JSON dict merged into the env config (e.g. search_backend, open_book)."
    )
    p.add_argument("--num_examples", type=int, default=100, help="Cap on examples (0 = all).")
    p.add_argument("--num_samples", type=int, default=1, help="Episodes per example (success@k).")
    p.add_argument(
        "--success_threshold",
        type=float,
        default=1.0,
        help="Reward at/above which a sample is a success, for an environment that reports no solve verdict "
        "of its own (one that does is scored on it).",
    )
    # No default: each env class carries its own, and passing one would cap every env at a number none of them chose.
    p.add_argument("--max_turns", type=int, default=None, help="Max env turns per episode (default: the env's own).")
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=f"Sampling temperature (default: the training config's under --training_config, else "
        f"{RolloutConfig.temperature}).",
    )
    p.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help=f"Max tokens per generation (default: the training config's under --training_config, else "
        f"{RolloutConfig.max_tokens}; reasoning models need a lot).",
    )
    p.add_argument("--max_workers", type=int, default=32, help="Concurrent episodes.")
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed every request; each further sample of a row (--num_samples) draws its own seed from it.",
    )
    p.add_argument(
        "--backend",
        choices=get_args(ChatBackend),
        default=ENDPOINT_BACKEND,
        help="Who generates: the OpenAI-compatible endpoint at --base_url, or transformers in this process, loading "
        "--model (a Hub id or a directory) with no server; it batches up to --max_workers turns at a time.",
    )
    p.add_argument(
        "--peft_adapter",
        default=None,
        help="--backend transformers only: a PEFT adapter directory trained on --model, applied over it.",
    )
    return p


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def main() -> None:
    configure_cli_logging()
    run_generic_env_eval(parse_args())


if __name__ == "__main__":
    main()
