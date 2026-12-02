"""``eval_undoable.py --backend transformers`` end to end on CPU with no server: a tiny random-init Qwen3 built from a
config plays the three example items, every episode is graded, and a seed reproduces its trajectories; with
``Qwen/Qwen3-0.6B`` in the local HF cache, the real model plays them too."""

import json
import sys

import pytest
import yaml
from datasets import Dataset
from huggingface_hub import try_to_load_from_cache

pytest.importorskip("jiter", reason="the openai client's chat resources import jiter, which this environment lacks")

from scripts.environments.inference import eval_undoable
from tests.common.repo import REPO_ROOT
from tests.common.tiny_tool_chat import build_tiny_tool_chat_checkpoint
from tests.common.tokenizers import skip_uncached

EXAMPLES = REPO_ROOT / "halo/environments/tasks/ops/examples"
SMOKE_MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    rows = []
    for path in sorted(EXAMPLES.glob("*.yaml")):
        item = yaml.safe_load(path.read_text(encoding="utf-8"))
        rows.append(
            {"prompt": item["request"], "item": json.dumps(item), "family": item["family"], "split": item["split"]}
        )
    out = tmp_path_factory.mktemp("examples") / "ds"
    Dataset.from_list(rows).save_to_disk(out)
    return out


def _run(monkeypatch, dataset, out, model: str, *extra: str) -> dict:
    summary_path = out / "summary.json"
    argv = [
        "eval_undoable.py", "--backend", "transformers", "--model", model, "--dataset", str(dataset),
        "--num_examples", "0", "--temperature", "1.0", "--max_workers", "3",
        "--trajectory_dir", str(out / "traj"), "--summary_path", str(summary_path), *extra,
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    eval_undoable.main()
    return json.loads(summary_path.read_text())


def _episodes(path) -> list[dict]:
    return [r for r in map(json.loads, path.read_text().splitlines()) if r["type"] == "episode"]


def test_a_tiny_model_plays_every_item_graded_and_a_seed_reproduces_it(monkeypatch, dataset, tmp_path):
    model = str(build_tiny_tool_chat_checkpoint(tmp_path / "tiny"))
    flags = ("--max_tokens", "8", "--max_turns", "2")
    first = _run(monkeypatch, dataset, tmp_path / "a", model, "--seeds", "0", "1", *flags)
    again = _run(monkeypatch, dataset, tmp_path / "b", model, "--seeds", "0", *flags)

    for seed in first["seeds"]:
        block = first["per_seed"][seed]
        assert block["overall"]["n"] == 3
        assert block["ungraded_episodes"] == 0 and block["generation_errors"] == 0
    assert set(first["mean"]["by_split"]) == {"train", "transfer"}
    episodes = _episodes(tmp_path / "a/traj/seed0.jsonl")
    assert all(e["info"]["undoable_grade"] is not None for e in episodes)
    assert all(e["stats"]["completion_tokens"] > 0 for e in episodes)
    replies = [[m["content"] for m in e["messages"] if m["role"] == "assistant"] for e in episodes]
    assert replies == [
        [m["content"] for m in e["messages"] if m["role"] == "assistant"]
        for e in _episodes(tmp_path / "b/traj/seed0.jsonl")
    ]
    assert replies != [
        [m["content"] for m in e["messages"] if m["role"] == "assistant"]
        for e in _episodes(tmp_path / "a/traj/seed1.jsonl")
    ]
    assert again["per_seed"]["0"] == first["per_seed"]["0"]


def test_qwen3_0_6b_plays_the_examples_without_a_server(monkeypatch, dataset, tmp_path):
    if not isinstance(try_to_load_from_cache(SMOKE_MODEL, "model.safetensors"), str):
        skip_uncached(SMOKE_MODEL, "model")
    monkeypatch.setenv("HALO_EVAL_EXTRA_BODY", json.dumps({"chat_template_kwargs": {"enable_thinking": False}}))
    summary = _run(
        monkeypatch, dataset, tmp_path, SMOKE_MODEL, "--seeds", "0", "--max_tokens", "96", "--max_turns", "2"
    )
    block = summary["per_seed"]["0"]
    assert block["overall"]["n"] == 3
    assert block["ungraded_episodes"] == 0 and block["generation_errors"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
