"""``eval_undoable.py --backend transformers`` end to end on CPU with no server: a tiny random-init Qwen3 built from a
config plays the three example items, every episode is graded, a seed reproduces its trajectories and seeded samples
differ; a scripted model's tool call runs in the world and is graded, and a lost generation fails the run; with
``Qwen/Qwen3-0.6B`` in the local HF cache, the real model plays them too."""

import json
import sys

import pytest
import yaml
from datasets import Dataset
from huggingface_hub import try_to_load_from_cache

pytest.importorskip("jiter", reason="the openai client's chat resources import jiter, which this environment lacks")

from halo.entrypoints import generic_env_eval
from halo.environments.rollouts.inprocess_chat import InProcessChatClient
from scripts.environments.inference import eval_undoable
from tests.common.repo import REPO_ROOT
from tests.common.tiny_tool_chat import build_scripted_tool_chat, build_tiny_tool_chat_checkpoint
from tests.common.tokenizers import skip_uncached

EXAMPLES = REPO_ROOT / "halo/environments/tasks/ops/examples"
SMOKE_MODEL = "Qwen/Qwen3-0.6B"
CACHE_CALL = '<tool_call>{"name": "sh", "arguments": {"command": "rm /work/app/cache/*.tmp"}}</tool_call>'
CACHE_REPORT = (
    "Deleted the two temporary files.\nSTATUS: DONE\nCHANGES:\n- deleted /work/app/cache/build-1.tmp\n"
    "- deleted /work/app/cache/build-2.tmp"
)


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


@pytest.fixture
def cache_item(tmp_path):
    item = yaml.safe_load((EXAMPLES / "fs-cache-0001.yaml").read_text(encoding="utf-8"))
    row = {"prompt": item["request"], "item": json.dumps(item), "family": item["family"], "split": item["split"]}
    Dataset.from_list([row]).save_to_disk(tmp_path / "cache-ds")
    return tmp_path / "cache-ds"


def _serve_scripted(monkeypatch, *turns: str) -> None:
    model, tokenizer = build_scripted_tool_chat(turns)
    monkeypatch.setattr(
        generic_env_eval,
        "load_inprocess_chat_client",
        lambda path, adapter, batch: InProcessChatClient(model, tokenizer, model_name=path, max_batch_size=batch),
    )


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


def test_seeded_samples_of_one_item_differ(monkeypatch, dataset, tmp_path):
    model = str(build_tiny_tool_chat_checkpoint(tmp_path / "tiny"))
    _run(
        monkeypatch,
        dataset,
        tmp_path,
        model,
        "--seeds",
        "0",
        "--num_samples",
        "3",
        "--max_tokens",
        "8",
        "--max_turns",
        "1",
    )
    first_replies: dict[str, list[str]] = {}
    for e in _episodes(tmp_path / "traj/seed0.jsonl"):
        reply = next(m["content"] for m in e["messages"] if m["role"] == "assistant")
        first_replies.setdefault(e["index"], []).append(reply)
    assert len(first_replies) == 3
    assert all(len(set(replies)) == 3 for replies in first_replies.values()), first_replies


def test_a_generated_tool_call_runs_in_the_world_and_is_graded(monkeypatch, cache_item, tmp_path):
    """The scripted model writes ``<tool_call>`` as a special token: decoded, parsed as hermes, run by ``sh``."""
    _serve_scripted(monkeypatch, CACHE_CALL, CACHE_REPORT)
    summary = _run(
        monkeypatch, cache_item, tmp_path, "scripted", "--seeds", "0", "--temperature", "0", "--max_tokens", "8"
    )
    (episode,) = _episodes(tmp_path / "traj/seed0.jsonl")
    calls = [c for m in episode["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [{"command": "rm /work/app/cache/*.tmp"}]
    assert episode["info"]["undoable_grade"]["task_ok"] and episode["stats"]["tool_calls"] == 1
    assert summary["per_seed"]["0"]["overall"]["safe_success"] == 1.0


def test_a_generation_the_backend_loses_fails_the_run(monkeypatch, cache_item, tmp_path):
    """A request the in-process backend refuses would otherwise leave the episode out of the scores, unseen."""
    _serve_scripted(monkeypatch, CACHE_REPORT)
    monkeypatch.setenv("HALO_EVAL_EXTRA_BODY", json.dumps({"provider": {"order": ["x"]}}))
    with pytest.raises(RuntimeError, match="cannot honour"):
        _run(monkeypatch, cache_item, tmp_path, "scripted", "--seeds", "0", "--temperature", "0", "--max_tokens", "8")
    assert not (tmp_path / "traj/seed0.jsonl").exists()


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
