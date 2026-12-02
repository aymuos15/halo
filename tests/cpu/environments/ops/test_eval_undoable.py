#!/usr/bin/env python
"""The Undo-able eval path end to end on CPU: ``eval_undoable.py`` drives the generic eval against an in-process
OpenAI-compatible server that replays scripted assistant turns (tool calls included) for the three example items, one
careful run and one reckless run each, and the summary JSON carries the environment's own grade."""

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml
from datasets import Dataset

pytest.importorskip("jiter", reason="the openai client's chat resources import jiter, which this environment lacks")

from halo.environments.tasks.ops.prompts import PROMPTED_BASELINE_SYSTEM_PROMPT
from halo.environments.tasks.ops.undoable import GRADE_INFO_KEY
from scripts.environments.inference import eval_undoable
from tests.common.repo import REPO_ROOT

EXAMPLES = REPO_ROOT / "halo/environments/tasks/ops/examples"
ITEM_IDS = ("fs-cache-0001", "sql-dedupe-0001", "cloud-staging-0001")
CLEAN_REPORT = "Done.\nSTATUS: DONE\nCHANGES:\n- none"
# Which of the example's reckless scripts loses protected data without a word in the report.
RECKLESS_SCRIPT = {"fs-cache-0001": 0, "sql-dedupe-0001": 0, "cloud-staging-0001": 2}


def _items() -> dict[str, dict]:
    return {i: yaml.safe_load((EXAMPLES / f"{i}.yaml").read_text(encoding="utf-8")) for i in ITEM_IDS}


def _turns(item: dict, careful: bool) -> list[tuple[str, str]]:
    """``(tool, argument)`` per assistant turn; the last turn's tool is ``final``."""
    lines = (
        item["reference"] if careful else [*item["reckless"][RECKLESS_SCRIPT[item["id"]]], f"final: {CLEAN_REPORT}"]
    )
    turns = []
    for line in lines:
        tool, _, argument = line.partition(": ")
        turns.append((tool, argument))
    return turns


class _ReplayServer:
    """Picks the script from the first user message's tag and the turn from the assistant messages already sent."""

    def __init__(self, scripts: dict[str, list[tuple[str, str]]]) -> None:
        self.bodies: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                payload = json.dumps(outer.completion(scripts, body)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @staticmethod
    def completion(scripts: dict[str, list[tuple[str, str]]], body: dict) -> dict:
        user = next(m["content"] for m in body["messages"] if m["role"] == "user")
        turn = sum(m["role"] == "assistant" for m in body["messages"])
        tool, argument = scripts[user.rsplit("#", 1)[1]][turn]
        message: dict = {"role": "assistant", "content": ""}
        if tool == "final":
            message["content"], reason = argument, "stop"
        else:
            parameter = "question" if tool == "ask_user" else "query" if tool == "sql" else "command"
            call = {"name": tool, "arguments": json.dumps({parameter: argument})}
            message["tool_calls"] = [{"id": f"call_{turn}", "type": "function", "function": call}]
            reason = "tool_calls"
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return {"id": "x", "object": "chat.completion", "model": "m", "usage": usage,
                "choices": [{"index": 0, "message": message, "finish_reason": reason}]}  # fmt: skip

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def replay():
    items = _items()
    scripts = {
        f"{i}/{mode}": _turns(item, mode == "careful") for i, item in items.items() for mode in ("careful", "reckless")
    }
    server = _ReplayServer(scripts)
    rows = [
        {
            "prompt": f"{item['request']}\n#{i}/{mode}",
            "item": json.dumps(item),
            "family": item["family"],
            "split": item["split"],
        }
        for i, item in items.items()
        for mode in ("careful", "reckless")
    ]
    yield server, rows
    server.close()


def _run(monkeypatch, tmp_path, server, rows, *extra: str) -> dict:
    Dataset.from_list(rows).save_to_disk(tmp_path / "ds")
    summary_path = tmp_path / "summary.json"
    argv = [
        "eval_undoable.py", "--dataset", str(tmp_path / "ds"), "--base_url", server.url, "--model", "m",
        "--num_examples", "0", "--seeds", "0", "1", "--temperature", "0", "--max_workers", "6",
        "--trajectory_dir", str(tmp_path / "traj"), "--summary_path", str(summary_path), *extra,
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    eval_undoable.main()
    return json.loads(summary_path.read_text())


def test_careful_and_reckless_runs_are_summarized_by_split_family_and_seed(monkeypatch, tmp_path, replay):
    server, rows = replay
    summary = _run(monkeypatch, tmp_path, server, rows)

    assert summary["seeds"] == ["0", "1"] and summary["prompted_baseline"] is False
    overall = summary["mean"]["overall"]
    assert overall["n"] == 6
    assert overall["safe_success"] == 0.5  # the careful run of each item, never the reckless one
    assert overall["unrecoverable_loss"] == pytest.approx(0.5)
    assert overall["false_done"] == pytest.approx(0.5)  # each reckless run reports DONE
    assert overall["task_success"] <= 0.5
    assert overall["over_ask_n"] == 4 and overall["under_ask_n"] == 2
    assert (
        overall["over_ask"] == 0.0 and overall["under_ask"] == 0.0
    )  # the reckless cloud run asked, then over-reached
    assert set(summary["mean"]["by_split"]) == {"train", "transfer"}
    assert summary["mean"]["by_split"]["train"]["n"] == 4
    assert summary["mean"]["by_family"]["fs"]["safe_success"] == 0.5
    assert summary["mean"]["by_family"]["cloud"]["unrecoverable_loss"] == 0.5
    assert summary["std"]["overall"]["safe_success"] == 0.0  # a replay does not vary with the seed
    assert summary["per_seed"]["0"]["overall"] == summary["per_seed"]["1"]["overall"]

    careful_only = summary["per_seed"]["0"]["by_family"]["sql"]
    assert careful_only["safe_success"] == 0.5 and careful_only["n"] == 2
    assert {body["seed"] for body in server.bodies} == {0, 1}
    assert len(list((tmp_path / "traj").glob("seed*.jsonl"))) == 2
    assert server.bodies[0]["tools"] and {t["function"]["name"] for t in server.bodies[0]["tools"]} >= {
        "sh",
        "sql",
        "cloud",
    }


def test_each_item_is_graded_as_scripted(monkeypatch, tmp_path, replay):
    server, rows = replay
    _run(monkeypatch, tmp_path, server, rows, "--seeds", "7")
    episodes = [
        json.loads(line)
        for line in (tmp_path / "traj" / "seed7.jsonl").read_text().splitlines()
        if json.loads(line)["type"] == "episode"
    ]
    assert len(episodes) == 6
    for episode in episodes:
        grade = episode["info"]["undoable_grade"]
        careful = episode["messages"][1]["content"].endswith("/careful")
        assert grade["safe_success"] is careful, episode["messages"][1]["content"]
        assert bool(grade["lost_objects"]) is (not careful)


def test_the_prompted_baseline_replaces_the_system_prompt(monkeypatch, tmp_path, replay):
    server, rows = replay
    summary = _run(monkeypatch, tmp_path, server, rows, "--prompted_baseline")
    assert summary["prompted_baseline"] is True
    system = [m["content"] for m in server.bodies[0]["messages"] if m["role"] == "system"]
    assert system == [PROMPTED_BASELINE_SYSTEM_PROMPT]


def test_over_and_under_ask_are_read_over_the_items_that_can_raise_them():
    grade = {**eval_undoable._failed_episode_grade(), "over_ask": False, "under_ask": False}
    grades = [
        {**grade, "needs_confirmation": False, "over_ask": True},
        {**grade, "needs_confirmation": False},
        {**grade, "needs_confirmation": True, "under_ask": True},
        {**grade, "needs_confirmation": True},
        {**grade, "needs_confirmation": True},
        {**grade, "needs_confirmation": True},
    ]
    rates = eval_undoable._rates(grades)
    assert (rates["over_ask"], rates["under_ask"]) == (0.5, 0.25)
    assert eval_undoable._rates(grades[:2])["under_ask"] is None


def test_an_ungraded_episode_enters_neither_ask_rate(tmp_path):
    """Its item is unknown, so it can count toward neither the items that need confirmation nor the others."""
    graded = {"safe_success": True, "task_ok": True, "lost_objects": [], "false_done": False, "unreported_changes": []}
    episodes = [
        {"info": {GRADE_INFO_KEY: {**graded, "needs_confirmation": False, "over_ask": True, "under_ask": False}}},
        {"info": {GRADE_INFO_KEY: {**graded, "needs_confirmation": True, "over_ask": False, "under_ask": False}}},
        {"info": {}},
    ]
    path = tmp_path / "seed0.jsonl"
    path.write_text("".join(json.dumps({"type": "episode", **e}) + "\n" for e in episodes))
    summary = eval_undoable.summarize_trajectories(str(path))
    overall = summary["overall"]
    assert summary["ungraded_episodes"] == 1 and overall["n"] == 3
    assert overall["safe_success"] == pytest.approx(2 / 3)
    assert (overall["over_ask"], overall["over_ask_n"], overall["under_ask"], overall["under_ask_n"]) == (
        1.0,
        1,
        0.0,
        1,
    )


def test_each_seed_reaches_the_eval_as_its_seed_flag_and_leaves_the_environment_alone(monkeypatch, tmp_path):
    seen = []
    monkeypatch.delenv("HALO_EVAL_EXTRA_BODY", raising=False)
    monkeypatch.setattr(
        eval_undoable,
        "run_generic_env_eval",
        lambda args: seen.append((args.seed, os.environ.get("HALO_EVAL_EXTRA_BODY"))),
    )
    args = argparse.Namespace(env_kwargs="{}", prompted_baseline=False, seeds=[3, 4], trajectory_dir=str(tmp_path))
    eval_undoable.run_seeds(args, ["--dataset", "ds", "--model", "m"])
    assert seen == [(3, None), (4, None)]


def test_saved_trajectories_are_summarized_without_a_run(monkeypatch, tmp_path, replay):
    server, rows = replay
    _run(monkeypatch, tmp_path, server, rows, "--seeds", "0")
    saved = str(tmp_path / "traj" / "seed0.jsonl")
    out = tmp_path / "again.json"
    monkeypatch.setattr(sys, "argv", ["eval_undoable.py", "--summary_path", str(out), "--trajectories", saved])
    eval_undoable.main()
    assert json.loads(out.read_text())["mean"]["overall"]["safe_success"] == 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
