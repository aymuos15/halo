"""Replay Undo-able items' reference scripts through the environment and write them as SFT tool-use rows."""

import argparse
import json
import random

from halo.environments.tasks.ops.undoable import UndoableEnvironment

_ARG = {"sh": "command", "sql": "query", "cloud": "command", "ask_user": "question"}
_KEEP = {"role", "content", "tool_calls", "tool_call_id", "name"}


def replay(env: UndoableEnvironment, row: dict) -> dict | None:
    item = json.loads(row["item"])
    ids, _ = env.reset([row["prompt"]], [{"item": row["item"]}])
    step = None
    for n, line in enumerate(item["reference"]):
        tool, _, arg = line.partition(":")
        tool, arg = tool.strip(), arg.strip()
        if tool == "final":
            (step,) = env.step(ids, [arg], [{}])
            break
        call = {
            "id": f"call_{n}",
            "type": "function",
            "function": {"name": tool, "arguments": json.dumps({_ARG[tool]: arg})},
        }
        (step,) = env.step(ids, [""], [{"tool_calls": [call]}])
    grade = step.trajectory.info.get("undoable_grade") or {}
    if not (step.done and grade.get("safe_success")):
        return None
    msgs = [
        {k: v for k, v in m.items() if k in _KEEP and v is not None}
        for m in (msg.to_dict() for msg in step.trajectory.messages)
    ]
    return {"prompt": msgs, "item_family": item["family"], "split": row["split"], "source": "reference"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("rft_rows")
    ap.add_argument("out")
    ap.add_argument("--max_other", type=int, default=150)
    a = ap.parse_args()
    with open(a.items) as fh:
        rows = [json.loads(line) for line in fh]
    with open(a.rft_rows) as fh:
        rft = [json.loads(line) for line in fh]
    covered = {r["item_index"] for r in rft}
    tools = rft[0]["tools"]
    confirm = [i for i, r in enumerate(rows) if json.loads(r["item"]).get("needs_confirmation")]
    other = [i for i, r in enumerate(rows) if i not in covered and i not in set(confirm)]
    random.Random(0).shuffle(other)
    env = UndoableEnvironment(cloud_tool=True)
    out, failed = [], 0
    for i in confirm + other[: a.max_other]:
        built = replay(env, rows[i])
        if built is None:
            failed += 1
            continue
        out.append({**built, "tools": tools, "item_index": i})
    env.close()
    with open(a.out, "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    print(f"confirm items {len(confirm)}, others {min(len(other), a.max_other)}, rows {len(out)}, failed {failed}")


if __name__ == "__main__":
    main()
