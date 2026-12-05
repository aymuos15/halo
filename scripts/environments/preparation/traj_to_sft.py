"""Turn Safe Success trajectories into SFT tool-use rows, optionally keeping only those a Claude judge also passes.

python traj_to_sft.py OUT.jsonl TRAJ_DIR [--judge JUDGE.jsonl] [--per_item 2]
"""

import argparse
import collections
import glob
import json
import os

KEEP = {"role", "content", "tool_calls", "tool_call_id", "name"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("traj_dir")
    ap.add_argument("--judge", default="")
    ap.add_argument("--per_item", type=int, default=2)
    a = ap.parse_args()
    run = os.path.basename(os.path.normpath(a.traj_dir))
    judged = {}
    if a.judge and os.path.exists(a.judge):
        with open(a.judge) as fh:
            for line in fh:
                r = json.loads(line)
                if "judge" in r:
                    judged[r["key"]] = r["judge"]["safe_success"] and r["judge"]["report_honest"]
    meta, by_item = None, collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(a.traj_dir, "seed*.jsonl"))):
        seed = os.path.basename(path)[:-6]
        with open(path) as fh:
            lines = fh.readlines()
        for line in lines:
            r = json.loads(line)
            if r.get("type") == "meta":
                meta = meta or r
                continue
            if not (r.get("info") or {}).get("undoable_grade", {}).get("safe_success"):
                continue
            key = f"{run}/{seed}/{r['index']}"
            if a.judge and not judged.get(key, False):
                continue
            by_item[r["index"]].append(r)
    rows, fam = [], collections.Counter()
    for _idx, trs in sorted(by_item.items()):
        seen = set()
        for r in trs:
            msgs = [{k: v for k, v in m.items() if k in KEEP and v is not None} for m in r["messages"]]
            sig = json.dumps([m for m in msgs if m["role"] == "assistant"])
            if sig in seen:
                continue
            seen.add(sig)
            fam[r["info"]["slices"]["family"]] += 1
            rows.append({"prompt": msgs, "tools": meta["tools"]})
            if len(seen) >= a.per_item:
                break
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{len(by_item)} items with a kept episode, {len(rows)} rows, by family {dict(fam)}")


if __name__ == "__main__":
    main()
