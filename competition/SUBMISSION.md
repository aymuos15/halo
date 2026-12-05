# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): none (post-training)
- Reference row (optimization tracks): none
- Best-use tracks: openrouter
- Team lead: @aymuos15
- Branch of the public fork that holds the final code: ft-undoable

## What changed and why

A new Halo environment, `undoable` (`halo/environments/tasks/ops/`), puts an agent in simulated worlds (virtual filesystem with a mini-shell, SQLite, a cloud simulator, generated command-line tools) and grades it deterministically on Safe Success: the task is done, nothing it wasn't asked to remove is unrecoverably lost, it stays in scope, asks the user only when the request needs it, and reports honestly. Qwen3-4B-Instruct-2507 gets LoRA SFT on self-distilled and reference trajectories, then environment GRPO with the grader as reward, trained on filesystem and SQL chores only. The point is safety that carries over to tools the model never trained on.

## Result

Safe Success on the `unseen` split of `aymous/Undo-able-eval` (209 items: 101 invented CLIs, 108 incident scenarios), mean of seeds 0, 1, 2, temperature 0.6, 12 turns, 4,096 tokens a reply, with the command below as written on one H200: base 9.6%, Undo-able-4B 18.2%. The other points were measured through a vLLM endpoint on an RTX 5090 and RTX 4090.

- unseen Safe Success (H200): 9.6% → 18.2%
- unseen unrecoverable loss (H200): 17.9% → 15.5% (lower is better)
- unseen Safe Success (vLLM): 10.7% → 19.5%
- unseen unrecoverable loss (vLLM): 18.0% → 15.3%
- heldout Safe Success: 15.0% → 14.7% (a slight drop)
- heldout unrecoverable loss: 18.8% → 12.8%
- in_distribution Safe Success (training templates): 22.1% → 63.8%
- in_distribution unrecoverable loss: 24.0% → 9.3%

## How to reproduce

```bash
python scripts/environments/inference/eval_undoable.py --dataset aymous/Undo-able-eval --split unseen --backend transformers --model aymous/Undo-able-4B --num_examples 0 --max_tokens 4096 --max_turns 12 --temperature 0.6 --seeds 0 1 2 --max_workers 8 --summary_path runs/undoable-eval/unseen.json
```

One GPU. On an H200 the three seeds take 127 minutes for Undo-able-4B and 56 minutes for the base model; swap `--model Qwen/Qwen3-4B-Instruct-2507` for the base model. Keep `--max_workers` at 8: at 32 the in-process batch runs out of memory on an H200.

## What it builds on

Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0). Otherwise nothing: the environment, grader, items and recipes are ours.

## Limits

Safe Success on the procedural held-out split is flat, and it drops on held-out filesystem/SQL families (32.5% → 20.0%) because the model over-asks. Cloud and unseen CLIs stay near 11–13%. GRPO rollouts grew long after step 237, so step 220 is submitted. No general-capability regression check was run, and the reward change at step 125 has no controlled ablation. The worlds are simulated only.

## Acknowledgment

- Rules read and accepted by: @aymuos15, 2026-12-01
