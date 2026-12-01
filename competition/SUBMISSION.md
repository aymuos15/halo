# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @aymuos15
- Branch of the public fork that holds the final code: opt-gemma-tok

## What changed and why

On the Gemma 4 row, the raw-text tokenize stage of `prepare_dataset.py` took 39.2 s. The map took about 31.4 s, of which the Rust tokenizer was about 18 s, and a filter that dropped 0 rows took about 7.6 s. I made three changes under `halo/data/`.

- `build_text_batch_processor` replaces `build_text_row_processor`. For a stock fast tokenizer it makes one `encode_batch_fast` call per 1000-row batch and builds `input_ids` and `attention_mask` in Arrow at the widths `datasets` infers. Any other tokenizer is encoded row by row, and the reason is logged.
- `valid_example_mask` in `rejected_rows.py` reads the rejected-row mask off the Arrow columns. `_drop_rejected_rows` falls back to the row filter when a column is not an integer list or the dataset has an indices mapping.
- Under fork, `_PickledOnceCallable` pickles only its cache key, and each worker takes the callable from inherited memory. That removes the serial pickling of the 27 MB tokenizer, about 2.9 s, and each worker's rebuild of it, about 2.8 s more, for every multi-worker coordinated map.

## Result

The kit's `compare.py run` on the reference row measured 2,662,529.2 to 6,558,182.2 text-tokens/s, 2.46 times or +146.3%. It interleaved the base commit and the change, one discarded warm-up and 3 repeats per side, with 16 map workers on 16 pinned CPUs of an Intel Core i9-11900K with 8 cores and 16 threads. Inputs and `batch_digests` matched the base on every repeat; the Gemma 4 digest is `9613f0d65be5d64ac055383c7ca1835c0b10276be383f923fa81969317d94186`.

- whole sample: 2,662,529.2 to 6,558,182.2 text-tokens/s

The same code on two ECC machines, interleaved, 3 runs each, median, with digests equal on every run: Threadripper PRO 9945WX, Gemma 4 2.47 times, Qwen3 2.12, Nemotron 1.77, Inkling 1.67, Mistral 1.65, gpt-oss 1.65; EPYC 7313, Gemma 4 2.54 times.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

It needs no GPU and runs in the Halo image on 16 CPUs; `run.gpus: 1` is what the kit gives for a tokenization row. Run it in a checkout of `base_commit` and in this branch, each with its own `--root`, and both last lines hold the same `batch_digests_sha256`. It takes 70 s from an empty scratch root and HF cache, downloads included.

## What it builds on

Nothing. No other team's work is reused, and no dependency is added.

## Limits

- Only the raw-text tokenize stage and the rejected-row filter change. Chat and VLM rows are tokenized as before.
- A tokenizer that is not a stock fast tokenizer takes the row-by-row path and gains only from the Arrow filter and the inherited callable. Ids matched the row-by-row path on all six competition tokenizers over 100k rows and edge cases.
- The inherited callable applies under the fork start method only; spawn and forkserver keep one pickle per map. The Arrow check falls back to the row filter, logging why, when a column is not an integer list or the dataset has an indices mapping.
- Measured on 16 pinned CPUs in a virtualenv with the versions `uv.lock` pins, not yet in the official image. Output also matched the base on another FineWeb-Edu file, synthetic rejection and edge cases, truncation, pre-shuffled input and chat mode.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aymuos15, 2026-12-01
