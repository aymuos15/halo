#!/bin/bash
# GRPO trainer job (pilot and main). Image: public.ecr.aws/whitecircle/halo:hopper-1.3.0, bucket at /b.
# Env: CODE (bucket dir holding the shipped working tree), DATASET, RUN (run name), MAX_STEPS, SAVE_STEPS,
#      MAX_ATTEMPTS (resume retries, default 4), TEST_RESUME_AT (pilot only: stop attempt 1 at this step to
#      exercise the resume path). Extra args pass through to the training script.
# Writes /b/runs/$RUN/TRAINER_EXIT (exit code) when it ends, whatever the cause; the vLLM job watches for it.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
META=/b/runs/$RUN              # job-side files (logs, sentinel, memory samples)
OUT=$META/train                # output_dir: the trainer refuses a non-empty one unless it resumes
mkdir -p "$META"
rm -f "$META/TRAINER_EXIT"
trap 'echo "${rc:-1}" > "$META/TRAINER_EXIT"' EXIT
# One tarball reads far faster from the bucket mount than thousands of small files.
if [ -f "/b/${CODE}.tar.gz" ]; then tar -xzf "/b/${CODE}.tar.gz" -C /workspace || exit 1; else cp -a "/b/${CODE}/." /workspace/ || exit 1; fi
cd /workspace
cat SHIPPED_FROM.txt 2>/dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import halo.environments.tasks.ops.grade as g; print('NO_PROGRESS_PENALTY', g.NO_PROGRESS_PENALTY, 'OVER_ASK_PENALTY', g.OVER_ASK_PENALTY)" || exit 1
sed -e "s#__DATASET__#${DATASET}#" -e "s#__MODEL__#${MODEL}#" /b/jobs/qwen3-4b-undoable-grpo.yaml > /tmp/run.yaml
grep -n -A1 '^dataset:' /tmp/run.yaml
# The ops CPU tests run while the server loads (they cost no extra wall time); result lands in the log.
( python -m pytest -m cpu -q -p no:cacheprovider tests/cpu/environments/ops > "$META/ops_tests.txt" 2>&1; \
  echo "OPS_TESTS rc=$? $(tail -1 "$META/ops_tests.txt")" ) &
VLLM_URL="http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000"
echo "rollout server: $VLLM_URL"
for i in $(seq 1 150); do
  python -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1]+'/health', timeout=5)" "$VLLM_URL" 2>/dev/null \
    && { echo "vllm healthy after $((i*10))s"; break; }
  sleep 10
done
# GPU memory sampler for the report (peak used MiB every 30 s).
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$META/gpu_mem_mib.txt"; sleep 30; done ) &

latest_ckpt() { ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1; }
rc=1
for attempt in $(seq 1 "${MAX_ATTEMPTS:-4}"); do
  steps=$MAX_STEPS
  [ "$attempt" = 1 ] && [ -n "${TEST_RESUME_AT:-}" ] && steps=$TEST_RESUME_AT
  ck=$(latest_ckpt)
  resume=()
  if [ -n "$ck" ] && [ -f "$ck/trainer_state.json" ]; then resume=(--resume_from_checkpoint="$ck")
  elif [ -d "$OUT" ]; then mv "$OUT" "$META/train.failed-$attempt" || OUT=$META/train-$attempt; fi   # no checkpoint: start clean
  echo "=== attempt $attempt: max_steps=$steps resume=${ck:-none} ($(date -u +%T)) ==="
  torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py /tmp/run.yaml \
    --rollout_server_url="$VLLM_URL" --output_dir="$OUT" \
    --max_steps="$steps" --save_steps="${SAVE_STEPS:-10}" "${resume[@]}" "$@" \
    2>&1 | tee -a "$META/trainer.log"
  rc=${PIPESTATUS[0]}
  echo "=== attempt $attempt exited rc=$rc ($(date -u +%T)) ==="
  if [ "$rc" = 0 ] && [ "$steps" = "$MAX_STEPS" ]; then break; fi
  [ "$rc" = 0 ] && continue   # the TEST_RESUME_AT stop: resume at once
  # A failure that made no new checkpoint since the last failure is not transient (config, OOM at load): stop.
  now=$(latest_ckpt)
  if [ "$attempt" -gt 1 ] && [ "${now:-none}" = "${prev_fail_ckpt:-unset}" ]; then echo "no progress since last failure; giving up"; break; fi
  prev_fail_ckpt=${now:-none}
  sleep 30
done
echo "TRAINER_DONE rc=$rc"
exit "$rc"
