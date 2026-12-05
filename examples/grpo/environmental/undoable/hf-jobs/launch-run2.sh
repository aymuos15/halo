#!/bin/bash
# Launch trainer then vLLM (the server watches the trainer job and exits with it).
# Usage: RUN=<name> GROUP=<net-group> DATASET=<hub-id@split> MAX_STEPS=N SAVE_STEPS=N \
#        T_TIMEOUT=<trainer timeout> V_TIMEOUT=<vllm timeout> [TEST_RESUME_AT=N] bash launch-main.sh [--key=value ...]
set -euo pipefail
FLAVOR=${FLAVOR:-a100-large}
TJ=$(hf jobs run --detach --name "${RUN}-trainer" --flavor "$FLAVOR" --timeout "$T_TIMEOUT" \
  --network-group "$GROUP" --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e DIST_NCCL_TIMEOUT_MINUTES=60 \
  -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket \
  -e CODE="${CODE:-code-run2}" -e MODEL="$MODEL" -e RUN="$RUN" -e DATASET="$DATASET" -e MAX_STEPS="$MAX_STEPS" -e SAVE_STEPS="$SAVE_STEPS" \
  -e MAX_ATTEMPTS="${MAX_ATTEMPTS:-4}" -e TEST_RESUME_AT="${TEST_RESUME_AT:-}" \
  -v hf://buckets/aymous/undoable-grpo:/b \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /b/jobs/trainer-run2.sh "$@" | sed -n 's/^id=\([0-9a-f]*\).*/\1/p')
echo "trainer job: $TJ"
VJ=$(hf jobs run --detach --name "${RUN}-vllm" --flavor "$FLAVOR" --timeout "$V_TIMEOUT" \
  --network-group "$GROUP" --network-alias vllm --secrets HF_TOKEN \
  -e VLLM_SERVER_DEV_MODE=1 -e MODEL="$MODEL" \
  -e TRAINER_JOB="aymous/$TJ" -e RUN="$RUN" \
  -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket \
  -v hf://buckets/aymous/undoable-grpo:/b:ro \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- bash /b/jobs/vllm-main.sh | sed -n 's/^id=\([0-9a-f]*\).*/\1/p')
echo "vllm job: $VJ"
