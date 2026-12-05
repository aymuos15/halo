#!/bin/bash
# Rollout server job: public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, network alias vllm, bucket at /b (ro).
# Env: MODEL, TRAINER_JOB (aymous/<id>), RUN. Exits once the trainer job has ended (HF Jobs API) or written
# /b/runs/$RUN/TRAINER_EXIT, so the server never bills idle.
set -u
nvidia-smi --query-gpu=name,memory.total --format=csv || true
vllm serve "${MODEL}" \
  --port 8000 --host 0.0.0.0 \
  --dtype auto \
  --max-model-len 40960 \
  --gpu-memory-utilization 0.85 \
  --weight-transfer-config '{"backend": "nccl"}' \
  --moe-backend triton \
  --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes &
VPID=$!
trainer_stage() {
  python3 - "$TRAINER_JOB" <<'EOF'
import json, os, sys, urllib.request
req = urllib.request.Request(f"https://huggingface.co/api/jobs/{sys.argv[1]}",
                             headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"})
try:
    print(json.load(urllib.request.urlopen(req, timeout=20))["status"]["stage"])
except Exception as e:
    print("UNKNOWN")
EOF
}
while kill -0 "$VPID" 2>/dev/null; do
  sleep 60
  stage=$(trainer_stage)
  if [ -f "/b/runs/${RUN}/TRAINER_EXIT" ] || ! [[ "$stage" =~ ^(RUNNING|SCHEDULING|UNKNOWN)$ ]]; then
    echo "WATCHDOG: trainer ended (stage=$stage); stopping vLLM"
    kill "$VPID"; sleep 20; kill -9 "$VPID" 2>/dev/null
    exit 0
  fi
done
echo "WATCHDOG: vLLM exited on its own"
exit 1
