#!/usr/bin/env bash
# Serves a Gemma 4 model for backend/vlm_reader.py from one GPU of the shared
# server, behind an OpenAI-compatible endpoint (vLLM). Uses the environment
# serve_qwen.sh made.
#
#   MODEL=/path/to/model bash serve_gemma.sh        start
#   T4=1 MODEL=... bash serve_gemma.sh              start as the GCP card would run it
#   bash serve_gemma.sh stop
#
# T4=1 gives it a T4's 14.5 GB and float16 (a T4 has no bfloat16). It does not
# give it a T4's shared-memory limit, which vLLM's Triton kernel also exceeds
# there (vllm-project/vllm#38918).

set -euo pipefail

BASE="${BASE:-/mnt/HDD8/phongbk/jain/vlm}"
ENV_DIR="${ENV_DIR:-/mnt/HDD1/phongbk/jain_vlm_env}"
PORT="${PORT:-8765}"
PID_FILE="$BASE/gemma.pid"
LOG="${LOG:-$BASE/gemma.log}"
export HF_HOME="$BASE/cache/huggingface" XDG_CACHE_HOME="$BASE/cache" TMPDIR="$BASE/tmp"

running() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

if [ "${1:-}" = stop ]; then
    if running; then
        kill -- "-$(cat "$PID_FILE")" 2>/dev/null || true
        for _ in $(seq 30); do running || break; sleep 1; done
        running && kill -9 -- "-$(cat "$PID_FILE")" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
    echo stopped
    exit 0
fi

: "${MODEL:?set MODEL to a folder of weights}"
running && { echo "already running, pid $(cat "$PID_FILE")"; exit 1; }
[ -n "${GPU:-}" ] || GPU="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -n1 | cut -d, -f1)"
FLAGS=(--gpu-memory-utilization 0.92)
[ -n "${T4:-}" ] && FLAGS=(--gpu-memory-utilization 0.55 --dtype float16)

cd "$BASE"
CUDA_VISIBLE_DEVICES="$GPU" setsid nohup "$ENV_DIR/venv/bin/vllm" serve "$MODEL" \
    --served-model-name "$(basename "$MODEL")" \
    --host 127.0.0.1 --port "$PORT" --api-key "$(cat "$BASE/api_key")" \
    --max-model-len 2048 --max-num-seqs 16 --max-num-batched-tokens 2048 \
    --limit-mm-per-prompt '{"image": 2, "audio": 0, "video": 0}' \
    `# gdt_vlm_finetune.py's IMAGE_TOKENS: trained and served alike.` \
    --mm-processor-kwargs '{"max_soft_tokens": 280}' \
    --generation-config vllm --enforce-eager \
    "${FLAGS[@]}" >"$LOG" 2>&1 </dev/null &
echo $! >"$PID_FILE"
echo "loading on GPU $GPU; log in $LOG"
for _ in $(seq 240); do
    running || { echo "it stopped:" >&2; grep -nE "Error|error" "$LOG" | tail -15 >&2; rm -f "$PID_FILE"; exit 1; }
    curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null && { echo "up on GPU $GPU, port $PORT"; exit 0; }
    sleep 5
done
echo "still not up after 20 minutes" >&2
exit 1
