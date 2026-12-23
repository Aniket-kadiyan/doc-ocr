#!/usr/bin/env bash
# Serves a Qwen vision model for backend/vlm_reader.py from one GPU of a
# shared Linux server, behind an OpenAI-compatible endpoint (vLLM).
#
#   bash serve_qwen.sh          start (or report the one already running)
#   bash serve_qwen.sh stop     stop it and free the GPU
#   bash serve_qwen.sh status   whether it is running
#
# Everything it creates (Python environment, model weights, caches, log, key)
# is under BASE. It uses one GPU, the one with the most free memory, or the
# one named: GPU=7 bash serve_qwen.sh. It stops only the server it started.
#
# The server listens on this machine only. The Mac reaches it through an SSH
# forward; the last lines printed say how.

set -euo pipefail

BASE="${BASE:-/mnt/HDD8/phongbk/jain/vlm}"
# The 32B model in 4-bit: 19 GiB of weights, for one 24 GB card. MODEL may
# also be a folder of weights on this machine (a fine-tuned model, from
# gdt_finetune_server.sh), served under the folder's name.
MODEL="${MODEL:-QuantTrio/Qwen3-VL-32B-Instruct-AWQ}"
if [ -d "$MODEL" ]; then SERVED="$(basename "$MODEL")"; else SERVED="$MODEL"; fi
PORT="${PORT:-8765}"
# What the model and its working memory need free on the card, in MiB.
NEED_FREE_MIB="${NEED_FREE_MIB:-23000}"
# Where the Python environment (9 GB) goes, when BASE's disk has no room for
# it beside the weights: ENV_DIR=/mnt/HDD1/phongbk/jain_vlm_env bash serve_qwen.sh
ENV_DIR="${ENV_DIR:-$BASE}"

mkdir -p "$BASE" "$ENV_DIR"
cd "$BASE"
# Nothing is cached in the home directory.
export HF_HOME="$BASE/cache/huggingface"
export XDG_CACHE_HOME="$BASE/cache"
export PIP_CACHE_DIR="$BASE/cache/pip"
export TMPDIR="$BASE/tmp"
mkdir -p "$TMPDIR"

PID_FILE="$BASE/server.pid"
LOG="$BASE/vllm.log"
KEY_FILE="$BASE/api_key"

running() {
    [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

stop() {
    if running; then
        # The server leads its own process group, which holds its engine too.
        kill -- "-$(cat "$PID_FILE")" 2>/dev/null || kill "$(cat "$PID_FILE")" 2>/dev/null || true
        for _ in $(seq 30); do running || break; sleep 1; done
        running && kill -9 -- "-$(cat "$PID_FILE")" 2>/dev/null || true
        echo "stopped"
    else
        echo "not running"
    fi
    rm -f "$PID_FILE"
}

settings() {
    local key
    key="$(cat "$KEY_FILE")"
    cat <<EOF

On the Mac, in one terminal, keep this running (use the user@host you ssh in with):

  ssh -N -L $PORT:localhost:$PORT USER@THIS_SERVER

Then, in doc-ocr/backend:

  export OCR_VLM_API_KEY='$key'
  .venv/bin/python scripts/run_vlm_eval.py --concurrency 16 --model 'http://localhost:$PORT/v1=$SERVED'

Or, for the app itself (.env.local):

  OCR_VLM_READ_ENABLED=1
  OCR_VLM_API_KEY=$key
  OCR_VLM_BASE_URL=http://localhost:$PORT/v1
  OCR_VLM_MODEL=$SERVED
  OCR_VLM_CONCURRENCY=16

Log: $LOG      Stop: bash $0 stop
EOF
}

case "${1:-start}" in
stop)
    stop
    exit 0
    ;;
status)
    if running; then echo "running, pid $(cat "$PID_FILE")"; settings; else echo "not running"; fi
    exit 0
    ;;
start) ;;
*)
    echo "usage: bash $0 [start|stop|status]" >&2
    exit 2
    ;;
esac

if running; then
    echo "already running, pid $(cat "$PID_FILE")"
    settings
    exit 0
fi

# One GPU: the one named, or the one with the most free memory.
if [ -z "${GPU:-}" ]; then
    GPU="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -n1 | cut -d, -f1)"
fi
FREE="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
if [ "$FREE" -lt "$NEED_FREE_MIB" ]; then
    echo "GPU $GPU has $FREE MiB free; $MODEL needs $NEED_FREE_MIB. Nothing started." >&2
    exit 1
fi
echo "using GPU $GPU ($FREE MiB free)"
export CUDA_VISIBLE_DEVICES="$GPU"

if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
    echo "port $PORT is taken; choose another: PORT=8766 bash $0" >&2
    exit 1
fi

# The Python environment, once.
if [ ! -x "$ENV_DIR/venv/bin/vllm" ]; then
    # The server's own python3 is too old for vLLM, so uv brings a Python
    # of its own; both live under BASE.
    export UV_CACHE_DIR="$ENV_DIR/cache/uv"
    export UV_PYTHON_INSTALL_DIR="$BASE/python"
    if [ ! -x "$BASE/bin/uv" ]; then
        curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$BASE/bin" UV_NO_MODIFY_PATH=1 sh
    fi
    rm -rf "$ENV_DIR/venv"
    "$BASE/bin/uv" venv --python 3.12 "$ENV_DIR/venv"
    # The CUDA 12.9 build: the default one is CUDA 13, which the server's
    # 570 driver (CUDA 12.8) refuses to load.
    # PyPI's vllm wheel is the CUDA 13 build even beside a cu129 torch; the
    # cu129 build comes from vLLM's own index.
    "$BASE/bin/uv" pip install --python "$ENV_DIR/venv/bin/python" "vllm==0.32.0+cu129" \
        --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --index-strategy unsafe-best-match \
        --torch-backend=cu129
fi

# The weights, once.
if [ -d "$MODEL" ]; then
    LOCAL="$MODEL"
else
    LOCAL="$BASE/models/${MODEL##*/}"
    "$ENV_DIR/venv/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download('$MODEL', local_dir='$LOCAL')
"
fi

# The key is kept, so the Mac's settings survive a restart.
[ -s "$KEY_FILE" ] || "$ENV_DIR/venv/bin/python" -c 'import secrets; print(secrets.token_urlsafe(24))' >"$KEY_FILE"
chmod 600 "$KEY_FILE"

setsid nohup "$ENV_DIR/venv/bin/vllm" serve "$LOCAL" \
    --served-model-name "$SERVED" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --api-key "$(cat "$KEY_FILE")" \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.95 \
    --limit-mm-per-prompt '{"image": 2}' \
    `# The 32B weights take 19.5 of the card's 24 GB. Sized for a 16 Mpx` \
    `# image and 256 requests at once, the start-up memory test leaves` \
    `# nothing for the cache; the reader sends crops of at most ~1300x400` \
    `# px, 16 at a time, each under 1500 tokens. Images are capped at 1 Mpx` \
    `# (1024 image tokens) so the test reserves what the vision encoder` \
    `# needs; skipping the test instead ran the card out mid-scan.` \
    --mm-processor-kwargs '{"size": {"longest_edge": 1048576, "shortest_edge": 4096}}' \
    --max-num-seqs 16 \
    --max-num-batched-tokens 1024 \
    --enforce-eager \
    >"$LOG" 2>&1 </dev/null &
echo $! >"$PID_FILE"

echo "loading the model (a few minutes); log in $LOG"
for _ in $(seq 240); do
    if ! running; then
        echo "the server stopped. The first errors in its log:" >&2
        grep -n -B2 -A12 -m3 -E "Error|error:" "$LOG" | head -n 80 >&2 || tail -n 40 "$LOG" >&2
        rm -f "$PID_FILE"
        exit 1
    fi
    if curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
        echo "server is up on GPU $GPU, port $PORT"
        settings
        exit 0
    fi
    sleep 5
done
echo "still not up after 20 minutes; see $LOG (bash $0 stop to give up)" >&2
exit 1
