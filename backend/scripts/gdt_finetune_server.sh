#!/usr/bin/env bash
# EXPERIMENT: replaces the Qwen3-VL-32B-AWQ that serve_qwen.sh served with
# Qwen3-VL-8B fine-tuned to read GD&T feature control frames, on the GPU
# server. Run from the copy of backend/ on the server:
#
#   bash code/scripts/gdt_finetune_server.sh all      every step below, in order,
#                                                      in the background
#   bash code/scripts/gdt_finetune_server.sh <step>   one step, here
#   bash code/scripts/gdt_finetune_server.sh bg <step>...   steps, in the background
#
#   remove32b  stop the VLM server and delete the 32B weights (~20 GB on HDD8)
#   setup      the training Python environment (torch, transformers, peft, bitsandbytes)
#   download   Qwen3-VL-8B-Instruct (~17 GB)
#   data       the dataset: drawn frames + the checked real frames in $WORK/real
#   check      one training batch printed: what the model is taught to reply
#   baseline   serve the plain 8B, score it on the test sets, stop it
#   train      QLoRA training, a few hours on one 3090 (NGPU=2 for two cards)
#   merge      fold the adapter into the weights: $WORK/models/qwen3vl-8b-gdt
#   serve      serve the fine-tuned model through serve_qwen.sh, for the Mac
#   eval       score the served fine-tuned model; compare with the baseline
#   status     what is running, free disk, the latest log lines
#
# Settings (environment): WORK (everything this makes), VLM_HOME (serve_qwen.sh's
# folder: key, server log), VLLM_ENV (serve_qwen.sh's vLLM environment), NGPU,
# SYNTHETIC (drawn frames), EPOCHS, BASE_MODEL, PORT, RUN (checkpoint folder),
# INIT_ADAPTER (train on from an earlier run's checkpoint), LR, TUNED (merged model), DATA. YES=1 skips the question
# before deleting the 32B.

set -euo pipefail

case "${1:-}" in "" | -h | --help) sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;; esac

WORK="${WORK:-/mnt/HDD1/phongbk/jain_gdt}"
VLM_HOME="${VLM_HOME:-/mnt/HDD8/phongbk/jain/vlm}"
VLLM_ENV="${VLLM_ENV:-/mnt/HDD1/phongbk/jain_vlm_env}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
OLD_MODEL="QuantTrio/Qwen3-VL-32B-Instruct-AWQ"
NGPU="${NGPU:-1}"
SYNTHETIC="${SYNTHETIC:-20000}"
EPOCHS="${EPOCHS:-2}"
PORT="${PORT:-8765}"
# Free memory a GPU needs to train on (4-bit 8B, batch 4, checkpointing).
TRAIN_FREE_MIB="${TRAIN_FREE_MIB:-20000}"

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="$CODE/scripts"
TRAIN_ENV="$WORK/train_env"
PY="$TRAIN_ENV/bin/python"
BASE_DIR="$WORK/models/${BASE_MODEL##*/}"
TUNED="${TUNED:-$WORK/models/qwen3vl-8b-gdt}"
RUN="${RUN:-$WORK/runs/gdt}"
DATA="${DATA:-$WORK/data}"
REAL="$WORK/real"
LOGS="$WORK/logs"

mkdir -p "$WORK" "$LOGS" "$WORK/tmp"
# Nothing is cached in the home directory.
export HF_HOME="$WORK/cache/huggingface"
export XDG_CACHE_HOME="$WORK/cache"
export PIP_CACHE_DIR="$WORK/cache/pip"
export UV_CACHE_DIR="$WORK/cache/uv"
export TMPDIR="$WORK/tmp"
export PYTHONUNBUFFERED=1

say() { printf '\n== %s\n' "$*"; }

free_gb() { df -BG --output=avail "$1" | tail -n1 | tr -dc '0-9'; }

need_disk() {
    local have
    have="$(free_gb "$WORK")"
    if [ "$have" -lt "$1" ]; then
        echo "$WORK has ${have} GB free; this step needs about $1 GB. Free some, or set WORK to a disk with room." >&2
        exit 1
    fi
}

need() {
    [ -e "$1" ] || { echo "missing $1: run the '$2' step first" >&2; exit 1; }
}

serve() {
    MODEL="$1" BASE="$VLM_HOME" ENV_DIR="$VLLM_ENV" PORT="$PORT" bash "$SCRIPTS/serve_qwen.sh"
}

serve_stop() {
    BASE="$VLM_HOME" bash "$SCRIPTS/serve_qwen.sh" stop
}

# The NGPU GPUs with the most free memory, if each has enough.
pick_gpus() {
    local picked
    picked="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
        sort -t, -k2 -nr | awk -F', *' -v need="$TRAIN_FREE_MIB" '$2 >= need {print $1}' | head -n "$NGPU" | paste -sd, -)"
    if [ "$(echo "$picked" | tr ',' '\n' | grep -c .)" -lt "$NGPU" ]; then
        echo "fewer than $NGPU GPUs have $TRAIN_FREE_MIB MiB free:" >&2
        nvidia-smi --query-gpu=index,memory.free --format=csv >&2
        exit 1
    fi
    echo "$picked"
}

score() {
    local name="$1" tag="$2"
    mkdir -p "$WORK/eval"
    "$PY" "$SCRIPTS/gdt_vlm_eval.py" "$DATA/test_real.jsonl" "$DATA/test_synthetic.jsonl" \
        --url "http://localhost:$PORT/v1" --model "$name" --key-file "$VLM_HOME/api_key" \
        --out "$WORK/eval/$tag"
}

step_remove32b() {
    local dirs=("$VLM_HOME/models/${OLD_MODEL##*/}" "$VLM_HOME/cache/huggingface/hub/models--${OLD_MODEL//\//--}")
    say "removing $OLD_MODEL"
    du -sh "${dirs[@]}" 2>/dev/null || true
    if [ "${YES:-}" != 1 ]; then
        read -r -p "stop the VLM server and delete these? [yes/no] " answer
        [ "$answer" = yes ] || { echo "kept"; exit 1; }
    fi
    serve_stop
    rm -rf "${dirs[@]}"
    echo "deleted; HDD8 now has $(free_gb "$VLM_HOME") GB free"
}

step_setup() {
    say "training environment in $TRAIN_ENV"
    if [ -x "$PY" ] && "$PY" -c "import torch, transformers, peft, bitsandbytes, cv2" 2>/dev/null; then
        echo "already set up"
    else
        need_disk 12
        local uv="$VLM_HOME/bin/uv"
        if [ ! -x "$uv" ]; then
            uv="$WORK/bin/uv"
            [ -x "$uv" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/bin" UV_NO_MODIFY_PATH=1 sh
        fi
        export UV_PYTHON_INSTALL_DIR="$WORK/python"
        rm -rf "$TRAIN_ENV"
        "$uv" venv --python 3.12 "$TRAIN_ENV"
        # cu128: the newest CUDA the server's 570 driver runs.
        "$uv" pip install --python "$PY" --torch-backend=cu128 \
            torch torchvision "transformers>=4.57,<5" "peft>=0.17" "accelerate>=1.10" "bitsandbytes>=0.46" \
            opencv-python-headless numpy pillow matplotlib huggingface_hub
    fi
    "$PY" -c "
import torch
assert torch.cuda.is_available(), 'torch sees no GPU'
print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.device_count(), 'GPUs')
"
}

step_download() {
    need "$PY" setup
    say "downloading $BASE_MODEL to $BASE_DIR"
    [ -f "$BASE_DIR/config.json" ] || need_disk 40
    "$PY" -c "
from huggingface_hub import snapshot_download
snapshot_download('$BASE_MODEL', local_dir='$BASE_DIR')
"
    du -sh "$BASE_DIR"
}

step_data() {
    need "$PY" setup
    say "building the dataset in $DATA"
    local args=(--out "$DATA" --synthetic "$SYNTHETIC")
    [ -d "$REAL" ] && args+=(--real "$REAL") || echo "no $REAL: drawn frames only (copy the harvested frames there)"
    [ -d "$WORK/fonts" ] && args+=(--fonts "$WORK/fonts")
    rm -rf "$DATA"
    "$PY" "$SCRIPTS/gdt_vlm_data.py" build "${args[@]}"
}

step_check() {
    need "$BASE_DIR/config.json" download
    need "$DATA/train.jsonl" data
    CUDA_VISIBLE_DEVICES="" "$PY" "$SCRIPTS/gdt_vlm_finetune.py" check --base "$BASE_DIR" --data "$DATA"
}

step_baseline() {
    need "$BASE_DIR/config.json" download
    need "$DATA/test_synthetic.jsonl" data
    say "baseline: the plain ${BASE_MODEL##*/}"
    serve_stop
    serve "$BASE_DIR"
    score "$(basename "$BASE_DIR")" base || true
    serve_stop
}

step_train() {
    need "$BASE_DIR/config.json" download
    need "$DATA/train.jsonl" data
    need_disk 5
    local gpus
    gpus="$(pick_gpus)"
    say "training on GPU $gpus; checkpoints in $RUN"
    export CUDA_VISIBLE_DEVICES="$gpus"
    local args=(train --base "$BASE_DIR" --data "$DATA" --out "$RUN" --epochs "$EPOCHS" --resume)
    [ -n "${INIT_ADAPTER:-}" ] && args+=(--init-adapter "$INIT_ADAPTER")
    [ -n "${LR:-}" ] && args+=(--lr "$LR")
    if [ "$NGPU" -gt 1 ]; then
        "$TRAIN_ENV/bin/torchrun" --standalone --nproc_per_node "$NGPU" "$SCRIPTS/gdt_vlm_finetune.py" "${args[@]}"
    else
        "$PY" "$SCRIPTS/gdt_vlm_finetune.py" "${args[@]}"
    fi
}

step_merge() {
    need "$RUN/adapter" train
    need_disk 20
    say "merging into $TUNED (on the CPU; needs ~20 GB of RAM)"
    rm -rf "$TUNED"
    CUDA_VISIBLE_DEVICES="" "$PY" "$SCRIPTS/gdt_vlm_finetune.py" merge --base "$BASE_DIR" --adapter "$RUN/adapter" --out "$TUNED"
}

step_serve() {
    need "$TUNED/config.json" merge
    say "serving $TUNED"
    serve_stop
    serve "$TUNED"
}

step_eval() {
    need "$DATA/test_synthetic.jsonl" data
    say "scoring the fine-tuned model"
    score "$(basename "$TUNED")" finetuned
    "$PY" - "$WORK/eval" <<'EOF'
import json, sys
from pathlib import Path
runs = {t: json.loads((Path(sys.argv[1]) / f"{t}.json").read_text()) for t in ("base", "finetuned") if (Path(sys.argv[1]) / f"{t}.json").exists()}
keys = ["frame_exact", "characteristic_right", "diameter_right", "tolerance_right", "modifiers_right", "datums_right", "not_a_frame_right"]
for test in ("test_real", "test_synthetic"):
    print(f"\n{test}" + "".join(f"{t:>12}" for t in runs))
    for key in keys:
        print(f"  {key:<22}" + "".join(f"{str((r.get(test) or {}).get(key)):>12}" for r in runs.values()))
EOF
}

step_status() {
    BASE="$VLM_HOME" bash "$SCRIPTS/serve_qwen.sh" status | head -n 3 || true
    # The background run's own command line, not this status call's.
    pgrep -af "gdt_vlm_finetune\.py|gdt_finetune_server\.sh run" || echo "no steps running"
    echo "free: $WORK $(free_gb "$WORK") GB, $VLM_HOME $(free_gb "$VLM_HOME") GB"
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
    local latest
    latest="$(ls -t "$LOGS"/*.log 2>/dev/null | head -n1 || true)"
    [ -n "$latest" ] && { echo "--- $latest"; tail -n 15 "$latest"; }
}

run_steps() {
    for step in "$@"; do
        declare -F "step_$step" >/dev/null || { echo "unknown step: $step" >&2; exit 2; }
        "step_$step"
    done
}

# Steps in the background, surviving the SSH session ending.
background() {
    local log="$LOGS/$(date +%Y%m%d-%H%M)-$(IFS=-; echo "$*").log"
    YES="${YES:-}" setsid nohup bash "${BASH_SOURCE[0]}" run "$@" >"$log" 2>&1 </dev/null &
    echo "running in the background (pid $!): $*"
    echo "follow it:  tail -f '$log'"
}

case "${1:-}" in
all)
    if [ "${YES:-}" != 1 ]; then
        read -r -p "this deletes $OLD_MODEL's weights first. Go on? [yes/no] " answer
        [ "$answer" = yes ] || exit 1
    fi
    YES=1 background remove32b setup download data baseline train merge serve eval
    ;;
bg)
    shift
    background "$@"
    ;;
run)
    shift
    run_steps "$@"
    ;;
*)
    run_steps "$@"
    ;;
esac
