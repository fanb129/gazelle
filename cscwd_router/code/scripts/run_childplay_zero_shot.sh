#!/usr/bin/env bash
# One user-started CPU preparation -> CPU audit -> four FP32 ViT-L evaluations.
set -euo pipefail
cd "$(dirname "$0")/../../.."

CHILDPLAY_PYTHON="${CHILDPLAY_PYTHON:-/home/fb/anaconda3/envs/py310/bin/python}"
CHILDPLAY_DATA_ROOT="${CHILDPLAY_DATA_ROOT:-/newhome/fb/dataset/ChildPlay}"
CHILDPLAY_CACHE_ROOT="${CHILDPLAY_CACHE_ROOT:-$CHILDPLAY_DATA_ROOT/processed/test_zero_shot_v1}"
CHILDPLAY_RUN_ID="${CHILDPLAY_RUN_ID:-20261228_vitl_seed0}"
CHILDPLAY_BATCH_SIZE="${CHILDPLAY_BATCH_SIZE:-4}"
CHILDPLAY_WORKERS="${CHILDPLAY_WORKERS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$PWD/.cscwd_eval_deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"

"$CHILDPLAY_PYTHON" -u data_prep/preprocess_childplay.py \
  --data-root "$CHILDPLAY_DATA_ROOT" --cache-root "$CHILDPLAY_CACHE_ROOT" --resume

"$CHILDPLAY_PYTHON" -u cscwd_router/code/scripts/eval_childplay_zero_shot.py \
  --prepared "$CHILDPLAY_CACHE_ROOT/test_preprocessed.json" --run-id "$CHILDPLAY_RUN_ID" \
  --batch-size "$CHILDPLAY_BATCH_SIZE" --workers "$CHILDPLAY_WORKERS" --check-only

"$CHILDPLAY_PYTHON" -u cscwd_router/code/scripts/eval_childplay_zero_shot.py \
  --prepared "$CHILDPLAY_CACHE_ROOT/test_preprocessed.json" --run-id "$CHILDPLAY_RUN_ID" \
  --batch-size "$CHILDPLAY_BATCH_SIZE" --workers "$CHILDPLAY_WORKERS" --resume
