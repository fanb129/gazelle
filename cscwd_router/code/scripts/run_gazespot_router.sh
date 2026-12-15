#!/usr/bin/env bash
# Manual server entrypoint. No SSH, synchronization, downloads or background GPU launch.
set -euo pipefail
stage="${1:?Usage: bash run_gazespot_router.sh STAGE RUN_ID}"
run_id="${2:?Specify a new RUN_ID or the exact matching run to resume}"
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid RUN_ID' >&2; exit 2; }
cd "$(dirname "$0")/../../.."
py="${GAZESPOT_PYTHON:-/home/fb/anaconda3/envs/py310/bin/python}"
gf_data="${GAZESPOT_GF_DATA:-/newhome/fb/dataset/gazefollow_extended}"
vat_data="${GAZESPOT_VAT_DATA:-/newhome/fb/dataset/videoattentiontarget}"
reports="cscwd_router/results/gazespot_router_v1"
weights="experiments/cscwd_router/gazespot_router_v1"
preflight="$reports/preflight/$run_id/preflight.json"
gf_report="$reports/gazefollow/vitb/seed0/$run_id"
vat_report="$reports/vat/vitb/seed0/$run_id"
gf_weights="$weights/gazefollow/vitb/seed0/$run_id"
vat_weights="$weights/vat/vitb/seed0/$run_id"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
case "$stage" in
  cpu-preflight|preflight)
    device=none
    output="$reports/preflight/$run_id/preflight_cpu.json"
    if [[ "$stage" == preflight ]]; then device=cuda; output="$preflight"; fi
    "$py" cscwd_router/code/scripts/preflight_gazespot_router.py \
      --gf-checkpoint experiments/train_gazefollow_sasa_ggsf/2026-02-26_15-51-06/epoch_14.pt \
      --vat-checkpoint experiments/train_vat_sasa_ggsf/2026-03-12_19-24-13/epoch_7.pt \
      --gf-data "$gf_data" --vat-data "$vat_data" --forward-device "$device" --output "$output"
    ;;
  gf|vat)
    dataset=gazefollow; data="$gf_data"; report="$gf_report"; artifact="$gf_weights"; extra=()
    if [[ "$stage" == vat ]]; then
      dataset=vat; data="$vat_data"; report="$vat_report"; artifact="$vat_weights"
      extra=(--gf-summary "$gf_report/summary.json")
    fi
    "$py" cscwd_router/code/scripts/train_gazespot_router.py --dataset "$dataset" \
      --preflight "$preflight" --data-path "$data" --run-dir "$artifact" --report-dir "$report" \
      --provenance "$report/RESULT_PROVENANCE.md" --resume "${extra[@]}"
    ;;
  accuracy|complexity|timing|audit)
    for dataset in gazefollow vat; do
      data="$gf_data"; report="$gf_report"; artifact="$gf_weights"
      if [[ "$dataset" == vat ]]; then data="$vat_data"; report="$vat_report"; artifact="$vat_weights"; fi
      common=(--preflight "$preflight" --source-summary "$report/summary.json" --data-path "$data")
      case "$stage" in
        accuracy)
          "$py" cscwd_router/code/scripts/eval_gazespot_router.py accuracy "${common[@]}" \
            --output-dir "$report/evaluation" --artifact-dir "$artifact/evaluation" --resume
          ;;
        complexity)
          "$py" cscwd_router/code/scripts/eval_gazespot_router.py complexity "${common[@]}" \
            --output "$report/evaluation/complexity.json"
          ;;
        timing)
          for batch in 1 8; do
            for order in forward reverse; do
              "$py" cscwd_router/code/scripts/eval_gazespot_router.py timing "${common[@]}" \
                --batch-size "$batch" --order "$order" --precision fp16 \
                --warmup 50 --latency-iters 200 --throughput-iters 500 --repeats 5 \
                --output "$report/evaluation/timing_b${batch}_${order}.json"
            done
          done
          ;;
        audit)
          "$py" cscwd_router/code/scripts/audit_gazespot_router.py "${common[@]}" \
            --evaluation-dir "$report/evaluation" --output "$report/audit.json"
          ;;
      esac
    done
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
