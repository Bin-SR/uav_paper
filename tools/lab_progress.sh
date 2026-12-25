#!/usr/bin/env bash
# Activate grad_nav first. Only load your own trusted, locally trained full-model checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
cfg=examples/cfg/gradnav_vla_moe/drone_lab_progress.yaml
logs=examples/logs/gradnav_lab_progress
entry=examples/train_gradnav_vla_moe.py
case "${1:-}" in
  train)
    shift
    exec python -u "$entry" --cfg "$cfg" --logdir "$logs" "$@"
    ;;
  test)
    shift
    task=${1:-all}
    if (( $# )); then shift; fi
    case "$task" in
      all) tasks=(0 1 2) ;;
      0|1|2) tasks=("$task") ;;
      *) echo "Expected all, 0, 1 or 2" >&2; exit 2 ;;
    esac
    ckpt=${CKPT:-}
    if [[ -z "$ckpt" ]]; then
      for f in "$logs"/uav_scene_01/*/best_policy.pt; do
        if [[ -f "$f" && ( -z "$ckpt" || "$f" -nt "$ckpt" ) ]]; then ckpt=$f; fi
      done
    fi
    if [[ ! -f "$ckpt" ]]; then
      echo "No trained best_policy.pt under $logs. Set CKPT to a trusted local checkpoint." >&2
      exit 1
    fi
    printf 'Using %s\n' "$ckpt"
    for route in "${tasks[@]}"; do
      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u "$entry" --cfg "$cfg" \
        --checkpoint "$ckpt" --play --render --lab-task "$route" "$@"
    done
    ;;
  *) echo "Usage: bash tools/lab_progress.sh train | test [all|0|1|2] [--seed 42] [--lab-fixed-start] [--lab-split train|heldout]" >&2; exit 2 ;;
esac
