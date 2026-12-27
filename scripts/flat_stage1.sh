#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root in the mjlab environment.
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p runs
d=$(mktemp -d runs/flat_stage1_XXXXXX)
echo "Experiment directory $d"
if (($# == 0)); then
  set -- risk F3 F4 F0 F1 F2
fi
groups=()
for mode in "$@"; do
  case "$mode" in
  risk) opts=(--reset-review-share .2 --wm-review-share .15 --review-share .3 --scenario-screen-every 50 --scenario-screen-batch 128) ;;
  F0) opts=(--flat-skills off) ;;
  F1) opts=(--flat-skills mix) ;;
  F2) opts=(--flat-skills balanced) ;;
  F4) opts=(--flat-skills joint) ;;
  F3) opts=(--flat-skills tracking) ;;
  *) exit 2 ;;
  esac
  groups+=("$d/$mode")
  echo "$(date -Is) start $mode"
  python -u -B -m supermimic.train_fast --task EngineAI-T800-AMP-Flat --device cuda:0 \
    --updates 5000 --log-every 50 --checkpoint-every 1000 --seed 42 --num-envs 4090 \
    --batch-size 4096 --actor-microbatch 2048 --horizon 48 --wm-pretrain-updates 500 \
    --yaw-rate-std .5 --heading-hold-weight .5 --straight-lateral-weight .25 \
    "${opts[@]}" --output "$d/$mode" >"$d/$mode.log" 2>&1
  echo "$(date -Is) completed $mode"
done
python -u -B -m supermimic.evaluation.flat_skills "${groups[@]}" >"$d/eval.log" 2>&1
grep '^SUMMARY' "$d/eval.log"
