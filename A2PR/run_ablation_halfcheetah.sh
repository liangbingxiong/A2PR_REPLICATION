#!/bin/bash
# Section 5.5 ablation on halfcheetah-medium-v2.
# Usage:
#   bash run_ablation_halfcheetah.sh serial
#   bash run_ablation_halfcheetah.sh parallel

MODE=${1:-serial}
mkdir -p logs_ablation

VARIANTS=("none" "wo_epbl" "base_vae" "wo_aapc")

run_one() {
  local ablation=$1
  if [ "$MODE" = "parallel" ]; then
    for s in 0 1 2 3 4; do
      python main.py \
        --env_id halfcheetah-medium-v2 \
        --seed $s \
        --alpha 40.0 \
        --vae_weight 1.0 \
        --mask 1.0 \
        --discount 0.99 \
        --ablation $ablation \
        --device cuda:0 \
        > logs_ablation/${ablation}_s${s}.log 2>&1 &
    done
    wait
  else
    for s in 0 1 2 3 4; do
      echo "[$(date +%T)] START $ablation seed=$s"
      python main.py \
        --env_id halfcheetah-medium-v2 \
        --seed $s \
        --alpha 40.0 \
        --vae_weight 1.0 \
        --mask 1.0 \
        --discount 0.99 \
        --ablation $ablation \
        --device cuda:0 \
        > logs_ablation/${ablation}_s${s}.log 2>&1
      echo "[$(date +%T)] DONE  $ablation seed=$s"
    done
  fi
}

for v in "${VARIANTS[@]}"; do
  run_one $v
done

echo "ALL DONE"
