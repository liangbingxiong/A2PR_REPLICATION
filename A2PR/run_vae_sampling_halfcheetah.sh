#!/bin/bash
# VAE sampling stability experiment on halfcheetah-medium-v2.
# Usage:
#   bash run_vae_sampling_halfcheetah.sh serial
#   bash run_vae_sampling_halfcheetah.sh parallel

MODE=${1:-serial}
mkdir -p logs_vae_sampling

run_one() {
  local name=$1
  local sampling=$2
  local samples=$3
  local select=$4

  if [ "$MODE" = "parallel" ]; then
    for s in 0 1 2 3 4; do
      python main.py \
        --env_id halfcheetah-medium-v2 \
        --seed $s \
        --alpha 40.0 \
        --vae_weight 1.0 \
        --mask 1.0 \
        --discount 0.99 \
        --ablation none \
        --vae_sampling $sampling \
        --vae_samples $samples \
        --vae_select $select \
        --device cuda:0 \
        > logs_vae_sampling/${name}_s${s}.log 2>&1 &
    done
    wait
  else
    for s in 0 1 2 3 4; do
      echo "[$(date +%T)] START $name seed=$s"
      python main.py \
        --env_id halfcheetah-medium-v2 \
        --seed $s \
        --alpha 40.0 \
        --vae_weight 1.0 \
        --mask 1.0 \
        --discount 0.99 \
        --ablation none \
        --vae_sampling $sampling \
        --vae_samples $samples \
        --vae_select $select \
        --device cuda:0 \
        > logs_vae_sampling/${name}_s${s}.log 2>&1
      echo "[$(date +%T)] DONE  $name seed=$s"
    done
  fi
}

run_one original original 5 q
run_one det_mean det_mean 5 q
run_one det_zero det_zero 5 q
run_one best_of_k_K5_q best_of_k 5 q
run_one best_of_k_K10_q best_of_k 10 q
run_one best_of_k_K20_q best_of_k 20 q
# Optional: for a fixed state A(s,a)=Q(s,a)-V(s) has the same argmax as Q(s,a).
# run_one best_of_k_K5_advantage best_of_k 5 advantage

echo "ALL DONE"
