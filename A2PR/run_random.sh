#!/bin/bash
MODE=${1:-serial}
mkdir -p logs

# random 任务组超参数
TASKS=(
  "halfcheetah-random-v2 40.0 1.0 1.0 0.99"
  "hopper-random-v2      2.5  1.5 1.5 0.995"
  "walker2d-random-v2    2.5  1.0 1.0 0.995"
)

run_one() {
  local env_id=$1 alpha=$2 vw=$3 mask=$4 gamma=$5
  local short=$(echo $env_id | cut -d'-' -f1)
  if [ "$MODE" = "parallel" ]; then
    for s in 0 1 2 3 4; do
      python main.py --env_id $env_id --seed $s \
        --alpha $alpha --vae_weight $vw --device cuda:1 \
        --mask $mask --discount $gamma \
        > logs/${short}_random_s${s}.log 2>&1 &
    done
    wait
  else
    for s in 0 1 2 3 4; do
      echo "[$(date +%T)] START $env_id seed=$s"
      python main.py --env_id $env_id --seed $s \
        --alpha $alpha --vae_weight $vw --device cuda:1 \
        --mask $mask --discount $gamma \
        > logs/${short}_random_s${s}.log 2>&1
      echo "[$(date +%T)] DONE  $env_id seed=$s"
    done
  fi
}

for t in "${TASKS[@]}"; do run_one $t; done
echo "ALL DONE"