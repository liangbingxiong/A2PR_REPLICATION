#!/bin/bash
MODE=${1:-serial}
mkdir -p logs

# AntMaze 任务组: 走 A2PR.py 构造函数默认超参
# 默认: alpha=2.5, vae_weight=1.0, mask=1.0, discount=0.99
TASKS=(
  "antmaze-umaze-v2"
  "antmaze-umaze-diverse-v2"
  "antmaze-medium-play-v2"
  "antmaze-medium-diverse-v2"
  "antmaze-large-play-v2"
  "antmaze-large-diverse-v2"
)

run_one() {
  local env_id=$1
  local short=$(echo $env_id | sed 's/antmaze-//; s/-v2//')
  if [ "$MODE" = "parallel" ]; then
    for s in 0 1 2 3 4; do
      python main.py --env_id $env_id --seed $s --device cuda:2 \
        > logs/${short}_s${s}.log 2>&1 &
    done
    wait
  else
    for s in 0 1 2 3 4; do
      echo "[$(date +%T)] START $env_id seed=$s"
      python main.py --env_id $env_id --seed $s --device cuda:2 \
        > logs/${short}_s${s}.log 2>&1
      echo "[$(date +%T)] DONE  $env_id seed=$s"
    done
  fi
}

for t in "${TASKS[@]}"; do run_one $t; done
echo "ALL DONE"