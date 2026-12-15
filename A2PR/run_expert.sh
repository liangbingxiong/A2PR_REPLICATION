#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1

MODE=${1:-serial}
mkdir -p logs
MASTER=logs/expert_master.log
: > $MASTER   # 清空旧 master 日志

echo "[$(date +%T)] cwd=$(pwd)  mode=$MODE  python=$(which python)" | tee -a $MASTER

TASKS=(
  "halfcheetah-medium-expert-v2 40.0 1.0 15.0 0.99"
  "hopper-medium-expert-v2      2.5  1.0 4.0 0.99"
  "walker2d-medium-expert-v2    2.5  1.0 0.8 0.99"
)

run_one() {
  local line="$1"
  local env_id alpha vw mask gamma
  read -r env_id alpha vw mask gamma <<< "$line"
  local short=$(echo "$env_id" | cut -d'-' -f1)

  if [ "$MODE" = "parallel" ]; then
    for s in 0 1 2 3 4; do
      CMD="python -u main.py --env_id $env_id --seed $s --alpha $alpha --vae_weight $vw --device cuda:3 --mask $mask --discount $gamma"
      echo "[$(date +%T)] LAUNCH $env_id seed=$s" | tee -a $MASTER
      echo "  CMD: $CMD" >> $MASTER
      $CMD > logs/${short}_medium_expert_s${s}.log 2>&1 &
    done
    wait
    echo "[$(date +%T)] batch done: $env_id" | tee -a $MASTER
  else
    for s in 0 1 2 3 4; do
      CMD="python -u main.py --env_id $env_id --seed $s --alpha $alpha --vae_weight $vw --device cuda:3 --mask $mask --discount $gamma"
      echo "[$(date +%T)] START $env_id seed=$s" | tee -a $MASTER
      echo "  CMD: $CMD" >> $MASTER
      $CMD > logs/${short}_medium_expert_s${s}.log 2>&1
      local rc=$?
      echo "[$(date +%T)] DONE  $env_id seed=$s (exit=$rc)" | tee -a $MASTER
      if [ $rc -ne 0 ]; then
        echo "  !! 非 0 退出，最后 20 行日志：" | tee -a $MASTER
        tail -20 logs/${short}_medium_expert_s${s}.log | tee -a $MASTER
      fi
    done
  fi
}

for t in "${TASKS[@]}"; do
  run_one "$t"
done
echo "[$(date +%T)] ALL DONE" | tee -a $MASTER