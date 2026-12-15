#!/bin/bash
# 正式复现三条 medium 任务，每个 5 个 seed
# 用法:
#   bash run_medium.sh parallel   # 并行(需大显存, 如3090)
#   bash run_medium.sh serial     # 串行(显存小就用这个, 推荐)

MODE=${1:-serial}          # 默认串行
mkdir -p logs

# 任务配置: "环境名 alpha vae_weight mask discount"
TASKS=(
  "halfcheetah-medium-v2 40.0 1.0 1.0 0.99"
  "hopper-medium-v2      2.5  1.0 0.4 0.99"
  "walker2d-medium-v2    2.5  1.5 1.0 0.99"
)

run_one() {
  local env_id=$1 alpha=$2 vw=$3 mask=$4 gamma=$5
  local short=$(echo $env_id | cut -d'-' -f1)   # halfcheetah / hopper / walker2d
  if [ "$MODE" = "parallel" ]; then
    for s in 0 1 2 3 4; do
      python main.py --env_id $env_id --seed $s \
        --alpha $alpha --vae_weight $vw --device cuda:0 \
        --mask $mask --discount $gamma \
        > logs/${short}_medium_s${s}.log 2>&1 &
    done
    wait
  else
    for s in 0 1 2 3 4; do
      echo "[$(date +%T)] START $env_id seed=$s"
      python main.py --env_id $env_id --seed $s \
        --alpha $alpha --vae_weight $vw --device cuda:0 \
        --mask $mask --discount $gamma \
        > logs/${short}_medium_s${s}.log 2>&1
      echo "[$(date +%T)] DONE  $env_id seed=$s"
    done
  fi
}

for t in "${TASKS[@]}"; do
  run_one $t
done
echo "ALL DONE"
