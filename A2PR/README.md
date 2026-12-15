# Adaptive Advantage-guided Policy Regularization for Offline Reinforcement Learning

[![arXiv](https://img.shields.io/badge/arXiv-2405.19909-<COLOR>.svg)](https://arxiv.org/abs/2405.19909)

This repo is the official implementation of ICML'24 paper "Adaptive Advantage-guided Policy Regularization for Offline Reinforcement Learning".

If you find this repository useful for your research, please cite:

```bib
@inproceedings{
    A2PR,
    title={Adaptive Advantage-guided Policy Regularization for Offline Reinforcement Learning},
    author={Tenglong Liu and Yang Li and Yixing Lan and Hao Gao and Wei Pan and Xin Xu},
    booktitle={International Conference on Machine Learning},
    year={2024}
}
```

## Contents

- [Quick Start](#quick-start)
- [Install Dependency](#install-dependency)
- [实验复现指南](#实验复现指南)
- [结果保存与查看](#结果保存与查看)
- [当前版本的代码改动](#当前版本的代码改动)
- [常见问题与注意事项](#常见问题与注意事项)

## Quick start

Clone this repository and navigate to A2PR folder.

```bash
git clone https://github.com/ltlhuuu/A2PR.git
cd A2PR
```

## Install dependency

Environment configuration and dependencies are available in `environment.yaml` and `requirements.txt`.

First, create the conda environment.

```bash
conda env create -f environment.yaml
conda activate A2PR
```

Then install the remaining requirements (with MuJoCo already downloaded, if not see [here](#mujoco-installation)):

```bash
pip install -r requirements.txt
```

Install the [D4RL](https://github.com/Farama-Foundation/D4RL) benchmark:

```bash
git clone https://github.com/Farama-Foundation/D4RL.git
cd d4rl
pip install -e .
```

### MuJoCo installation

Download MuJoCo:

```bash
mkdir ~/.mujoco
cd ~/.mujoco
wget https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
tar -zxvf mujoco210-linux-x86_64.tar.gz
cd mujoco210
wget https://www.roboti.us/file/mjkey.txt
```

Then add the following line to `.bashrc`:

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.mujoco/mujoco210/bin
```

## 实验复现指南

本指南对应以下内容：

- 论文 5.1 节的实验设置，以及 5.2 节 Table 1 的完整 A2PR 主实验；
- 论文 5.5 节的三个消融变体；
- 本复现版新增的 VAE 采样稳定性与 Best-of-K 实验。

以下命令均默认在 `A2PR_REPLICATION/A2PR` 目录下执行：

```bash
cd A2PR_REPLICATION/A2PR
```

### 当前版本的复现范围

| 论文内容 | 当前代码支持情况 | 入口 |
|---|---|---|
| 5.1 设置 / 5.2 完整 A2PR 主实验 | 支持 | `main.py`、`run_random.sh`、`run_medium.sh`、`run_medium_replay.sh`、`run_expert.sh` |
| AntMaze 主实验 | 支持，但需手动覆盖论文中的 AntMaze 超参数 | `main.py`、`run_antmaze_default.sh` |
| 5.5 消融实验 | 支持 | `--ablation`、`run_ablation_halfcheetah.sh` |
| 新增 VAE 采样稳定性 / Best-of-K | 支持 | `--vae_sampling`、`run_vae_sampling_halfcheetah.sh` |
| 论文 5.3 自定义低质量数据集 | 未包含对应环境和数据生成代码 | 需要按论文描述自行实现 |
| 论文基线的训练代码 | 未包含；基线数值取自原论文 | 需要另取基线实现 |
| 论文 5.4 真实 Q 值估计的独立评估 | 未提供独立脚本；训练日志中有 Q 估计项 | 需要另写 rollout 评估脚本 |

## 5.1 节：标准 A2PR 实验

论文 5.1 节给出了数据集与基线设置；5.2 节给出了训练步数、随机种子和 Table 1 主结果。下面的步骤按 5.1/5.2 的设置运行完整 A2PR。

### 1. 标准实验约定

- 数据集：D4RL 的 Gym-MuJoCo 与 AntMaze，使用 `v2` 版本。
- 训练步数：论文使用 `1e6`；当前代码对应 `--max_timesteps 1000000`。
- 评估频率：当前代码每 `5000` 步评估一次，对应 `--eval_freq 5000`。
- 每次评估：`eval_policy` 默认跑 10 个 episode。
- 随机种子：论文使用 5 个随机种子；仓库脚本通常取 `0 1 2 3 4`。
- 最终指标：对每个种子取最后 10 次评估得分的平均，再对 5 个种子取平均；报告均值与标准误。
- 代码只实现 A2PR 的训练；TD3+BC、BCQ、BEAR、CQL、IQL、AW、OAP、PRDC 等基线数值直接取自原论文。

### 2. Gym 任务的超参数

下表的 `w1` 对应 `--vae_weight`，`w2` 对应 `--mask`，`gamma` 对应 `--discount`，`alpha` 对应 `--alpha`。

| 任务 | `--vae_weight` (w1) | `--mask` (w2) | `--discount` (gamma) | `--alpha` |
|---|---:|---:|---:|---:|
| `halfcheetah-random-v2` | 1.0 | 1.0 | 0.99 | 40.0 |
| `halfcheetah-medium-v2` | 1.0 | 1.0 | 0.99 | 40.0 |
| `halfcheetah-medium-replay-v2` | 1.5 | 0.8 | 0.995 | 40.0 |
| `halfcheetah-medium-expert-v2` | 1.0 | 15.0 | 0.99 | 40.0 |
| `hopper-random-v2` | 1.5 | 1.5 | 0.995 | 2.5 |
| `hopper-medium-v2` | 1.0 | 0.4 | 0.995 | 2.5 |
| `hopper-medium-replay-v2` | 1.5 | 0.5 | 0.99 | 2.5 |
| `hopper-medium-expert-v2` | 1.0 | 4.0 | 0.99 | 2.5 |
| `walker2d-random-v2` | 1.0 | 1.0 | 0.995 | 2.5 |
| `walker2d-medium-v2` | 1.5 | 1.0 | 0.99 | 2.5 |
| `walker2d-medium-replay-v2` | 1.5 | 1.5 | 0.99 | 2.5 |
| `walker2d-medium-expert-v2` | 1.0 | 0.8 | 0.99 | 2.5 |

注意：仓库现有的 `run_medium.sh` 中，`hopper-medium-v2` 的 `discount` 写的是 `0.99`，而论文表 5 为 `0.995`。严格复现时请将该行改为 `0.995`，或使用下面的显式命令。

### 3. 单个任务运行

以 `halfcheetah-medium-v2`、seed 0 为例：

```bash
python main.py \
  --env_id halfcheetah-medium-v2 \
  --seed 0 \
  --alpha 40.0 \
  --vae_weight 1.0 \
  --mask 1.0 \
  --discount 0.99 \
  --actor_lr 3e-4 \
  --critic_lr 3e-4 \
  --batch_size 256 \
  --tau 0.005 \
  --policy_noise 0.2 \
  --noise_clip 0.5 \
  --policy_freq 2 \
  --max_timesteps 1000000 \
  --eval_freq 5000 \
  --device cuda:0
```

同样方式替换 `--env_id` 和表中的超参数即可运行其他 Gym 任务。

### 4. 成组运行 Gym 实验

仓库提供了按任务组运行的脚本，每个脚本会遍历 `seed 0–4`：

```bash
bash run_random.sh serial
bash run_medium.sh serial
bash run_medium_replay.sh serial
bash run_expert.sh serial
```

也可以把 `serial` 换成 `parallel`。脚本内部的 GPU 编号并不统一：`run_random.sh` 使用 `cuda:1`，`run_medium.sh` 使用 `cuda:0`，`run_medium_replay.sh` 使用 `cuda:2`，`run_expert.sh` 使用 `cuda:3`。运行时按机器情况修改。

每个脚本中的参数对应：

- `run_random.sh`：3 个 random 任务；
- `run_medium.sh`：3 个 medium 任务；
- `run_medium_replay.sh`：3 个 medium-replay 任务；
- `run_expert.sh`：3 个 medium-expert 任务。

### 5. AntMaze 任务

论文表 4 中 AntMaze 的关键设置是：

- `--discount 0.995`
- `--critic_lr 1e-4`
- `--alpha` 从 `{2.5, 7.5, 20.0}` 中选；
- 优势阈值论文设为 `0`；当前实现没有单独的 CLI 参数。

代码当前的通用默认值并不等于论文 AntMaze 设置：

- `--discount` 默认 `0.99`，论文为 `0.995`；
- `--critic_lr` 默认 `3e-4`，论文为 `1e-4`；
- `--alpha` 默认 `2.5`；
- `--mask` 默认 `0.5`、`--vae_weight` 默认 `1.0`。论文表 5 没有单独列出 AntMaze 的逐任务 `w1/w2`，因此可以先用代码默认值。

建议显式运行，例如：

```bash
python main.py \
  --env_id antmaze-umaze-v2 \
  --seed 0 \
  --alpha 2.5 \
  --discount 0.995 \
  --critic_lr 1e-4 \
  --actor_lr 3e-4 \
  --vae_weight 1.0 \
  --mask 0.5 \
  --device cuda:0
```

`run_antmaze_default.sh` 遍历 6 个 AntMaze 任务，但它当前**没有覆盖** `discount=0.995` 和 `critic_lr=1e-4`，因此该脚本更接近“代码默认参数”运行，而不是论文 AntMaze 调参设置。严格复现时请复制脚本并显式加入上述参数，或直接使用命令行。

### 6. 计算最终指标

每次评估得到的 `d4rl_score` 会写入日志和 `.npy` 文件。论文中的最终结果可按如下方式计算：

1. 对每个 seed，取 `.npy` 中最后 10 个评估值；
2. 求这 10 个值的平均；
3. 对 5 个 seed 的结果求平均和标准误。

评估结果文件位于：

```text
result/<env_id>/<result_dir>/A2PR_<env_id>_<seed>.npy
```

## 5.5 节：消融实验

论文 5.5 节在 `halfcheetah-medium-v2` 上比较以下 4 个条件：

| 条件 | `--ablation` | 实现含义 |
|---|---|---|
| 完整 A2PR | `none` | 原始完整训练流程 |
| w/o EPBL | `wo_epbl` | 不训练 VAE，也不使用 VAE 生成动作；约束回退到数据集动作 |
| base VAE | `base_vae` | 保留 VAE，但用标准 VAE 目标重构所有动作，不按高优势动作筛选 |
| w/o AAPC | `wo_aapc` | 保留 VAE 训练，但去掉 Actor 中的自适应优势策略约束，`bc_loss = 0` |

`--ablation` 默认值是 `none`，所以不传该参数时仍是原始完整 A2PR。

### 1. 单个消融运行

统一使用 `halfcheetah-medium-v2` 的论文参数：

```bash
python main.py \
  --env_id halfcheetah-medium-v2 \
  --seed 0 \
  --alpha 40.0 \
  --vae_weight 1.0 \
  --mask 1.0 \
  --discount 0.99 \
  --ablation none \
  --device cuda:0
```

分别替换为：

```bash
--ablation wo_epbl
--ablation base_vae
--ablation wo_aapc
```

### 2. 运行完整 4 条件 × 5 seeds

```bash
bash run_ablation_halfcheetah.sh serial
```

或：

```bash
bash run_ablation_halfcheetah.sh parallel
```

脚本会运行 `none`、`wo_epbl`、`base_vae`、`wo_aapc`，每个条件使用 seeds `0–4`。标准输出日志保存在：

```text
logs_ablation/<variant>_s<seed>.log
```

### 3. 结果目录

- 完整 A2PR 的结果目录不额外加消融标记；
- 消融实验会在结果目录末尾追加：

```text
-ablation-wo_epbl
-ablation-base_vae
-ablation-wo_aapc
```

例如：

```text
result/halfcheetah-medium-v2/<timestamp>_A2PR_halfcheetah-medium-v2-seed0-vae_weight1.0-mask1.0-discount0.99-ablation-base_vae/
```

## 新增实验：VAE 采样稳定性与 Best-of-K

本实验只改变**策略约束中使用的 VAE 候选动作**的采样或选择方式；VAE 的训练损失仍保持原始随机采样设置，以隔离变量。

### 1. 采样模式

| 模式 | `--vae_sampling` | 含义 |
|---|---|---|
| Original | `original` | 原始单次随机采样 `z ~ q(z|s,a)` |
| Deterministic-mean | `det_mean` | 用后验均值 `μ` 解码，不再采样 |
| Deterministic-zero | `det_zero` | 用 `z=0` 解码，不再采样 |
| Best-of-K | `best_of_k` | 采样 K 个候选动作，按 Q 或优势选最优 |

Best-of-K 相关参数：

- `--vae_samples 5|10|20`，默认 `5`
- `--vae_select q|advantage`，默认 `q`

对于固定状态 `s`，有 `A(s,a)=Q(s,a)-V(s)`，而 `V(s)` 与候选动作无关。因此在同一个状态下，按 Q 选和按优势选得到的 argmax 相同；两者都支持，默认使用 `q`。

### 2. 单个运行

Original：

```bash
python main.py \
  --env_id halfcheetah-medium-v2 \
  --seed 0 \
  --alpha 40.0 \
  --vae_weight 1.0 \
  --mask 1.0 \
  --discount 0.99 \
  --vae_sampling original \
  --device cuda:0
```

Deterministic：

```bash
python main.py \
  --env_id halfcheetah-medium-v2 \
  --seed 0 \
  --alpha 40.0 \
  --vae_weight 1.0 \
  --mask 1.0 \
  --discount 0.99 \
  --vae_sampling det_mean \
  --device cuda:0
```

```bash
python main.py \
  --env_id halfcheetah-medium-v2 \
  --seed 0 \
  --alpha 40.0 \
  --vae_weight 1.0 \
  --mask 1.0 \
  --discount 0.99 \
  --vae_sampling det_zero \
  --device cuda:0
```

Best-of-K：

```bash
python main.py \
  --env_id halfcheetah-medium-v2 \
  --seed 0 \
  --alpha 40.0 \
  --vae_weight 1.0 \
  --mask 1.0 \
  --discount 0.99 \
  --vae_sampling best_of_k \
  --vae_samples 5 \
  --vae_select q \
  --device cuda:0
```

需要 K=10 或 K=20 时，修改 `--vae_samples` 即可。

### 3. 运行完整 6 条件 × 5 seeds

```bash
bash run_vae_sampling_halfcheetah.sh serial
```

或：

```bash
bash run_vae_sampling_halfcheetah.sh parallel
```

默认包含：

- `original`
- `det_mean`
- `det_zero`
- `best_of_k` K=5, select Q
- `best_of_k` K=10, select Q
- `best_of_k` K=20, select Q

每个条件使用 seeds `0–4`。日志保存在：

```text
logs_vae_sampling/<condition>_s<seed>.log
```

如果要验证 `--vae_select advantage`，可以单独运行：

```bash
python main.py \
  --env_id halfcheetah-medium-v2 \
  --seed 0 \
  --alpha 40.0 \
  --vae_weight 1.0 \
  --mask 1.0 \
  --discount 0.99 \
  --vae_sampling best_of_k \
  --vae_samples 5 \
  --vae_select advantage \
  --device cuda:0
```

### 4. 结果目录

非 `original` 模式会在结果目录追加采样标记：

```text
-vae_sampling-det_mean
-vae_sampling-det_zero
-vae_sampling-best_of_k-K5-select-q
-vae_sampling-best_of_k-K10-select-q
-vae_sampling-best_of_k-K20-select-q
```

## 结果保存与查看

训练结果默认保存在当前工作目录的 `result/` 下，目录结构为：

```text
result/
└── <env_id>/
    └── <MM-DD-HH:MM:SS>_A2PR_<env_id>-seed<seed>-vae_weight<w1>-mask<w2>-discount<gamma>[-ablation-<variant>][-vae_sampling-...]/
        ├── A2PR_<env_id>_<seed>.log
        ├── A2PR_<env_id>_<seed>.npy
        ├── config.txt
        ├── events.out.tfevents.*
        └── ckpt/
            └── A2PR_<env_id>_<seed>_<step>.pth
```

其中：

- `.log`：训练日志和每次评估的 `d4rl_score`；
- `.npy`：所有评估步的 `d4rl_score` 数组；
- `config.txt`：本次运行的完整命令行参数，包含 `ablation`、`vae_sampling` 等；
- `events.out.tfevents.*`：TensorBoard 事件文件；
- `ckpt/`：每 `500000` 步保存一次模型（默认 `--save_model_freq 500000`）。

查看 TensorBoard：

```bash
cd A2PR_REPLICATION/A2PR
tensorboard --logdir=result
```

只看 halfcheetah：

```bash
tensorboard --logdir=result/halfcheetah-medium-v2
```

## 当前版本的代码改动

- [A2PR.py](A2PR.py)：增加 `VAE.encode`、`A2PR.get_vae_action`，以及 `--ablation` 和 VAE 采样模式对应的训练分支。默认 `ablation=none`、`vae_sampling=original` 时保持原始训练路径。
- [utils/config.py](utils/config.py)：增加 `--ablation`、`--vae_sampling`、`--vae_samples`、`--vae_select`，并传入 `A2PR` 构造函数。
- [main.py](main.py)：将新参数用于结果目录标签；默认 `none/original` 时不改变原目录命名。
- [run_ablation_halfcheetah.sh](run_ablation_halfcheetah.sh)：5.5 摘要的 4 条件 × 5 seeds 脚本。
- [run_vae_sampling_halfcheetah.sh](run_vae_sampling_halfcheetah.sh)：新增 VAE 采样实验的 6 条件 × 5 seeds 脚本。

## 常见问题与注意事项

1. **`--gamma` 不是折扣因子。** 当前 `main.py` 没有把 `--gamma` 传入 A2PR，实际折扣因子应使用 `--discount`。
2. **`--mask` 是论文中的 `w2`，不是布尔掩码。** `--vae_weight` 才是 `w1`。`--alpha` 是策略损失中 `lambda` 的系数，不是学习率。
3. **`--normalize` 和 `--save_model` 使用了 `store_false`。** 二者默认都是 `True`；如果命令行传入这两个开关，反而会关闭该功能。标准复现时不要误传。
4. **`run_antmaze_default.sh` 不是论文 AntMaze 的完整调参脚本。** 它使用当前 CLI 默认值，未覆盖 `discount=0.995` 和 `critic_lr=1e-4`。
5. **`run_medium.sh` 的 hopper-medium-v2 参数与论文表 5 不一致。** 当前脚本写的是 `discount=0.99`，论文为 `0.995`。
6. **运行前确保 `A2PR.py` 存在。** 仅保留 `__pycache__/A2PR.cpython-39.pyc` 时，Python 无法在缺少源码的情况下正常导入 `A2PR` 模块。
7. **结果目录名包含时间戳冒号。** Linux 下正常；Windows 本地文件系统可能需要把 `%m-%d-%H:%M:%S` 改为不含冒号的格式。
8. **基线和 5.3 自定义数据集不在本仓库中。** 本仓库只训练 A2PR；Table 1 的基线数值取自原论文，5.3 的 Multiple Target Maze 和 99%/1% 混合数据也没有提供实现。
