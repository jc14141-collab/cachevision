# CacheVision baseline 运行说明（HPC）

记录现在在 NYU HPC（Torch）上要跑的东西：脚本、环境、资源需求、输入输出，以及当前卡住的原因。

## 1. 要跑什么

在 30 个 COCO 会话（每个会话 4 轮，共 120 轮）上，依次跑三种执行方式，对比耗时和结果：

| 方法 | 含义 |
|---|---|
| A | 每一轮全部重算（参照组） |
| B | 缓存 SAM2 的图像特征 |
| C | B，再加上缓存完全相同的检测和分割调用结果 |

每一轮的流程：GroundingDINO 检测 → SAM2 分割 → 筛选 / 计数。

正确性要求：B、C 每一轮的输出都要和 A 一致（mask IoU = 1.0）。

## 2. 提交命令

在 `/scratch/jc14141/cachevision/code` 目录下提交：

```bash
sbatch --export=ALL,TAG=pilot hpc/run_baselines.sbatch              # 完整的 30 个会话
sbatch --export=ALL,LIMIT=1,TAG=smoke hpc/run_baselines.sbatch      # 冒烟测试：只跑 1 个会话
```

可以通过环境变量调整：`WORKLOAD`（默认 `workloads/pilot.json`）、`METHODS`（默认 `A,B,C`）、`LIMIT`（默认 0，表示全部）、`TAG`。

## 3. Slurm 资源申请（`hpc/run_baselines.sbatch`）

```
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
```

各项资源的实际需求：

| 资源 | 需求 | 依据 |
|---|---|---|
| GPU | 1 张，显存 ≥ 16 GB | GroundingDINO-base + SAM2.1-large 推理，batch=1 |
| CPU | 4 个就够 | 单进程运行；CPU 部分（筛选、IoU 比较）总共约 30 ms |
| 内存 | 32 GB | 模型权重约 2 GB，加上 30 张图片和 A 的参考输出（bit-pack 压缩后存储） |
| 时间 | A100 上约 2 分钟 | 任务 67602：三种方法的推理合计约 69 s（A 27.4 s、B 24.3 s、C 16.9 s），另加模型加载 |
| 网络 | 不需要 | 已设置 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`，所有文件都已预先下载 |

## 4. 运行环境

- 普通的 Miniforge，装在 scratch 上：`/scratch/jc14141/cachevision/miniforge3`，conda 环境名为 `cv`。
  - 之前试过 Apptainer + ext3 overlay 的方案，但在这个集群上失败了：没有 fakeroot 映射，也不能用 FUSE 挂载。所以改用 Miniforge。
- 不需要加载任何 `module`。PyTorch wheel 自带 CUDA 运行时，只需要节点上有 NVIDIA 驱动。
- 由 `hpc/setup.sh` 安装（CPU 任务 63611，在 `n2c48m24` 分区上，已成功完成）。

| 包 | 版本 / 来源 |
|---|---|
| Python | 3.11 |
| torch / torchvision | 2.14.1+cu126（安装源：download.pytorch.org/whl/cu126） |
| transformers | 5.27.0 |
| sam2 | 从 GitHub 的 facebookresearch/sam2 安装，设置了 `SAM2_BUILD_CUDA=0` 和 `--no-build-isolation` |
| 其他 | numpy、pillow、accelerate、pandas、huggingface_hub、ipykernel |

## 5. 模型和数据

| 内容 | 位置 |
|---|---|
| GroundingDINO：`IDEA-Research/grounding-dino-base` | `$HF_HOME = /scratch/jc14141/cachevision/hf_cache` |
| SAM2：`facebook/sam2.1-hiera-large` | 同上 |
| COCO val2017 标注和 30 张图片 | `/scratch/jc14141/cachevision/data/coco` |
| 任务集 | `code/workloads/pilot.json`（seed 0，box 阈值 0.35 / 0.25，text 阈值 0.25） |

## 6. 输出

- 日志：`code/logs/cachevision-baselines_<任务号>.out`
- 结果：`/scratch/jc14141/cachevision/results/<TAG>_<任务号>/`
  - `summary.json`：每种方法的调用次数、各阶段耗时、缓存大小、和 A 的一致率
  - `turns.csv`：每一轮的明细
  - 一份任务集的副本

## 7. 已有结果（A100，任务 67602）

| 方法 | 检测调用 | 编码调用 | 总耗时 | 加速比 | 与 A 一致 |
|---|---|---|---|---|---|
| A | 120 | 115 | 26.8 s | 1.00× | — |
| B | 120 | 40 | 23.7 s | 1.13× | 100% |
| C | 80 | 40 | 16.4 s | 1.64× | 100% |

原始输出见 `experiments/baseline/a100_job67602/`。

## 8. 当前卡住的原因

GPU 节点开机失败，任务一直跑不起来：

- 提交后，Slurm 分配了节点，任务在 CF（节点配置中）状态停留 10 分钟。之后任务被记录为 **`NODE_FAIL`**，节点变成 `IDLE+CLOUD+POWERING_DOWN`，任务被重新排队（原因 `BeginTime`），换一台节点再试，如此反复。
- 只运行 `hostname; nvidia-smi` 的空任务也一样失败，两个账号都试过：
  - 67563（`ece_gy_6123-2026fa`，节点 b-19-20）
  - 67564（`csci_ga_3033-2026fa`，节点 b-19-130）
  - 两个任务都是 2026-12-08 23:38 提交，23:48 记录为 NODE_FAIL。
- 更早的失败：67535（b-19-191）、67536（b-19-32）、63694、63745（c24m170-a100-2 分区的 b-20-* 节点）。
- 对比：2026-12-08 02:00，同一个分区的任务 64799 冷启动约 3 分钟就成功了。
- 已排除的原因：代码、Python 环境、资源申请大小、账号、提交方式。节点开机发生在任务执行之前，空任务也会失败。

需要 HPC 检查 `c12m85-a100-1` 分区云节点的开机过程：新开机的节点一直没有向 slurmctld 报到。

## 9. 在 Jupyter 终端里提交任务：一定要用 `hpc/submit.sh`

OnDemand 的 Jupyter 会话本身也是一个 Slurm 作业，它的终端里带着 `SLURM_GET_USER_ENV=1` 和 `SLURM_EXPORT_ENV=NONE`。直接用 `sbatch --export=ALL` 提交，这两个变量会被带进新任务。计算节点看到它们，就会在启动任务前先加载一遍用户的登录环境；刚开机的 GPU 节点经常在这一步失败，Slurm 报 `user env retrieval failed requeued held`，任务在 CF 和 PD 之间来回切换，始终进不了 R（任务 72007、72022、72154–72156、72168–72170 都是这样）。

解决办法：提交时去掉这两个变量。`hpc/submit.sh` 已经做好了，用法和 `sbatch` 完全一样：

```bash
bash hpc/submit.sh --account=csci_ga_3033-2026fa --partition=c12m85-a100-1 --gres=gpu:1 \
  --cpus-per-task=4 --mem=32G --time=00:30:00 hpc/run_baselines.sbatch
```

最终实验一条命令提交：`bash hpc/submit_final.sh`（3 次重复的主实验，加上一个容量实验任务）。
