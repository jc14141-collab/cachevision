# CacheVision

**Dependency-Aware Incremental Execution for Multi-Turn Visual Agents**（NYU Efficient AI Computing 课程期末项目，Jiaju Cen 和 Peifeng Yao）

多轮视觉对话的执行器。同一份结构化 plan 交给不同的执行方式，比较模型调用次数、耗时和结果一致性。

- 任务表与进度：[`docs/TASKS.md`](docs/TASKS.md)
- HPC 运行说明：[`docs/hpc_run_spec.md`](docs/hpc_run_spec.md)
- 已有结果：[`experiments/`](experiments/)。
  - A100（旧 3 模板任务集，A/B/C）：B 1.13×，C 1.64×，都与 A 100% 一致。
  - T4（5 模板任务集，7 种方法，2026-12-09）：D 1.99×，与 A 100% 一致；C 2.03× 但编辑轮次返回过期结果。详见 [`experiments/README.md`](experiments/README.md)。

| 方式 | 特征缓存 | 精确结果缓存 | 复用了什么 |
|---|---|---|---|
| A | 关 | 关 | 什么都不复用，每轮从头跑完整个 plan |
| B | 开 | 关 | 同一张图的 SAM2 图像编码结果和 GroundingDINO 骨干特征 |
| C | 开 | 开 | B，再加上输入完全相同的整次工具调用 |
| Coarse | 开 | 开 | C，图片编辑或换模型时整体清空缓存 |
| D | 开 | 按节点 | CacheVision：内容哈希 key、检测拆 raw/阈值、按框缓存 mask、依赖级联失效 |
| D-nosplit | 开 | 按节点 | 消融：D 去掉 raw/阈值拆分 |
| D-noperbox | 开 | 按节点 | 消融：D 去掉按框缓存 mask |

> 合并后的方法定义、最新结果和待办见 [`docs/HANDOFF.md`](docs/HANDOFF.md)。注意合并版的 B 还缓存 GroundingDINO 骨干特征；用 `--sam2-only-features` 复现旧版 B。

所有方式共用同一个 executor，只靠开关区分。所以它们的模型调用、计时、数据读取完全相同，差异只来自缓存策略。

## 目录

```
cachevision/
  plan.py       plan 格式（op 列表）、校验、读取 workload
  objects.py    op 之间传递的数据：ObjectSet（方框、分数、类别、mask）
  models.py     GroundingDINO、SAM2 的封装，以及不需要 GPU 的 mock 版本
  images.py     图片读取（COCO id → 数组），运行前全部预加载
  cache.py      缓存：key 生成、命中统计、内存占用
  executor.py   执行器，METHODS 里定义 A/B/C/Coarse/D 及消融的开关
  planner.py    LLM 规划器（Qwen2.5-3B，few-shot）；端到端实验暂未纳入结果
  metrics.py    计时（带 GPU 同步）、计数、与 A 结果的一致性比较
scripts/
  build_workload.py   从 COCO 标注生成多轮任务；也能生成假数据
  run_baselines.py    运行各方法（含容量/淘汰实验），输出 turns.csv 和 summary.json
  run_e2e.py          LLM 规划 + 执行的端到端实验
tests/
  test_baselines.py   用 mock 模型检查调用次数和结果一致性
workloads/
  synthetic.json      12 个假会话，用于测试
  pilot.json          30 个 COCO 会话（seed 0），A100 上的 baseline 就是用它跑的
hpc/                  NYU HPC 的环境配置脚本和 Slurm 作业脚本
notebooks/
  01_visual_basics.ipynb    入门教程：检测、分割、计时、缓存（输出已清空）
  02_run_baselines.ipynb    在 Colab 上运行 baseline
  03_run_all_methods_colab.ipynb  在 Colab 上跑全部方法、检查一致性、容量实验（结果自动存到 Drive）
experiments/          已完成实验的 summary.json、turns.csv 和日志（新的运行默认写到 results/，不纳入版本管理）
docs/                 任务表、HPC 运行说明、原理讲解页面
```

## Plan 格式

每一轮都是一个**完整的** plan，描述“从头算出这一轮答案”需要哪些步骤。plan 从不写“复用上一轮”。哪些能复用，由 executor 决定。这样 A 可以直接执行 plan，四种方式也能收到完全相同的输入。

```json
{"ops": [
  {"id": "det", "op": "detect", "image": "coco:39769", "categories": ["person", "dog"],
   "box_threshold": 0.35, "text_threshold": 0.25},
  {"id": "seg", "op": "segment", "image": "coco:39769", "inputs": ["det"]},
  {"id": "sel_main", "op": "select", "labels": ["person"], "inputs": ["seg"]},
  {"id": "top", "op": "top_k", "k": 2, "by": "x_min", "order": "asc", "inputs": ["sel_main"]},
  {"id": "sel_extra", "op": "select", "labels": ["dog"], "inputs": ["seg"]},
  {"id": "all", "op": "union", "inputs": ["top", "sel_extra"]}
 ],
 "output": "all"}
```

一共 6 种 op：
- `detect`：GroundingDINO 检测
- `segment`：SAM2 分割
- `select`：按类别筛选
- `top_k`：按 `score`、`x_min` 或 `area` 取前 k 个
- `union`：合并多组对象
- `count`：计数

## 任务模板（`build_workload.py`）

每张图生成一个 4 轮会话，三种模板轮流使用：

| 模板 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 |
|---|---|---|---|---|
| filter | 分割所有 c1 | 只留最左边 2 个 c1 | 加上 c2 | 计数 |
| threshold | 分割所有 c1 | 阈值 0.35 → 0.25 | 加上 c2 | 只留分数最高的 3 个 |
| switch | 分割所有 c1 | 加上 c2 | 另一张图做同样的事 | 回到第一张图，留最左 2 个 c1 和所有 c2 |

选图条件：
- 没有 crowd 标注；
- 至少 2 个类别；
- 有一个类别至少 3 个实例（只统计面积 ≥ 32×32 的物体）；
- 总物体数在 3 到 15 之间。

c1 取实例最多的类别，c2 取第二多的类别。图片按随机种子打乱，前一半归开发集（dev），后一半归测试集（test）。

## 本地运行（不需要 GPU）

```bash
pip install numpy pillow
python tests/test_baselines.py
python scripts/build_workload.py --synthetic 12 --out workloads/synthetic.json
python scripts/run_baselines.py --workload workloads/synthetic.json --mock
```

`--mock` 使用假模型，按固定比例模拟耗时（检测 30 ms、编码 50 ms、每个框解码 2 ms）。加上 `--mock-latency 0` 就只数调用次数，几秒钟就能跑完。

## 在 NYU HPC 上运行真实模型

课程环境：账号 `csci_ga_3033-2026fa`，GPU 分区 `c12m85-a100-1`（1 张 A100 40GB）。

Python 环境是装在 scratch 上的 Miniforge（`/scratch/$USER/cachevision/miniforge3`，环境名 `cv`，Python 3.11）。学校推荐的 Apptainer + overlay 方式在这个集群上跑不通：计算节点不允许我们的账号用 `--fakeroot`，也不能用 FUSE 挂载镜像。PyTorch 的安装包自带 CUDA 运行库，所以只需要节点上的 NVIDIA 驱动。

| 文件 | 作用 |
|---|---|
| `env.sh` | 路径、账号、分区，以及辅助函数 `in_env`（激活环境后在代码目录里执行命令） |
| `setup.sh` | 一次性配置：安装 Miniforge，再调用下面两个脚本 |
| `setup_inside.sh` | 安装 PyTorch、transformers、SAM2 |
| `prepare_data.sh` | 下载 COCO 标注，生成 pilot 任务集，预下载图片和模型，跑 mock 自检 |
| `run_baselines.sbatch` | GPU 作业，跑 A/B/C |

步骤：

```bash
# 1. 获取代码，放到 /scratch/$USER/cachevision/code
#    方式一：git clone（私有仓库需要 GitHub 登录或 token）
git clone https://github.com/jc14141-collab/cachevision.git /scratch/$USER/cachevision/code && cd /scratch/$USER/cachevision/code
#    方式二：在 Jupyter 里上传 zip 到 home 目录后解压
# mkdir -p /scratch/$USER/cachevision && cd /scratch/$USER/cachevision && unzip -o ~/cachevision_code.zip && cd code

# 2. 一次性配置（CPU 节点，20-40 分钟）
sbatch --account=csci_ga_3033-2026fa --partition=n2c48m24 --cpus-per-task=4 --mem=16GB --time=02:00:00 --job-name=cv-setup --output=logs/setup_%j.out --wrap="bash hpc/setup.sh"

# 3. 提交 GPU 作业
sbatch --export=ALL,LIMIT=3 hpc/run_baselines.sbatch   # 先跑 3 个会话
sbatch hpc/run_baselines.sbatch                        # 完整 pilot
```

交互式 GPU 调试（在 Jupyter/OnDemand 终端里，srun 会挤进 Jupyter 自己的作业而卡住，所以要先去掉继承的 Slurm 变量）：

```bash
env -u SLURM_JOB_ID -u SLURM_JOBID srun --account=csci_ga_3033-2026fa --partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=8 --mem=32GB --time=01:00:00 --pty bash
source hpc/env.sh && in_env python scripts/run_baselines.py --workload workloads/pilot.json --limit 1 --coco-dir $COCO_DIR
```

结果写到 `/scratch/$USER/cachevision/results/<tag>_<jobid>/`，日志在 `logs/`。每人有 300 GPU 小时，一次完整 pilot 预计远小于 1 小时。

## 手动安装（Colab 或其他机器）

在 Colab 上，可以直接打开 `notebooks/02_run_baselines.ipynb` 按顺序执行。手动运行的命令如下：

```bash
pip install -r requirements.txt
SAM2_BUILD_CUDA=0 pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"

# COCO 标注约 250 MB；图片按需逐张下载到 data/coco/val2017/
mkdir -p data/coco && cd data/coco
wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q annotations_trainval2017.zip
cd ../..

python scripts/build_workload.py --ann data/coco/annotations/instances_val2017.json --n-images 30 --out workloads/pilot.json
python scripts/run_baselines.py --workload workloads/pilot.json --limit 3   # 先跑 3 个会话试一下
python scripts/run_baselines.py --workload workloads/pilot.json             # 完整 pilot
```

常用参数：
- `--methods A,B` 只跑部分方式（A 总是先跑，它是参考答案）
- `--split dev|test` 只跑某个划分
- `--share-cache` 让缓存跨会话保留（默认每个会话开始时清空）
- `--gdino IDEA-Research/grounding-dino-tiny` 和 `--sam facebook/sam2.1-hiera-small` 换小模型
- `--gdino-revision <commit>` 固定模型版本

## 输出

`results/<workload>_<real|mock>/turns.csv` 每一行对应一个（方式, 会话, 轮次），包含：

- **调用次数**：`detect_calls`、`sam_encode_calls`、`sam_decode_calls`、`sam_decode_boxes`，以及缓存命中 `detect_hits`、`sam_feature_hits`、`segment_hits`
- **耗时（毫秒，GPU 已同步）**：`detect_ms`、`sam_encode_ms`、`sam_feature_load_ms`、`sam_decode_ms`、`cpu_ops_ms`、`turn_total_ms`
- **内存**：每个缓存当前占用的字节数，以及 `peak_gpu_mem_mb`
- **与 A 的一致性**：`agree_same_count`、`agree_mean_iou`、`agree_min_iou`、`agree_label_match`

`summary.json` 是按方式和轮次类型汇总的结果，运行结束时也会在终端打印一张表。

## 测量约定

- 计时前先预热模型（`--warmup 2`），并且所有图片预先读入内存，所以这里测的是“模型热、缓存冷”的情况。冷启动要单独测。
- 默认每个会话开始时清空缓存，因为缓存只应在同一段对话内复用。
- 缓存没有容量上限，并记录占用的字节数。容量限制和淘汰策略属于选做部分。

## 已知注意点

- **C 的检测缓存 key 包含整个类别列表和阈值。** 所以“加类别”和“改阈值”都会未命中，这正是 D 要改进的地方。
- **C 的分割缓存 key 是整组方框。** 只要方框有任何变化，就整组重新解码。
- **同一个 key 下，B、C 和 A 的结果应该逐位相同。** 如果真实模型上 `identical` 不是 100%，最可能的原因是 GPU 运算有微小的不确定性。先看 `agree_min_iou` 是否接近 1。
- **COCO 类别名不一定是好的提示词**，例如 `dining table`、`sports ball`。请在开发集上检查检测效果。
