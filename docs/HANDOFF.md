# CacheVision 交接文档

最后更新：2026-12-09 凌晨（D 已在 T4 上验证通过，容量实验完成）。这份文档写给新的对话或合作者，读完它和代码就能接着做，不需要翻之前的聊天记录。

- 项目：**CacheVision: Dependency-Aware Incremental Execution for Multi-Turn Visual Agents**
- 课程：NYU Efficient AI Computing 期末项目。Slurm 账号 `csci_ga_3033-2026fa`。
- 成员：Peifeng Yao（Py，NetID `py2330`）、Jiaju Cen（JC，NetID `jc14141`）。按 proposal 有分工，但实际上两人都要能做全部工作。
- 时间：期末周，时间很紧。

---

## 0. 一句话现状

> **2026-12-09 更新**：合并代码已推到 `method-d` 分支。D 在 Colab T4 上跑完 7 种方法（`experiments/colab_t4_20261209/main`），D、Coarse、两个消融都与 A 100% 一致（最小 IoU 1.0），fp32 解码修复有效；B/C 只在编辑轮次及之后过期。容量/淘汰实验 13 组全部完成（见 `experiments/README.md`）。修了分层缓存 bug（get 时被提升的条目又被降级，返回 CPU 张量）。LLM 端到端暂不做。下面第 0 节其余内容是 12-08 的旧状态。


- **GitHub 仓库**（https://github.com/jc14141-collab/cachevision ，1 个 commit `ceacc7d`，作者 Jiaju，2026-12-08 19:24）只有 **A/B/C 三种 baseline**。在 HPC A100 上已经跑完（任务 67602）：B 1.13×，C 1.64×，两者都和 A 100% 一致。
- **方法 D（CacheVision 本体）、Coarse 对照组、两个消融、LLM 规划器、容量和淘汰实验**都写在 Py 合并后的代码里（`cachevision_merged.zip`）。**这些代码还没推到 GitHub。**
- D 只在 Colab T4 上跑过一次 30 会话的 pilot。那次发现 D 在 2 个阈值轮次上和 A 不完全一致，原因是 SAM2 的 fp16 解码。已经改成 fp32 解码，**改完之后还没重跑**。D 在 A100 上一次都没跑过。

**最优先要做的三件事：**
1. 把合并代码推到 GitHub（第 8 节有步骤）。
2. 用新代码在 A100（或 Colab）上跑 `A,B,C,Coarse,D,D-nosplit,D-noperbox`，确认 D 和 A 100% 一致。
3. 跑容量实验和 LLM 端到端实验，然后正式实验（100 张图），写报告。

---

## 1. 系统做什么

多轮视觉对话。用户每说一轮话，LLM 规划器就生成一个结构化 plan，执行器调用 GroundingDINO（检测）和 SAM2（分割）执行它。相邻几轮的 plan 大部分相同，问题是哪些结果可以复用。

```
用户指令 ──LLM planner──▶ plan(JSON, op 列表) ──executor──▶ GroundingDINO 检测 → SAM2 分割 → select/top_k/union/count
```

**plan 格式**：每轮都是一份完整的 plan，描述从头算出这一轮答案需要哪些步骤，plan 里从不写“复用上一轮”。复用与否完全由 executor 决定，所以所有方法收到的输入完全相同。

一共 6 种 op：`detect`、`segment`、`select`、`top_k`（按 score/x_min/area）、`union`、`count`。示例见仓库 README。

**检测语义**：所有方法都把多个类别拼成一个联合提示词交给 GroundingDINO。试过按类别拆开分别检测，结果大约慢 2 倍，还漏检了一个物体，所以放弃了。

---

## 2. 方法定义（以合并代码为准）

| 方法 | 含义 | 在合并代码里的开关 |
|---|---|---|
| **A** | 完全重算，作为参考答案 | 全关 |
| **B** | 图像特征缓存：SAM2 图像编码 + GroundingDINO 图像骨干特征，key 是图片引用 | `feature_cache`, `gdino_feature_cache` |
| **C** | B + 精确调用缓存：输入完全相同时复用整次 detect/segment 的结果 | + `exact_cache` |
| **Coarse** | C + 粗粒度失效：图片被编辑或检测模型被替换时，整个缓存全部清空 | + `coarse` |
| **D** | CacheVision：用内容哈希作 key，把检测拆成 raw 和 post（阈值）两步，mask 按单个框缓存，DepIndex 级联失效 | `graph`（加 `split_post`、`per_box`） |
| D-nosplit | 消融：D 去掉 raw/post 拆分 | `split_post=False` |
| D-noperbox | 消融：D 去掉按框缓存 mask | `per_box=False` |

⚠️ **B 的定义和 GitHub 版不同**：GitHub 版的 B 只缓存 SAM2 特征。合并版的 B 还缓存 GroundingDINO 骨干特征。要复现 GitHub 版的 B，加 `--sam2-only-features`。在报告里写清楚用的是哪一版。

**D 的缓存节点和依赖链**（`executor.py`）：
```
gdino_backbone(content_hash, det_version)
   └─▶ gdino_raw(backbone, categories)          # 阈值过滤前的全部候选框和分数
          └─▶ gdino_post(raw, box_thr, text_thr) # 只做阈值过滤，CPU 上约 1 ms
sam2_features(content_hash, seg_version)
   └─▶ mask(feature_key, box)                   # 每个框单独一个 mask 节点
```
- 图片被原地编辑后，内容哈希改变，旧 key 不再命中。同时 `DepIndex.invalidate(root)` 沿依赖关系删除所有下游节点。
- 换检测模型（`set_detector`）后，只有 GDINO 那条链失效，SAM2 的特征和 mask 保留。这是 D 相对 Coarse 的优势。

### 贡献点（用 ①–④ 编号，避免和方法 C 混淆）
- **① 正确性**：图片被原地编辑后，B/C 用旧的 key 返回过期结果（stale），D 不会。
- **② 失效粒度**：换模型时，D 只让受影响的那条链失效；Coarse 清空全部缓存（model_change 轮次：D 499 ms，Coarse 712 ms）。
- **③ 参数复用**：改阈值时，D 只重新做阈值过滤，C 要重新检测（threshold 轮次：D 51 ms，C 415 ms）。
- **④ 按代价淘汰**：缓存容量受限时，GreedyDual-Size（按重算代价）对比 LRU，另外支持 GPU→CPU 分层。这是老师建议的方向。

老师对 proposal 的反馈原话大意：要强调 selective invalidation 相对现有特征缓存和结果缓存的技术新意；时间允许的话，探索按代价淘汰缓存。

注意：GitHub 上的 `docs/TASKS.md` 里还规划了一个对照组 **C-fine**（粒度和 D 一样细，但只做精确匹配）。合并代码没有实现 C-fine，用的是 **Coarse** 和两个消融来做对照。要不要补 C-fine，两人商量决定。

---

## 3. 已有实验结果

### 3.1 A100，GitHub 版代码（任务 67602，`experiments/baseline/a100_job67602/`）
30 个会话 × 4 轮，模板是 filter/threshold/switch，模型是 GDINO-base + SAM2.1-large。

| 方法 | 检测调用 | 编码调用 | 解码框数 | 总耗时 | 加速比 | 与 A 一致 |
|---|---|---|---|---|---|---|
| A | 120 | 115 | 621 | 26.8 s | 1.00× | — |
| B | 120 | 40 | 621 | 23.7 s | 1.13× | 100% |
| C | 80 | 40 | 392 | 16.4 s | 1.64× | 100% |

每轮平均耗时（ms）：threshold 轮次 A 224，B 197，C 196。filter/count/switch_back 三类，C 几乎为 0。add_category 和 switch_image 三种方法都要 190–225。
A100 上 GDINO 检测占总时间约 78%（20.8 s / 26.8 s）。

### 3.2 Colab L4，GitHub 版代码（`experiments/baseline/l4_colab/`）
A 53.6 s，B 1.12×，C 1.61×，全部 100% 一致。调用次数和 A100 相同。

### 3.3 Colab T4，合并版代码，7 种方法（30 个会话，5 种模板：filter/threshold/switch/edit/model）
**这次运行用的是 fp16 解码，也就是 fp32 修复之前的代码。**

| 方法 | 总耗时 | 与 A 一致 | 检测调用 | 说明 |
|---|---|---|---|---|
| A | 97.9 s | 100% | 120 | |
| B | 62.9 s | 90% | 120 | 编辑轮次 100% 过期 |
| C | 49.8 s | 90% | 84 | 编辑轮次返回过期结果，所以显得快 |
| Coarse | 56.8 s | 100% | 90 | |
| D | 51.2 s | 98.3% | 78 | 2 个阈值轮次 IoU 0.9986 和 0.9989（fp16 造成，已修） |
| D-nosplit | 55.5 s | 98.3% | 90 | |
| D-noperbox | 51.1 s | 100% | 78 | |

每轮平均耗时（ms）：

| 轮次类型 | A | B | C | Coarse | D |
|---|---|---|---|---|---|
| threshold | 752 | 412 | 415 | 418 | **51** |
| model_change | 692 | 490 | 493 | 712 | **499** |
| edit_image | 851 | 379（过期） | 0（过期） | 882 | 884 |
| add_category | 844 | 392 | 396 | 398 | 399 |
| initial / switch_image | 805 / 833 | 822 / 845 | ≈ | ≈ | ≈ |
| filter / count / switch_back | ~840 | ~380 | ~1 | ~1 | ~1 |

**怎么解读（报告和答辩都用这个口径）：**
- D 比 C 稍慢（51.2 s 对 49.8 s），这是正常的。C 快的那部分来自直接返回过期结果。在所有**结果正确**的方法里，D 最快。
- add_category 轮次上 D 和 B/C 一样，因为 B 已经缓存了 GDINO 骨干特征。而 GDINO 的大部分时间花在文字编码、跨模态融合和解码头上，骨干特征只占 GDINO 时间的约 17%。所以“加类别”这一类，D 没有额外收益。
- 关于 fp16 的问题：D 按框单独解码，A 整批解码。fp16 autocast 下 mask 结果会受同一批里有哪些框影响，所以出现了微小差异。修复方法是 SAM2 解码改用 fp32（见第 6 节）。**没有放宽一致性的容差**，因为 B 有一个真正过期的轮次（s018），它的 IoU 是 0.9984，和 fp16 造成的误差差不多大，一放宽就会把它也算成一致。

### 3.4 冒烟测试和 GDINO 耗时拆分（Colab）
- T4 fp32，GDINO-tiny：SAM2 编码器占 62%，GDINO 占 37%。GDINO 骨干只占 GDINO 时间的 17%。
- L4/T4 用 bf16/fp16，GDINO-base：GDINO 约占 78%，SAM2 编码约占 19%。
- 结论：只缓存骨干特征，对“加类别”帮助有限。D 的主要收益来自阈值复用、失效粒度和正确性。

### 3.5 已知数据问题
- 4 个会话第一轮检测到 0 个物体，还有不少会话只检测到 1–2 个。可能原因：COCO 类别名当提示词效果差（比如 `dining table`、`sports ball`），或者阈值 0.35 偏高。还没处理。
- 结果里的检测器版本显示 `@unknown`。正式实验要用 `--gdino-revision <commit>` 固定版本。

---

## 4. 代码结构（合并版）

```
cachevision/
  plan.py       plan 格式、校验、读取 workload；Turn 有 events 字段（edit_image / set_detector）
  objects.py    ObjectSet（方框、分数、类别、mask）
  models.py     GroundingDINODetector: backbone(image) / raw(image, cats, bb) / post(raw, bt, tt)
                  detect() = post(raw(...))；通过 patch conv_encoder.forward 注入缓存的骨干特征
                SAM2Segmenter: encode / decode（decode 用 fp32，保证结果和同批有哪些框无关）
                MockDetector / MockSegmenter：特征约 8 MB / 10 MB，输出随图片内容变化，所以能检测出过期结果
  images.py     COCO_URL 用 http（https 的证书和域名不匹配）；download 带退避重试
                ImageStore：edit(ref, kind)（亮度调整或翻转，原地修改）、reset()、content_hash(ref)（按版本号缓存）
  cache.py      Cache：GPU/CPU 两层、容量预算、lru 或 cost（GreedyDual-Size）淘汰、分层降级和升级、tags、transfer_ms
                DepIndex.invalidate(root)：沿依赖关系级联删除；make_key、nbytes、move
  executor.py   ExecConfig 开关、METHODS 表、Executor.run_turn / on_image_edit / set_detector
  metrics.py    计时（GPU 同步）；阶段包括 detect_backbone、detect_post、hash、tier_transfer；与 A 的一致性比较
  planner.py    LLMPlanner（默认 Qwen/Qwen2.5-3B-Instruct，few-shot 示例取自 dev 会话，输出非法时重试 1 次）
                OraclePlanner、canonical()、describe_context()
scripts/
  build_workload.py   模板：filter, threshold, switch, edit（默认这 4 个），再加 model；用 --templates 选
  run_baselines.py    主实验脚本，见第 5 节
  run_e2e.py          LLM 端到端：plan_valid、plan_exact、task_ok、plan_ms、e2e_ms
  prefetch.py         预先下载图片和模型
tests/test_baselines.py   用 mock 模型跑全部方法和模板：精确调用次数、过期检查、D 的阈值轮次不调用检测器、淘汰策略。全部通过
hpc/                  env.sh、setup.sh、setup_inside.sh、prepare_data.sh、run_baselines.sbatch（默认方法 A,B,C,Coarse,D，8 CPU，64 GB，2 小时）
notebooks/03_run_all_methods_colab.ipynb   Colab 全流程（v3.1）
```

---

## 5. 怎么跑

### 本地或 CPU 自检（不需要 GPU）
```bash
pip install numpy pillow
python tests/test_baselines.py
python scripts/build_workload.py --synthetic 12 --out workloads/synthetic.json
python scripts/run_baselines.py --workload workloads/synthetic.json --mock --mock-latency 0 \
  --methods A,B,C,Coarse,D,D-nosplit,D-noperbox
```

### 生成真实任务集
```bash
# 标注：http://images.cocodataset.org/annotations/annotations_trainval2017.zip
# Colab 上下载会遇到 503 Slow Down，可以在浏览器里下载后上传
python scripts/build_workload.py --ann data/coco/annotations/instances_val2017.json \
  --n-images 30 --templates filter,threshold,switch,edit,model --out workloads/pilot5.json
# 正式实验：--n-images 100 --out workloads/main.json（按 seed 固定划分 dev/test，最终只报 test）
```
注意：GitHub 上的 `workloads/pilot.json` 是老的 3 模板版本，没有 edit 和 model 两类轮次，跑不出贡献 ① 和 ②。

### 主实验
```bash
python scripts/run_baselines.py --workload workloads/pilot5.json --coco-dir data/coco \
  --methods A,B,C,Coarse,D,D-nosplit,D-noperbox --gdino-revision <commit>
```
常用参数：`--limit N`、`--split dev|test`、`--share-cache`、`--gdino` / `--gdino-alt`（model 模板会切换到这个模型，默认 grounding-dino-tiny）、`--sam`、`--sam2-only-features`、`--warmup 2`、`--out`。

### 容量和淘汰实验（贡献 ④）
```bash
for B in 40 80 160; do for E in lru cost; do
  python scripts/run_baselines.py --workload workloads/pilot5.json --methods A,D --share-cache \
    --interleave 6 --feature-budget-mb $B --eviction $E --out results/cap_${B}_${E}
done; done
# 分层：--feature-budget-mb 40 --cpu-budget-mb 400 --eviction cost --tiered
```

### LLM 端到端
```bash
python scripts/run_e2e.py --workload workloads/pilot5.json --methods C,D \
  --llm Qwen/Qwen2.5-3B-Instruct --split test
```

### 输出
- `turns.csv`：每个（方法、会话、轮次）一行，包括调用次数、命中次数、各阶段耗时、缓存字节数、与 A 的一致性（`agree_*`、`stale`）。
- `summary.json`：按方法和轮次类型汇总。终端会打印汇总表，以及按轮次类型统计的过期比例。

---

## 6. 关键修复（新代码里都已包含，别改回去）

1. **SAM2 解码用 fp32**（`models.py` 里的 `SAM2Segmenter.decode`）：
   ```python
   p = self.predictor; feats = p._features
   p._features = {"image_embed": feats["image_embed"].float(),
                  "high_res_feats": [f.float() for f in feats["high_res_feats"]]}
   try:
       with torch.inference_mode():
           masks, _, _ = p.predict(box=boxes, multimask_output=False)
   finally:
       p._features = feats
   ```
2. **COCO 图片只用 http**。https 的证书和域名不匹配，会报 SSL 错误。
3. **Colab 上 COCO 服务器会限速，返回 503**。下载有重试，标注文件建议在浏览器下载后上传。
4. **notebook 里改文件要先读后写**。之前 `open(p,"w").write(open(p).read()...)` 把 images.py 清空了，导致 ImportError。
5. **GDINO 骨干注入要 patch `conv_encoder.forward`**。用包装类会破坏属性访问，报 `position_embedding` 缺失。

---

## 7. 运行平台

### NYU HPC（burst 集群，只能通过 OOD 访问）
- 入口：https://ood.burst.hpc.nyu.edu/ ，校外要连 NYU VPN。
- 分区：`interactive`（2 核，1.7 GB，没有 GPU，只适合编辑）、`n2c48m24`（CPU）、`c12m85-a100-1`（1 张 A100 40GB）、`c24m170-a100-2`。每人 300 GPU 小时，每个会话最长约 4 小时。
- **OOD 返回 403 Forbidden**（2026-12-08 遇到过）：不是 VPN 的问题，是个人的 PUN 配置坏了。打开 `https://ood.burst.hpc.nyu.edu/nginx/stop?redir=/pun/sys/dashboard`，等几秒就会恢复。
- **在 Jupyter 终端里直接 srun 会卡住**，要先去掉继承的 Slurm 变量：`env -u SLURM_JOB_ID -u SLURM_JOBID srun ...`
- **Apptainer/Singularity 不能用**：没有 fakeroot，FUSE 挂载失败，镜像会被解压到很小的 /tmp。改用直接装在 scratch 上的 Miniforge。
- **GPU 节点开机失败（NODE_FAIL）**：Jiaju 那边多次遇到，节点在 CF 状态等 10 分钟后失败。细节见 `docs/hpc_run_spec.md` 第 8 节。备选方案：Colab，或者把任务挂在队列里让 Slurm 自动重试。

**两人的环境状态：**
- **Jiaju**：`/scratch/jc14141/cachevision/` 下环境齐全，包括 miniforge3（cv）、hf_cache、data/coco、code，GitHub 版代码已经在 A100 上跑通。torch 2.14.1+cu126，transformers 5.27.0。**最快的办法是在 Jiaju 的账号上直接用合并代码跑。**
- **Py**：`/scratch/py2330/miniforge3` 里有 `cv` 环境（Python 3.11），但 **torch 还没装**（`/scratch/py2330/.pip-cache` 里有约 835 MB 没下完的包）。`/scratch/py2330/cachevision/` 下有 `env.sh` 和 `install_resume.sh`。继续安装的方法：开一个 A100 的 Jupyter 会话（`c12m85-a100-1`，3 小时），在终端里运行
  ```bash
  cd /scratch/$USER/cachevision && nohup bash install_resume.sh > install_resume.log 2>&1 &
  tail -f install_resume.log      # 看到 ALL_DONE 就装好了
  ```
  这个脚本会装 torch/torchvision（cu126）、transformers>=4.45、pycocotools 等依赖，以及 SAM2（`SAM2_BUILD_CUDA=0`），注册 Jupyter kernel “Python (cv)”，下载 grounding-dino-tiny 和 sam2.1-hiera-large，最后验证 import。
  注意 Py 的路径布局（`/scratch/py2330/miniforge3`）和仓库 `hpc/env.sh` 默认的（`/scratch/$USER/cachevision/miniforge3`）不一样，用之前要设 `CONDA_DIR=/scratch/py2330/miniforge3`。

### Colab
- 期末周 A100 很难抢到，通常只能连上 T4 或 L4。T4 比 L4 慢，绝对耗时不能和 A100 比，只看相对加速比和一致率。
- notebook：`notebooks/03_run_all_methods_colab.ipynb`（v3.1，取代 `CacheVision_run_all_v2.ipynb`；结果每步自动存 Drive，自带一致性检查）。旧说明：章节依次是：环境、上传合并 zip、依赖、测试、标注、任务集（N_IMAGES=30）、快速试跑、主实验加消融、**第 9 节容量实验**、**第 10 节端到端**、保存到 Drive。第 9、10 节还没跑。

---

## 8. 把合并代码推到 GitHub（建议 Py 来做）

合并代码基于 Jiaju 早先发的 `cachevision_code.zip`，GitHub 版是在它之后提交的。两边比较后，合并代码里的代码文件都是 GitHub 版的超集。仓库里 Jiaju 的 `docs/`、`experiments/`、`notebooks/`、`workloads/pilot.json`、`.gitignore` 都保留。

```bash
git clone https://github.com/jc14141-collab/cachevision.git && cd cachevision
git checkout -b method-d
# 用 cachevision_repo_ready.zip 覆盖（里面已经合好：GitHub 仓库 + 合并代码 + 这份 HANDOFF）
git add -A && git commit -m "Method D, Coarse, ablations, LLM planner, capacity/eviction study"
git push -u origin method-d     # 然后开 PR，让 Jiaju review
```
合并后要更新仓库 README 里的方法表（D 那行还写着“待做”）。

---

## 9. 待办（按优先级）

| # | 任务 | 状态 |
|---|---|---|
| 1 | 合并代码推到 GitHub 的 `method-d` 分支，Jiaju review | ✅ 已推，待 review |
| 2 | 用 fp32 修复后的代码跑 5 模板 pilot（30 张图），全部 7 种方法。验收标准：D、Coarse、D-noperbox、D-nosplit 都 100% 和 A 一致，B/C 只在编辑轮次及之后的轮次过期 | ✅ T4（`experiments/colab_t4_20261209/`） |
| 3 | 容量和淘汰实验：预算 40/80/160 MB × lru/cost，再加 cost+tiered，interleave 6。画出“容量 vs. 节省时间”曲线 | ✅ T4 跑完（40–640 MB、不限容量），曲线待画 |
| 4 | LLM 端到端：plan 准确率、端到端时延，规划耗时占比 | ⏸ 暂不做。T4 上规划 60 轮用了 469 s（约 7.8 s/轮）；第一次运行因 LLM 编造图片 id 崩溃，已修（规划器校验图片、执行失败只算该轮失败），未重跑 |
| 5 | 修漏检：类别提示词映射表（比如 `dining table` → `table`），或者降低阈值。在 dev 集上验证 | ⬜ |
| 6 | 正式实验：100 张图，dev/test 划分，固定 GDINO 版本，最好在 A100 上，每种方法跑 3 次报告均值和标准差 | ⬜ |
| 7 | 按变化类型拆分收益的图（贡献点和轮次类型一一对应）、消融表、开销拆解（hash、DepIndex、tier_transfer） | ⬜ |
| 8 | 报告：方法、与现有缓存的区别（①–④）、实验、局限（加类别轮次没有额外收益；D 依赖精确的内容哈希） | ⬜ |
| 9 | Demo：可视化每一轮哪些节点被复用、哪些被失效 | ⭐ |
| 10 | 可选：C-fine 对照组；近似增量检测 | ⭐ |

---

## 10. 文件清单

| 文件 | 内容 |
|---|---|
| `cachevision_repo_ready.zip` | GitHub 仓库 + 合并代码 + 本文档，可以直接提交 |
| `cachevision_merged.zip` | 只有合并代码（`code/` 目录），Colab notebook 第 2 节上传的就是它 |
| `CacheVision_run_all_v2.ipynb` | 当前用的 Colab notebook |
| `CacheVision_smoke_test_en.ipynb`、`CacheVision_gdino_breakdown_v2.ipynb` | 冒烟测试和 GDINO 耗时拆分 |
| proposal（docx） | 原始计划 |

在新对话里接着做时，上传这份文档、`cachevision_repo_ready.zip`，以及最新一次运行的 `summary.json` 和 `turns.csv`。
