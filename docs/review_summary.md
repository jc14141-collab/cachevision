# CacheVision 仓库审阅总结

> 背景：NYU Efficient AI Computing 期末项目，成员 Jiaju Cen（jc14141）、Peifeng Yao（py2330）。仓库 https://github.com/jc14141-collab/cachevision（最新 commit `cd97014`，2026-12-12）。本文是 2026-12-13 对仓库、proposal 和全部实验结果的审阅结论，用于写最终报告。
> 已验证：本地 `tests/test_baselines.py` 全部通过；下面所有数字都从原始 `turns.csv` 独立重算过，与 `experiments/a100_final_20261210/report/tables.md` 一致。
> 2026-12-13 补充：第 2.1、2.8、2.10、3、4、5 节根据代码核对做了补充和更正（标注【补充】）。

## 1. 主结果（A100，`workloads/main.json` test split，50 会话 × 4 轮 = 200 轮，3 次重复）

| 方法 | 总耗时 (s) | 加速比 | 与 A 一致 |
|---|---|---|---|
| A | 43.46 ± 0.32 | 1.00× | 100% |
| B | 29.87 | 1.46× | 90% |
| C | 22.88 | 1.90× | 90%（edit 轮 100% 过期，edit 后的 filter 轮 33% 过期） |
| Coarse | 25.50 | 1.70× | 100% |
| **D** | **23.20** | **1.87×** | **100%** |
| D-nosplit | 25.19 | 1.73× | 100% |
| D-noperbox | 23.22 | 1.87× | 100% |

dev split 的加速比与 test 相同（D 1.873×）。A 的时间约 77% 花在 GroundingDINO 上（167 ms/次）；SAM2 编码 38 ms/次；解码 2 ms/框。

## 2. 关键发现（报告叙述要据此调整）

1. **D 的正确性来自 key 设计，而不是 DepIndex 级联失效。** 在 mock 上关掉 `DepIndex.invalidate` 后，D 及两个消融 120 轮仍全部与 A 一致。D 的 key 逐级包含上游 key，直到图片内容哈希和模型版本，所以内容或模型一变，旧条目自然不再命中；DepIndex 只负责回收内存。B/C 过期是因为它们用图片引用（`coco:xxx`）作 key，用内容哈希作 key 的 C 也不会过期。建议表述为："依赖感知的 key（Merkle 式内容寻址，类似 Bazel/Nix/Salsa）让失效在构造上成立；显式级联失效负责回收内存。"

   【补充】这一点与老师"强调选择性失效的新颖性"的建议有张力，报告和演讲都要相应改写：
   - 新颖点表述为两件事：①依赖感知的 key 让失效在构造上成立，不需要像 Coarse 那样整体清空；②raw/post 语义拆分，让参数变化（阈值）也能复用。
   - DepIndex 定位为内存回收机制，不再说它是正确性的来源。
   - 佐证：共享缓存实验中曾出现跨会话 bug——一个会话换模型时，显式失效把其他会话仍然有效的 `model:old` 条目也删了，不限容量的 D 从 1.90× 掉到 1.50×（多出约 27 次检测调用）。修复后（`run_baselines.py` 中共享缓存下 `set_detector(..., invalidate=False)`，由淘汰策略决定回收）恢复到 1.90×。这说明正确性不应依赖显式失效，在共享缓存下显式失效反而有害。修复前的结果 `capacity_crossinval/`（job 72216）已被 `capacity/`（job 72400）取代，T4 上的容量实验也受此 bug 影响。
   - 之前写的演讲稿中"正确性靠选择性失效"的说法需要修改。
2. **换模型轮（贡献②）D 只赢 Coarse，不赢 C。** model_change：C 154 ms、D 155 ms、Coarse 192 ms。C 的 key 本来就含模型版本，所以既正确又快。
3. **D 的独有收益几乎全部来自阈值拆分（raw/post）。** D 比 Coarse 少 2.30 s，其中约 2.1 s 来自 threshold 轮（118 → 12 ms），约 0.37 s 来自换模型时保住 SAM2 特征。D-nosplit（1.73×）≈ Coarse（1.70×）。
4. **按框缓存 mask 是次要贡献。** D-noperbox 多解码 100 个框，但总时间几乎相同（解码只要 2 ms/框）。
5. **更公平的 D vs C 比较：** 去掉 edit 模板的会话（C 正确的部分），D 1.97×、C 1.77×，D 快约 10%。按模板的加速比：

   | 模板 | C | Coarse | D |
   |---|---|---|---|
   | threshold | 1.98× | 1.98× | 2.55× |
   | model | 1.34× | 1.26× | 1.63× |
   | filter | 2.60× | 2.61× | 2.58× |
   | switch | 1.59× | 1.59× | 1.58× |
   | edit | 2.63×（过期） | 1.58× | 1.57× |

6. **开销很小：** D 的额外开销（哈希、key、依赖记录）约 1.4 ms/轮，占 D 总时间约 1.2%。冷启动轮（initial）只比 A 多 2.8 ms（+1.3%）。各方法峰值显存都约 3.9 GB，每个会话缓存的特征约 109 MB。
7. **add_category 轮 D 没有额外收益**（三种缓存方法都约 118 ms），因为 B 已经缓存了 GDINO 骨干。A100 上骨干 65 ms/次，占 GDINO 约 39%（含 CPU 预处理）。HANDOFF 里"约 17%"的说法来自 T4 + tiny 模型，不能用于 A100 结果。
8. **容量实验（`capacity/`，job 72400）：**
   - 80–160 MB 时 cost-aware 好于 LRU（160 MB：1.61× 对 1.51×）；320 MB 时 LRU 好（1.79× 对 1.73×），原因是 GreedyDual-Size 按"代价/字节"打分，过早淘汰体积大的 GDINO 骨干（骨干命中：LRU 37 次，cost-aware 22 次）。
   - tiered 那组另有 2000 MB 的 CPU 预算（`run_final.sbatch` 中 `--cpu-budget-mb 2000`），GPU↔CPU 传输花了 2.0–2.3 s，不能写成"只用 80 MB"。
   - 共享缓存跨全部 50 个会话累积，不限容量时最大到 6.9 GB。
   - 【补充】预算只针对特征缓存（SAM2 嵌入约 10 MB/图 + GDINO 骨干约 44 MB/图），检测输出不参与淘汰。
9. **LLM 端到端（job 75707，Qwen2.5-3B）：**
   - plan 合法率 99.5%，与标准 plan 完全一致 78%。
   - 任务正确率 D 83.0%、C 74.5%，8.5 个百分点的差距正好是 17 个过期轮（8 个 edit + 9 个 filter）。
   - 规划平均 5.8 s/轮（中位数 4.0 s，最长 33 s），占端到端时间 98%，执行加速在端到端上看不出来。
   - switch_back 的 plan 一致率只有 10%；有 10 轮 plan 和标准答案不同，但执行结果正确。
   - 【补充】报告中如实说明：执行加速只有在规划很快时才能在端到端上体现，例如规划被缓存、换更小的模型，或由用户直接操作 UI 发出结构化 plan。
10. **检测质量与精度设置：** 50 个 initial 轮中，3 个检测到 0 个物体，13 个只检测到 1 个，而选图要求该类至少 3 个实例。这不影响方法间比较，但说明召回率低。

    【补充，已核对代码】GDINO 全程 fp32：`models.py` 中 `backbone()`/`raw()` 只开 `inference_mode`，没有 autocast。SAM2 的 `encode()` 在 bf16 autocast 下运行（A100 算力 8.x），`decode()` 为 fp32。报告实验设置写法：GroundingDINO-base in fp32; SAM2.1-hiera-large image encoder under bf16 autocast, mask decoder in fp32.

## 3. 复现性问题：模型版本 `@unknown`

- **表现：** `summary.json` 的 `detector` / `alt_detector` 是 `IDEA-Research/grounding-dino-base@unknown` 和 `...-tiny@unknown`，日志里也一样。
- **原因：** `models.py` 里 `version = f"{model_id}@{revision or _hf_revision(model)}"`。`run_final.sbatch` 没有传 `--gdino-revision`（`EXTRA` 为空）；`run_baselines.py` 的 `build_models` 创建 alt 检测器时根本不传 revision；transformers 5.27 下 `config._commit_hash` 为空。SAM2 只记录了模型名。
- **影响：** 不影响正确性（同一次运行里 base 和 tiny 的字符串不同，缓存 key 照常区分），只影响复现性。
- 【补充】**已查到，不用再上 HPC：** 准备任务日志（`cv-prep-main_72136.out`）里有 HF 快照号，可直接写进报告：

  | 模型 | HF 快照（commit） |
  |---|---|
  | `IDEA-Research/grounding-dino-base` | `12bdfa3120f3e7ec7b434d90674b3396eccf88eb` |
  | `IDEA-Research/grounding-dino-tiny`（换模型轮） | `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
  | `facebook/sam2.1-hiera-large` | `665f8e2ad61cf5f53d65644ff27c8ee525124610` |

  环境：Python 3.11，torch 2.14.1+cu126，transformers 5.27.0（HF 移植版，非 IDEA 原仓库的自定义 CUDA 算子实现），A100-SXM4-40GB。以后再跑可在提交时加 `EXTRA="--gdino-revision 12bdfa3120f3e7ec7b434d90674b3396eccf88eb"`。

## 4. proposal 对照

- ✅ 已完成：30 张图的 pilot → 100 张图 dev/test；A/B/C/D 对比；先用相同的结构化 plan，再单独做 LLM 端到端；调用次数、耗时、峰值显存、缓存占用；cost-aware 淘汰 vs LRU（选做部分，GreedyDual-Size + 可选 GPU→CPU 分层）。
- ⚠️ 有偏差：proposal 里的 B 只缓存 SAM2 特征，最终的 B 还缓存 GDINO 骨干（旧 B 在旧 pilot 上是 1.13×，可用 `--sam2-only-features` 复现）；cold/warm/no-reuse 能从数据算出，但没有单独列表；plan 拆分的消融只有 D-nosplit；计划中的 C-fine 没做（D-nosplit 起到了类似作用）。
- ❌ 未做：用 COCO 标注评估质量、固定模型版本（已用快照号补救，见第 3 节）、demo。
- 【补充】❌ 淘汰部分未做的三项，报告里如实写：依赖感知淘汰（`docs/TASKS.md` 中 6.3 被误标为 ✅，需改回）、打分公式中的"复用概率"项、只按大小淘汰的对照策略。

## 5. 写报告前的待办（按性价比）

1. **COCO 计数质量（几分钟，不用 GPU）：** 用新写的 `scripts/eval_coco_counts.py`（尚未提交到仓库）。它用 turns.csv 已存的 `n_objects`，与按 COCO 标注推出的期望数量比较，按轮次类型输出 exact match 和 MAE。只用伪造标注测过逻辑，【补充】结论写进报告前要先在真实数据上跑通并抽查几轮；mask IoU 需要重跑 GPU。
   ```bash
   python scripts/eval_coco_counts.py --ann $COCO_DIR/annotations/instances_val2017.json \
     --workload workloads/main.json \
     --turns experiments/a100_final_20261210/main_rep1_72213/turns.csv --min-area 1024
   ```
2. ~~查出三个模型的 commit hash~~ 【已完成，见第 3 节】把快照号和精度设置（第 2.10 节）写进报告的实验设置。
3. 更新 README 开头（还写着 T4 上 D 1.99×）和 HANDOFF 里的 17%，与最终数字保持一致；【补充】同时把 `docs/TASKS.md` 6.3 改回未完成。
4. 【补充：建议做】约 15 分钟 GPU：加一个"用内容哈希作 key 的 C"对照组，正面回答第 2.1 点以及老师"和现有结果缓存有什么区别"的问题；若它接近 D-nosplit，就说明 D 独有的部分是语义复用（阈值拆分）。

## 6. 报告结构建议

1. 动机：多轮视觉对话里大部分计算重复。
2. 方法：结构化 plan + 按依赖链缓存的执行器（图示：骨干 → raw 检测 → 阈值过滤；SAM2 特征 → 每框 mask）。
3. 与现有缓存的区别：按变化类型列表；正确性来自内容寻址的 key，参数复用来自语义拆分；【补充】显式失效只做内存回收，并以跨会话 bug 为例说明依赖显式失效的风险。
4. 主结果表 + 按模板加速比表 + fig1（每类轮次延迟）。
5. 消融 + "D 比 Coarse 省的时间从哪来"的拆解。
6. 开销分析。
7. 容量/淘汰实验（fig3，注明 tiered 的 CPU 预算）。
8. LLM 端到端。
9. 局限：加类别无额外收益；检测召回率低；规划是端到端瓶颈；收益依赖阈值轮占比（`tables.md` §3 有敏感性分析：阈值轮占 0% → D 比 Coarse 省 0.8%，10% → 9.0%，30% → 25.8%）；【补充】淘汰部分未做依赖感知淘汰和复用概率项；edit/换模型场景是人为构造的。
