# Experiments

Finished runs that the report relies on. Each folder holds the raw outputs of `scripts/run_baselines.py` (`summary.json`, `turns.csv`) and, for HPC jobs, the Slurm log.

| Folder | Hardware | Workload | Methods | Result |
|---|---|---|---|---|
| `baseline/a100_job67602/` | NYU HPC, A100-SXM4-40GB (job 67602, 2026-12-08) | `workloads/pilot.json` (30 sessions × 4 turns) | A, B, C | B 1.13×, C 1.64×; B and C match A on 100% of turns |
| `colab_t4_20261209/main/` | Colab, Tesla T4 | `pilot5` (30 COCO images, 5 templates incl. edit/model) | A, B, C, Coarse, D, D-nosplit, D-noperbox | D 1.99×, 100% identical to A (min IoU 1.0); C 2.03× but stale on edit turns; Coarse 1.79× |
| `colab_t4_20261209/quick/` | same | first 6 sessions | A, D, D-noperbox | sanity check before the main run |
| `colab_t4_20261209/cap_*/` | same | `pilot5`, 6 sessions share one cache, interleaved | A, D | capacity/eviction study; see below (affected by the cross-session invalidation bug) |
| `a100_pilot5_72033/` | NYU HPC, A100 (job 72033, 2026-12-09) | `workloads/pilot5.json` (30 images, 5 templates, all splits) | all seven | first A100 run of all methods: D 1.86×, 100% identical; C 1.89×, stale on edit turns |
| `a100_final_20261210/main_rep{1,2,3}_*/` | NYU HPC, A100 (jobs 72213–72215) | `main.json` (100 COCO images, 5 templates; report uses the 50 test sessions = 200 turns) | all seven | **final table.** Test split, mean ± sd of 3 runs: A 43.46±0.32 s; C 1.90× but 10% stale; Coarse 1.70×; **D 1.87×, 100% identical**; D-nosplit 1.73×; D-noperbox 1.87×. Threshold turns: D 12 ms vs C 118 ms. report tables and figures: `a100_final_20261210/report/` (`python scripts/make_report.py experiments/a100_final_20261210`) |
| `a100_e2e_75707/` | NYU HPC, A100 (job 75707, 2026-12-12) | `main.json` test split (50 sessions, 200 turns); Qwen2.5-3B-Instruct planner, 8 few-shot turns from dev | C, D (reference: gold plans under A) | **LLM end-to-end**: plans valid 99.5%, exact 78%; task correct D 83.0% vs C 74.5%; threshold turns planned right 90%, D 11.5 ms vs C 117 ms; switch_back worst (10% exact). Planning 5.8 s/turn = 98% of end-to-end latency |
| `a100_final_20261210/capacity/` | same (job 72400, 2026-12-11) | `main.json` test split, 6 sessions share one cache, interleaved | A, D | **final capacity study**, after the fix: LRU 1.48–1.89×, cost-aware 1.49–1.87×, cost + CPU tier 1.70× at 80 MB; no budget 1.90×. Cost-aware beats LRU at 80–160 MB (1.61× vs 1.51× at 160 MB), LRU wins at 320 MB; see `report/tables.md` §4 |
| `a100_final_20261210/capacity_crossinval/` | same (job 72216) | same | A, D | superseded: a `model_change` in one session invalidated the other sessions' cached detections (fixed in `run_baselines.py`); kept for reference |

The 67602 baseline used the old workload and the old B (SAM2 features only). **The report's numbers come from `a100_final_20261210/`**; the pilot and T4 runs are earlier checks. Workloads are in `workloads/` (`pilot5.json`, `main.json`).

### Capacity / eviction study (T4, D speedup over A, D 100% identical in every run)

| GPU feature budget | LRU | cost (GreedyDual-Size) | cost + GPU→CPU tiering |
|---|---|---|---|
| 40 MB | 1.32× | 1.32× | — |
| 80 MB | 1.31× | 1.34× | 1.63× |
| 160 MB | 1.31× | 1.51× | 1.64× |
| 320 MB | 1.56× | 1.61× | — |
| 640 MB | 1.66× | 1.66× | — |
| unlimited | 1.66× | | |

Note: these T4 capacity runs, and the first A100 capacity run, were made before the fix for cross-session invalidation (a detector switch in one session dropped every session's detections from the shared cache), which lowers D's absolute speedup in every column.

Under tight budgets cost-aware eviction beats LRU (the interleaved access pattern is LRU's worst case), and tiering reaches nearly the unlimited speedup at 80 MB. The 40/80/160 MB LRU/cost runs used code v3 (before the tiered-cache fix, which only affects `--tiered` runs); all other capacity runs used v3.1.

New runs write to `results/` (git-ignored). Copy a run here only once it is final, in a folder named `<stage>/<hardware>_<job or date>/`.
