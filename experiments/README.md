# Experiments

Finished runs that the report relies on. Each folder holds the raw outputs of `scripts/run_baselines.py` (`summary.json`, `turns.csv`) and, for HPC jobs, the Slurm log.

| Folder | Hardware | Workload | Methods | Result |
|---|---|---|---|---|
| `baseline/a100_job67602/` | NYU HPC, A100-SXM4-40GB (job 67602, 2026-12-08) | `workloads/pilot.json` (30 sessions × 4 turns) | A, B, C | B 1.13×, C 1.64×; B and C match A on 100% of turns |
| `baseline/l4_colab/` | Colab, NVIDIA L4 | same | A, B, C | B 1.12×, C 1.61×; same call counts as A100 |

Use the A100 numbers in the report. The L4 run is kept as a cross-hardware check.

New runs write to `results/` (git-ignored). Copy a run here only once it is final, in a folder named `<stage>/<hardware>_<job or date>/`.
