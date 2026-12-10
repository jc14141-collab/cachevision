#!/bin/bash
# sbatch wrapper for the OnDemand Jupyter terminal. Use it instead of plain sbatch:
#   bash hpc/submit.sh [sbatch options] script.sbatch
#
# The Jupyter session is itself a Slurm job started with --get-user-env, so its terminal carries
# SLURM_GET_USER_ENV=1 (and SLURM_EXPORT_ENV=NONE). With --export=ALL these leak into every job
# submitted from it, and the compute node then tries to load the user's login environment before
# starting the job. On freshly powered-up GPU nodes that step often fails and Slurm reports
# "user env retrieval failed requeued held": the job bounces between CF and PD and never reaches R.
# Dropping the variables at submission avoids that step; everything else is passed through.
exec env -u SLURM_GET_USER_ENV -u SBATCH_GET_USER_ENV -u SLURM_EXPORT_ENV sbatch --export=ALL "$@"
