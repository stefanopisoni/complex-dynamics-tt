#!/usr/bin/env bash
#SBATCH --job-name=cdtt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00

# Submit through slurm/submit.sh, which sets REPO, JULIA and RUN_ROOT.

set -euo pipefail
: "${REPO:?submit with slurm/submit.sh}" "${JULIA:?}" "${RUN_ROOT:?}"

export RUN_DIR="${RUN_ROOT}/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"
mkdir -p "${RUN_DIR}"
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export JULIA_NUM_PRECOMPILE_TASKS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

cd "${REPO}"
printf 'job=%s host=%s commit=%s started=%s\ncmd=%s\n' "${SLURM_JOB_ID}" \
    "$(hostname)" "$(git describe --always --dirty)" \
    "$(date --iso-8601=seconds)" "$*"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${JULIA}" --project="${REPO}" "$@"
printf 'finished=%s\n' "$(date --iso-8601=seconds)"
