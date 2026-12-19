#!/usr/bin/env bash
# Usage: slurm/submit.sh [sbatch options] SCRIPT.jl [ARGS...]
# Site settings come from config.local.sh (git-ignored).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "${REPO}/config.local.sh" ]] || {
    echo "copy config.example.sh to config.local.sh and fill it in" >&2; exit 2; }
source "${REPO}/config.local.sh"
export REPO JULIA RUN_ROOT
# Precompile for any x86-64 node, so login and compute nodes share one cache.
export JULIA_CPU_TARGET="${JULIA_CPU_TARGET:-generic;haswell,clone_all;znver3,clone_all}"

opts=()
while [[ $# -gt 0 && "$1" != *.jl ]]; do opts+=("$1"); shift; done
[[ $# -ge 1 ]] || { echo "usage: $0 [sbatch options] SCRIPT.jl [ARGS...]" >&2; exit 2; }

mkdir -p "${RUN_ROOT}"
exec sbatch --account="${SLURM_SITE_ACCOUNT}" --partition="${SLURM_SITE_PARTITION}" \
    --output="${RUN_ROOT}/slurm-%x-%j.out" --error="${RUN_ROOT}/slurm-%x-%j.err" \
    ${opts[@]+"${opts[@]}"} "${REPO}/slurm/job.slurm" "$@"
