# complex-dynamics-tt

Can tensor networks (QTT first) represent the evolution of complex dynamical maps?

The tensor-network backend is [ITensor](https://itensor.org) in Julia
(ITensors.jl and ITensorMPS.jl). This repo adds only the maps and the encoding.

Encoding: 2^R x 2^R phase-space grid, x and p bits fused at each scale, so R
sites of local dimension 4, coarsest first (`src/encoding.jl`).

## Setup

Needs Julia 1.11. `Manifest.toml` pins the package versions.

    julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'

On a Slurm cluster, first fill in the Julia path, output folder, account and
partition. `config.local.sh` is git-ignored: keep cluster details there, not in
tracked files.

    cp config.example.sh config.local.sh
    julia --project=. -e 'using Pkg; Pkg.instantiate(; allow_autoprecomp=false)'
    slurm/submit.sh --job-name=setup --cpus-per-task=8 --mem=32G scripts/setup.jl

## Submit a job (Slurm)

    slurm/submit.sh --job-name=smoke --time=10 --mem=8G scripts/smoke.jl 8 1.2

Options before the script go to `sbatch`, the rest to the script. Defaults:
1 core, 16 GB, 1 day. Logs go to `RUN_ROOT`; scripts should write to
`ENV["RUN_DIR"]`, a folder created per job.
