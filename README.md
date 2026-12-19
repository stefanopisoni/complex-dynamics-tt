# complex-dynamics-tt

Can tensor networks (QTT first) represent the evolution of complex dynamical maps?

Encoding: 2^R x 2^R phase-space grid, x and p bits fused at each scale, so R
sites of local dimension 4, coarsest first (`src/cdtt/qtt.py`).

## Setup

    python3 -m venv /path/to/venv
    /path/to/venv/bin/pip install -r requirements.txt
    cp config.example.sh config.local.sh   # then fill in paths, account, partition

`config.local.sh` is git-ignored: keep cluster details there, not in tracked files.

## Submit a job (Slurm)

    slurm/submit.sh --job-name=smoke --time=10 --mem=4G scripts/smoke.py --R 8 --K 1.2

Options before the script go to `sbatch`, the rest to the script. Defaults:
1 core, 16 GB, 1 day. Logs go to `RUN_ROOT`; scripts should write to `$RUN_DIR`,
a folder created per job.

## Tests

    PYTHONPATH=src /path/to/venv/bin/python -m pytest -q
