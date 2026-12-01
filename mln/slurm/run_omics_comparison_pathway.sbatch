#!/usr/bin/env bash
#SBATCH --job-name 3omics-pathway
#SBATCH --partition allgroups
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --time 24:00:00
#SBATCH --mem 16G
#SBATCH --output 3omics-pathway-%j.out
#SBATCH --error 3omics-pathway-%j.err
#SBATCH --mail-user matteo.meneghin@studenti.unipd.it
#SBATCH --mail-type BEGIN,END,FAIL

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-}"
if [[ -z "${REPO_ROOT}" || ! -f "${REPO_ROOT}/mln/run_omics_comparison.py" ]]; then
    echo "ERROR: submit this script from the MuxVizPy repository root." >&2
    exit 1
fi
cd "${REPO_ROOT}"

if command -v micromamba >/dev/null 2>&1; then
    MICROMAMBA="$(command -v micromamba)"
elif [[ -x "${HOME}/.local/bin/micromamba" ]]; then
    MICROMAMBA="${HOME}/.local/bin/micromamba"
elif [[ -x "${HOME}/bin/micromamba" ]]; then
    MICROMAMBA="${HOME}/bin/micromamba"
else
    echo "ERROR: micromamba was not found on PATH or in ~/.local/bin or ~/bin." >&2
    exit 1
fi

ENV_NAME="${MUXVIZ_ENV:-muxvizpy}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${HOME}/micromamba}"
CONFIG="mln/configs/clustering_MLN_7setups_PathwayInCancer.yaml"

for input_file in \
    "mln/data/RPPAscaled_TCGA_COAD.csv" \
    "mln/data/RNAscaled_TCGA_COAD.csv" \
    "mln/data/Methylationscaled_TCGA_COAD.csv" \
    "mln/data/Clinical_features.csv" \
    "mln/data/networks/PathwayInCancer.csv" \
    "${CONFIG}"
do
    if [[ ! -r "${input_file}" ]]; then
        echo "ERROR: required file is missing or unreadable: ${REPO_ROOT}/${input_file}" >&2
        exit 1
    fi
done

echo "Repository: ${REPO_ROOT}"
echo "Environment: ${ENV_NAME}"
echo "Micromamba root: ${MAMBA_ROOT_PREFIX}"
echo "Config: ${CONFIG}"
echo "Started: $(date)"

srun "${MICROMAMBA}" run -n "${ENV_NAME}" \
    python mln/run_omics_comparison.py --config "${CONFIG}"

echo "Finished: $(date)"
