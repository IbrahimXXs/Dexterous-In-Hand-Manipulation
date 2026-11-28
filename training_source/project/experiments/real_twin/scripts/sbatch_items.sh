#!/usr/bin/env bash
#SBATCH --job-name=twin_items
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48000
#SBATCH --time=06:00:00
#SBATCH --output=experiments/real_twin/logs/slurm_%j.out
# One item worker (simulation only): any real_twin script with --items; several jobs share a list via claim files.
#   cd training_source/project && WORKER=sim_data ITEMS=experiments/real_twin/items/sim_data.json sbatch experiments/real_twin/scripts/sbatch_items.sh
set -uo pipefail
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
PY=${PY:-/home/ibrahim.alsarraj/miniconda3/envs/leap-estimator/bin/python}
E=experiments/real_twin
WORKER=${WORKER:?WORKER=sim_data|eval_twin}
ITEMS=${ITEMS:?items json}
(cd $E && sha256sum --quiet -c logs/plan.sha256) || { echo "PLAN.md changed"; exit 2; }
echo "$(date) start $WORKER $ITEMS host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} job ${SLURM_JOB_ID:-none}"
$PY $E/scripts/$WORKER.py --items "$ITEMS"
rc=$?
echo "$(date) exit $rc"
exit $rc
