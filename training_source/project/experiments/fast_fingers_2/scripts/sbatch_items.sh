#!/usr/bin/env bash
#SBATCH --job-name=ff2_items
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48000
#SBATCH --time=08:00:00
#SBATCH --output=experiments/fast_fingers_2/logs/slurm_%j.out
# Fast-fingers 2 (EXPLORATORY) evaluation worker (simulation only); several jobs share items/eval.json via claim files.
#   cd training_source/project && sbatch experiments/fast_fingers_2/scripts/sbatch_items.sh
set -uo pipefail
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
PY=${PY:-/home/ibrahim.alsarraj/miniconda3/envs/leap-estimator/bin/python}
E=experiments/fast_fingers_2
(cd $E && sha256sum --quiet -c logs/plan.sha256) || { echo "PLAN.md changed"; exit 2; }
echo "$(date) start items host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} job ${SLURM_JOB_ID:-none}"
$PY $E/scripts/eval_ff2.py --items $E/items/eval.json
rc=$?
echo "$(date) exit $rc"
exit $rc
