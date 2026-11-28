#!/usr/bin/env bash
#SBATCH --job-name=twin_ft
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48000
#SBATCH --time=1-00:00:00
#SBATCH --output=experiments/real_twin/logs/slurm_%j.out
# One real-twin fine-tune (PLAN.md section 6): C5 seed 3, 1000 PPO updates, PPO seed 1, grounded (G) or old (O) simulator.
#   cd training_source/project && TAG=G sbatch experiments/real_twin/scripts/sbatch_finetune.sh
set -uo pipefail
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
PY=${PY:-/home/ibrahim.alsarraj/miniconda3/envs/leap-estimator/bin/python}
E=experiments/real_twin
TAG=${TAG:?TAG=G|O}
LOG=$E/logs/finetune_${TAG}_seed1.log
(cd $E && sha256sum --quiet -c logs/plan.sha256) || { echo "PLAN.md changed"; exit 2; }
echo "$(date) start finetune $TAG host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} job ${SLURM_JOB_ID:-none}" | tee -a "$LOG"
$PY $E/scripts/finetune.py "$TAG" >> "$LOG" 2>&1
rc=$?
echo "$(date) exit $rc finetune $TAG" | tee -a "$LOG"
exit $rc
