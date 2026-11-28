#!/usr/bin/env bash
#SBATCH --job-name=ff2_train
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48000
#SBATCH --time=1-00:00:00
#SBATCH --output=experiments/fast_fingers_2/logs/slurm_%j.out
# Fast-fingers 2 (EXPLORATORY), Step 3: RUN=C5FAST trains C5's exact recipe from scratch with the fitted motor
# (Mjlab-Leap-FastFingers2-C5, 3001 updates, PPO seed 1, zero-initialised actor output, as C5);
# RUN=C5S3F fine-tunes C5_seed3/model_3000.pt for 1000 updates in real_twin's fine-tune environment with the fitted motor.
#   cd training_source/project && RUN=C5FAST sbatch experiments/fast_fingers_2/scripts/sbatch_train.sh
set -uo pipefail
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
PY=${PY:-/home/ibrahim.alsarraj/miniconda3/envs/leap-estimator/bin/python}
E=experiments/fast_fingers_2
RUN=${RUN:?RUN=C5FAST|C5S3F}
LOG=$E/logs/train_${RUN}_seed1.log
(cd $E && sha256sum --quiet -c logs/plan.sha256) || { echo "PLAN.md changed"; exit 2; }
[[ -f $E/fitted_motor.json ]] || { echo "no fitted motor"; exit 2; }
echo "$(date) start $RUN host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} job ${SLURM_JOB_ID:-none}" | tee -a "$LOG"
if [[ $RUN == C5FAST ]]; then
  EXISTING=$(ls -d logs/rsl_rl/fast_fingers2_C5_FAST/*_c5fast_seed1 2>/dev/null | tail -1)
  [[ -z "$EXISTING" ]] || { echo "run exists: $EXISTING (never resumed)" | tee -a "$LOG"; exit 2; }
  $PY scripts/train.py Mjlab-Leap-FastFingers2-C5 --env.scene.num-envs 4096 --agent.seed 1 \
    --agent.run-name c5fast_seed1 --zero-actor-output True >> "$LOG" 2>&1
else
  $PY $E/scripts/finetune2.py >> "$LOG" 2>&1
fi
rc=$?
echo "$(date) exit $rc $RUN" | tee -a "$LOG"
exit $rc
