#!/bin/bash
# Recover instruction following after domain SFT (recipes/recover_if).
# Run from the repo root, one stage at a time:
#
#   bash examples/recover_if.sh sft                 # 1. domain SFT (code)
#   export SFT_RUN=results/recover_if/sft_code/<run>     #    its run folder
#   bash examples/recover_if.sh eval base           # 2. IFEval of the base model
#   bash examples/recover_if.sh eval sft            #    ... and of the SFT adapter
#   bash examples/recover_if.sh recover             # 3. OPD from the base on IF prompts
#   export RECOVER_RUN=<recover run folder>
#   bash examples/recover_if.sh grpo                # 4. GRPO control, same student
#                                                   #    (3 and 4 are independent: run them
#                                                   #    side by side, each in its own shell)
#   export GRPO_RUN=<grpo run folder>
#   bash examples/recover_if.sh eval recovered      # 5. IFEval after recovery
#   bash examples/recover_if.sh eval grpo           #    ... and after the control
#   bash examples/recover_if.sh domain sft          #    domain retention (code_rl val)
#   bash examples/recover_if.sh domain recovered
#
# SFT_RUN / RECOVER_RUN / GRPO_RUN are read for their checkpoints.jsonl: the
# final record's state_path seeds --init_from_checkpoint (weights, fresh
# optimizer) and its sampler_path is what the evals sample. Needs data from
# `python tools/prepare_code_sft.py` and `pip install -e '.[ifeval]'`; the
# domain stage also needs a sandbox (bash tools/sandbox_up.sh).
#
# SMOKE=1 selects the *_smoke.json presets (a few steps at 8K tokens) to
# validate account wiring before committing to a full run.
#
# MODEL=9b|27b picks the model line (default 9b): Qwen3.5-9B, the line the
# README's results come from, or Qwen3.6-27B (same recipe, not yet validated).
# Every stage reads the model and its hub ARN out of the selected preset, so the
# three stages of one chain cannot disagree about which model they train.
#
# Model ARNs and hyperparameters come from the presets; account values from
# .env. Extra arguments are passed through to the stage's command.
set -euo pipefail
STAGE="${1:?usage: recover_if.sh sft|eval|recover|grpo|domain [base|sft|recovered|grpo] [extra args]}"
shift

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/recover_if_${STAGE}_$(date +%m%dT%H%M%S).log"
echo "Logging to $LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

if [ -f .env ]; then
    # shellcheck disable=SC1091
    source .env
fi

CONFIGS=training_sessions_cookbook/recipes/recover_if/configs
SUFFIX=""
if [ "${SMOKE:-0}" != 0 ]; then SUFFIX="_smoke"; fi
case "${MODEL:-9b}" in
    27b) STEM=qwen3_6_27b ;;
    9b)  STEM=qwen3_5_9b ;;
    *)   echo "unknown MODEL '${MODEL}' (9b|27b)" >&2; exit 2 ;;
esac
SFT_CONFIG="$CONFIGS/sft_code_${STEM}${SUFFIX}.json"
OPD_CONFIG="$CONFIGS/opd_recover_${STEM}${SUFFIX}.json"
GRPO_CONFIG="$CONFIGS/grpo_recover_${STEM}${SUFFIX}.json"
for c in "$SFT_CONFIG" "$OPD_CONFIG" "$GRPO_CONFIG"; do
    [ -f "$c" ] || { echo "missing preset: $c" >&2; exit 2; }
done
ACCOUNT_ARGS=(--role_arn="$ROLE_ARN" --model_package_group_arn="$MODEL_PACKAGE_GROUP_ARN"
              --output_s3_path="$OUTPUT_S3_PATH")

# The final checkpoint's ARN of a run folder: `ckpt <run_folder> state_path|sampler_path`.
ckpt() {
    python -c "
import sys
from training_sessions_cookbook.service.checkpoint_utils import get_last_checkpoint
record = get_last_checkpoint(sys.argv[1], required_key=sys.argv[2])
if record is None:
    sys.exit(f'no {sys.argv[2]} in {sys.argv[1]}/checkpoints.jsonl')
print(record.get(sys.argv[2]))
" "$1" "$2"
}

# `model_for base|sft|recovered`: the run folder (or 'base') a stage evaluates.
model_for() {
    case "$1" in
        base) echo base ;;
        sft) echo "${SFT_RUN:?export SFT_RUN=<domain SFT run folder>}" ;;
        recovered) echo "${RECOVER_RUN:?export RECOVER_RUN=<recovery run folder>}" ;;
        grpo) echo "${GRPO_RUN:?export GRPO_RUN=<grpo control run folder>}" ;;
        *) echo "unknown model '$1' (base|sft|recovered|grpo)" >&2; exit 2 ;;
    esac
}

BASE_MODEL_ARN_PRESET=$(python -c "import json; print(json.load(open('$OPD_CONFIG'))['base_model_arn'])")
BASE_MODEL_PRESET=$(python -c "import json; print(json.load(open('$OPD_CONFIG'))['base_model'])")

set -x
case "$STAGE" in
    sft)
        python -m training_sessions_cookbook.recipes.chat_sft.train \
            --config="$SFT_CONFIG" "${ACCOUNT_ARGS[@]}" "$@"
        ;;
    eval)
        WHICH="${1:?eval base|sft|recovered|grpo}"; shift
        python tools/eval_ifeval.py --model "$(model_for "$WHICH")" \
            --base_model "$BASE_MODEL_PRESET" --base_model_arn "$BASE_MODEL_ARN_PRESET" \
            --template hf --reasoning auto --lora_rank 64 \
            "${ACCOUNT_ARGS[@]}" --output_dir "results/recover_if/ifeval_${WHICH}" "$@"
        ;;
    recover)
        SFT_STATE=$(ckpt "${SFT_RUN:?export SFT_RUN=<domain SFT run folder>}" state_path)
        python -m training_sessions_cookbook.recipes.recover_if.train \
            --config="$OPD_CONFIG" --init_from_checkpoint="$SFT_STATE" \
            "${ACCOUNT_ARGS[@]}" "$@"
        ;;
    grpo)
        # The control arm: same damaged student, same prompts and reward, with
        # the distillation term removed. Advantages come from the IFEval reward
        # alone, group-standardised.
        SFT_STATE=$(ckpt "${SFT_RUN:?export SFT_RUN=<domain SFT run folder>}" state_path)
        python -m training_sessions_cookbook.recipes.recover_if.train_grpo \
            --config="$GRPO_CONFIG" --init_from_checkpoint="$SFT_STATE" \
            "${ACCOUNT_ARGS[@]}" "$@"
        ;;
    domain)
        # Domain retention: the code_rl recipe's sandbox-graded DeepCoder test
        # split, scored on the checkpoint's weights by the pre-training
        # baseline validation (--val_at_start). There is no eval-only mode, so
        # one step runs at learning rate 0; read the metrics.jsonl row with
        # "phase": "pre_training_baseline".
        WHICH="${1:?domain base|sft|recovered|grpo}"; shift
        INIT=()
        if [ "$WHICH" != base ]; then
            INIT=(--init_from_checkpoint="$(ckpt "$(model_for "$WHICH")" state_path)")
        fi
        python -m training_sessions_cookbook.recipes.code_rl.train \
            --base_model "$BASE_MODEL_PRESET" --base_model_arn "$BASE_MODEL_ARN_PRESET" \
            --template hf --reasoning off --lora_rank 64 --lora_alpha 128 \
            --run_name "recover-if-domain-${WHICH}" "${INIT[@]}" \
            --val_code_split test --val_max_prompts 200 --val_at_start \
            --max_turns 1 --max_tokens 4096 --temperature 1.0 \
            --max_steps 1 --batch_size 1 --responses_per_prompt 2 --learning_rate 0 \
            "${ACCOUNT_ARGS[@]}" "$@"
        ;;
    *)
        echo "unknown stage '$STAGE' (sft|eval|recover|grpo|domain)" >&2; exit 2 ;;
esac
