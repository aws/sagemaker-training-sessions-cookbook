#!/bin/bash
# Math reasoning: SFT on OpenThoughts-3, then on-policy distillation from Qwen3.6-27B (recipes/math_opd).
# Run from the repo root, one stage at a time:
#
#   bash examples/math_opd.sh data               # 0. rebuild every data file from Hugging Face
#   bash examples/math_opd.sh sft                # 1. SFT: Qwen3.5-9B on OpenThoughts-3
#   export SFT_RUN=results/math_opd/sft/<run>     #    its run folder
#   bash examples/math_opd.sh eval base          # 2. AIME 24/25/26 of the untrained model
#   bash examples/math_opd.sh eval sft           #    ... and of the SFT adapter
#   bash examples/math_opd.sh opd                # 3. OPD from Qwen3.6-27B (16K student rollouts)
#   export OPD_RUN=<opd run folder>
#   bash examples/math_opd.sh grpo               # 4. GRPO control, same start and prompts
#                                                    #    (3 and 4 are independent: run them
#                                                    #    side by side, each in its own shell)
#   export GRPO_RUN=<grpo run folder>
#   bash examples/math_opd.sh eval opd           # 5. AIME after OPD (final checkpoint)
#   bash examples/math_opd.sh eval grpo          #    ... and after the control
#   bash examples/math_opd.sh eval opd val       #    the held-out validation slice instead of AIME
#   MATH_VAL=my_val.jsonl bash examples/math_opd.sh eval opd val   #    ... or your own validation file
#   MAX_TOKENS=16384 bash examples/math_opd.sh eval opd   # at a 16K answer budget
#   CKPT=<sampler ARN> bash examples/math_opd.sh eval opd   # a specific checkpoint
#   SAMPLES=64 bash examples/math_opd.sh eval opd           # more samples per problem (avg@64)
#
# SFT_RUN / OPD_RUN / GRPO_RUN are read for their checkpoints.jsonl: the final record's state_path
# seeds --init_from_checkpoint (weights, fresh optimizer) and its sampler_path is what the evals
# sample (override with CKPT). The OPD and GRPO runs validate on the slice every 5 steps; pick the
# checkpoint with the best slice score, then report AIME at that checkpoint (CKPT=...).
#
# Data lands in data/math_opd (MATH_DATA_DIR=. so the configs' relative paths resolve). Account
# values come from .env (ROLE_ARN, MODEL_PACKAGE_GROUP_ARN, OUTPUT_S3_PATH); hyperparameters and
# model ARNs from the presets. Extra arguments are passed through to the stage's command.
set -euo pipefail
STAGE="${1:?usage: math_opd.sh data|sft|eval|opd|grpo [base|sft|opd|grpo] [aime|val] [extra args]}"
shift

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/math_opd_${STAGE}_$(date +%m%dT%H%M%S).log"
echo "Logging to $LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

if [ -f .env ]; then
    # shellcheck disable=SC1091
    source .env
fi
export MATH_DATA_DIR="${MATH_DATA_DIR:-.}"

CONFIGS=training_sessions_cookbook/recipes/math_opd/configs
SFT_CONFIG="$CONFIGS/sft_ot3_qwen3_5_9b.json"
OPD_CONFIG="$CONFIGS/opd_qwen3_5_9b_from_q36_27b_d5to16_16k.json"   # 16K student rollouts
GRPO_CONFIG="$CONFIGS/grpo_qwen3_5_9b_d5to16.json"
account_args() {
    echo --role_arn="${ROLE_ARN:?set ROLE_ARN in .env}" \
         --model_package_group_arn="${MODEL_PACKAGE_GROUP_ARN:?set MODEL_PACKAGE_GROUP_ARN in .env}" \
         --output_s3_path="${OUTPUT_S3_PATH:?set OUTPUT_S3_PATH in .env}"
}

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

run_for() {
    case "$1" in
        sft) echo "${SFT_RUN:?export SFT_RUN=<SFT run folder>}" ;;
        opd) echo "${OPD_RUN:?export OPD_RUN=<OPD run folder>}" ;;
        grpo) echo "${GRPO_RUN:?export GRPO_RUN=<GRPO run folder>}" ;;
        *) echo "unknown model '$1' (base|sft|opd|grpo)" >&2; exit 2 ;;
    esac
}

set -x
case "$STAGE" in
    data)
        python tools/build_math_opd_data.py --out data/math_opd "$@"
        ;;
    sft)
        # shellcheck disable=SC2046
        python -m training_sessions_cookbook.sft.train --config="$SFT_CONFIG" \
            --log_path results/math_opd/sft $(account_args) "$@"
        ;;
    opd)
        RUN_DIR=$(run_for sft)
        SFT_STATE=$(ckpt "$RUN_DIR" state_path)
        # shellcheck disable=SC2046
        python -m training_sessions_cookbook.recipes.math_opd.train \
            --config="$OPD_CONFIG" --init_from_checkpoint="$SFT_STATE" $(account_args) "$@"
        ;;
    grpo)
        # The control arm: same SFT student, same prompts, the task reward alone.
        RUN_DIR=$(run_for sft)
        SFT_STATE=$(ckpt "$RUN_DIR" state_path)
        # shellcheck disable=SC2046
        python -m training_sessions_cookbook.recipes.math_opd.train_grpo \
            --config="$GRPO_CONFIG" --init_from_checkpoint="$SFT_STATE" $(account_args) "$@"
        ;;
    eval)
        # Answer budget, samples per problem and sampling come from configs/eval_<aime|val>.json
        # (AIME: 89 problems x 16 at 32K; the validation slice: x 4 at 32K; both at the models'
        # recommended T 1.0, top_p 0.95, top_k 20). The validation slice is the training configs'
        # math_val. Environment variables override: MAX_TOKENS, SAMPLES, PASS_K, MATH_VAL,
        # TEMPERATURE, TOP_P, TOP_K.
        WHICH="${1:?eval base|sft|opd|grpo [aime|val]}"; shift
        SET="aime"
        if [ "${1:-}" = aime ] || [ "${1:-}" = val ]; then SET="$1"; shift; fi
        eval "$(python - "$CONFIGS/eval_${SET}.json" "$OPD_CONFIG" <<'PY'
import json, shlex, sys
preset, train = (json.load(open(p)) for p in sys.argv[1:3])
preset.setdefault("math_val", train["math_val"])
for var, key in [("MATH_VAL", "math_val"), ("MAX_TOKENS", "max_tokens"), ("SAMPLES", "samples"),
                 ("TEMPERATURE", "val_temperature"), ("TOP_P", "val_top_p"), ("TOP_K", "top_k")]:
    print(f'{var}="${{{var}:-{shlex.quote(str(preset[key]))}}}"')
PY
)"
        # pass@k reported for k in 1, 4, 16 (those < SAMPLES) and SAMPLES itself; PASS_K overrides.
        if [ -z "${PASS_K:-}" ]; then
            PASS_K=1; for k in 4 16; do [ "$k" -lt "$SAMPLES" ] && PASS_K="$PASS_K,$k"; done
            [ "$SAMPLES" -gt 1 ] && PASS_K="$PASS_K,$SAMPLES"
        fi
        EVAL_CONFIG=$(mktemp -t math_opd_eval.XXXXXX.json)
        python -c "
import json, sys
c = json.load(open(sys.argv[1])); c.update(math_val=sys.argv[3], top_k=int(sys.argv[8]), max_tokens=int(sys.argv[7]),
    role_arn=sys.argv[4], model_package_group_arn=sys.argv[5], output_s3_path=sys.argv[6])
json.dump(c, open(sys.argv[2], 'w'))" "$GRPO_CONFIG" "$EVAL_CONFIG" "$MATH_VAL" \
            "${ROLE_ARN:?set ROLE_ARN in .env}" "${MODEL_PACKAGE_GROUP_ARN:?set MODEL_PACKAGE_GROUP_ARN in .env}" \
            "${OUTPUT_S3_PATH:?set OUTPUT_S3_PATH in .env}" "$MAX_TOKENS" "$TOP_K"
        TARGET=(--include_base)
        if [ "$WHICH" != base ]; then
            if [ -z "${CKPT:-}" ]; then RUN_DIR=$(run_for "$WHICH"); CKPT=$(ckpt "$RUN_DIR" sampler_path); fi
            TARGET=(--checkpoint "$CKPT")
        fi
        python -m training_sessions_cookbook.eval.checkpoints --config "$EVAL_CONFIG" \
            "${TARGET[@]}" --backend service --samples "$SAMPLES" --pass_k "$PASS_K" \
            --val_temperature "$TEMPERATURE" --val_top_p "$TOP_P" --max_tokens "$MAX_TOKENS" \
            --output_dir "results/math_opd/${SET}_${WHICH}_${MAX_TOKENS}" "$@"
        ;;
    *)
        echo "unknown stage '$STAGE' (data|sft|eval|opd|grpo)" >&2; exit 2 ;;
esac
