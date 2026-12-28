#!/bin/bash
# Inspect top-K log-probs (tools/inspect_topk_logprobs.py): score a short chat with
# one model and print its K most likely tokens at every position, then check the
# result against compute_logprobs. Run from the repo root:
#
#   bash examples/inspect_topk_logprobs.sh                         # Qwen3.6-27B, K=5
#   MODEL=Qwen/Qwen3.5-9B K=20 bash examples/inspect_topk_logprobs.sh
#   bash examples/inspect_topk_logprobs.sh --text "What is 17 * 23?"
#   bash examples/inspect_topk_logprobs.sh --output results/topk.json
#
#   # a saved checkpoint instead of a base model
#   CHECKPOINT_ARN=<model package arn> TOKENIZER=Qwen/Qwen3.5-9B \
#       bash examples/inspect_topk_logprobs.sh
#
# MODEL is any id from list_base_models() in AWS_REGION; K is 1-20. One sampling
# session is opened and stopped when the script exits (about a minute). A healthy
# run ends with both max |diff| checks at 0.0.
#
# Account values (ROLE_ARN, AWS_REGION) come from .env. Extra arguments are
# passed through to the tool.
set -euo pipefail

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/inspect_topk_logprobs_$(date +%m%dT%H%M%S).log"
echo "Logging to $LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

if [ -f .env ]; then
    # shellcheck disable=SC1091
    source .env
fi

if [ -n "${CHECKPOINT_ARN:-}" ]; then
    TARGET=(--model_package_arn "$CHECKPOINT_ARN" --tokenizer "${TOKENIZER:?set TOKENIZER with CHECKPOINT_ARN}")
else
    TARGET=(--base_model "${MODEL:-Qwen/Qwen3.6-27B}")
fi

python tools/inspect_topk_logprobs.py "${TARGET[@]}" \
    --region "${AWS_REGION:-us-west-2}" --role_arn "${ROLE_ARN:?set ROLE_ARN in .env}" \
    --k "${K:-5}" --compare_compute_logprobs "$@"
