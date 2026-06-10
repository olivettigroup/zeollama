```bash
#!/bin/bash

# Domain-adaptive pretraining with LitGPT
# This script continues pretraining from a Llama checkpoint on zeolite-domain text.
#
# Usage:
#   bash dapt/run_dapt_50M.sh
#
# Before running:
#   1. Install LitGPT
#   2. Activate the LitGPT environment
#   3. Make sure the Llama checkpoint/tokenizer is available locally
#   4. Update the paths below for your system

set -e

# -------------------------
# User-defined paths
# -------------------------

LITGPT_DIR="/path/to/litgpt"
TOKENIZER_DIR="checkpoints/meta-llama/Meta-Llama-3-8B-Instruct"
INITIAL_CHECKPOINT_DIR="checkpoints/meta-llama/Meta-Llama-3-8B-Instruct"

TRAIN_DATA_DIR="/path/to/custom_texts/train_dir"
VAL_DATA_DIR="/path/to/custom_texts/val_dir"

OUT_DIR="out/zeolite_dapt_50M_lr1e5"

# -------------------------
# Training hyperparameters
# -------------------------

MAX_TOKENS=50000000
MAX_SEQ_LENGTH=512
MICRO_BATCH_SIZE=1
LEARNING_RATE=1e-5
LR_WARMUP_STEPS=1000
EVAL_INTERVAL=10
PRECISION="bf16-true"

# -------------------------
# Run DAPT
# -------------------------

cd "${LITGPT_DIR}"

litgpt pretrain \
  --tokenizer_dir "${TOKENIZER_DIR}" \
  --initial_checkpoint_dir "${INITIAL_CHECKPOINT_DIR}" \
  --data TextFiles \
  --data.train_data_path "${TRAIN_DATA_DIR}" \
  --data.val_data_path "${VAL_DATA_DIR}" \
  --train.max_tokens "${MAX_TOKENS}" \
  --train.max_seq_length "${MAX_SEQ_LENGTH}" \
  --train.micro_batch_size "${MICRO_BATCH_SIZE}" \
  --precision "${PRECISION}" \
  --optimizer "{\"class_path\": \"torch.optim.AdamW\", \"init_args\": {\"lr\": ${LEARNING_RATE}}}" \
  --train.lr_warmup_steps "${LR_WARMUP_STEPS}" \
  --eval.interval "${EVAL_INTERVAL}" \
  --eval.initial_validation false \
  --eval.final_validation true \
  --out_dir "${OUT_DIR}" \
  meta-llama/Meta-Llama-3-8B-Instruct

