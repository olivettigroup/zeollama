
# Supervised Finetuning

This folder contains the supervised finetuning and inference workflow for ZeoSyn-derived zeolite framework prediction and synthesis reasoning.

The SFT stage trains a model to map label-hidden zeolite synthesis questions to teacher-generated framework predictions and mechanistic explanations.

## Files


train_qlora_ludwig.py       # Ludwig QLoRA training script
qlora_ludwig_config.yaml    # Ludwig finetuning configuration
inference_example.py        # Generic inference script for base or adapter models


## Environment

SFT dependencies are listed in:


environment/sft_requirements.txt


Install a CUDA-compatible PyTorch build first if required by your machine, then install:

pip install -r environment/sft_requirements.txt


## Input data

The training and validation CSV files should contain at least:

Question_for_ft
Answer


Optional additional columns may include:


Question_for_Generation
True Code


The training script uses:

Question_for_ft -> instruction
Answer          -> output


Additional columns are ignored during training.

## Training

Example command:

python sft/train_qlora_ludwig.py \
  --train_csv sft/zeosyn_sft_train.csv \
  --validation_csv sft/zeosyn_sft_validation.csv \
  --config sft/qlora_ludwig_config.yaml \
  --output_dir outputs/zeosyn_qlora_sft


The Ludwig config uses QLoRA with four-bit quantization and LoRA adapters.

## Inference

The inference script supports two modes.

### Base or DAPT-only model


python sft/inference_example.py \
  --base_model path-or-hf-repo-to-base-model \
  --validation_csv sft/zeosyn_sft_validation.csv \
  --output_csv results/base_model_predictions.csv


### Base model with SFT adapter

python sft/inference_example.py \
  --base_model path-or-hf-repo-to-base-model \
  --adapter_model path-or-hf-repo-to-sft-adapter \
  --validation_csv sft/zeosyn_sft_validation.csv \
  --output_csv results/sft_model_predictions.csv


If `--adapter_model` is not provided, the script uses only the base model. Adapter loading is only performed when an adapter path or Hugging Face repository is supplied.

## Output format

The inference script writes a prediction CSV containing:


index
Question_for_ft
llama_model_answer
teacher_answer
true_label


These outputs can be passed to the evaluation scripts after top-1 and top-3 framework predictions have been parsed.


