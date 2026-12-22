# zeollama
Training and evaluation workflow for domain-adapted Llama models for zeolite synthesis reasoning.

# ZeoLlama

This repository contains training, inference, and evaluation workflows for domain-adapted Llama-based models for zeolite synthesis reasoning and framework prediction.

The workflow includes domain-adaptive pretraining (DAPT) on zeolite-domain text using LitGPT, supervised finetuning (SFT) on ZeoSyn-derived instruction-response data using Ludwig QLoRA, inference with either a base/DAPT model or a DAPT + SFT adapter model, and evaluation of framework recovery, teacher-model overlap, and mechanistic reasoning quality.

## Repository structure

* dapt/: LitGPT DAPT scripts and checkpoint conversion helpers
* sft/: Ludwig QLoRA finetuning and inference scripts
* evaluation/: framework recovery and reasoning evaluation scripts
* environment/: environment specifications and dependency files
* data/: optional example or processed data files
* prompts/: prompt templates
* results/: example figures or outputs

## Model weights

All fine-tuned model checkpoints described in the paper are publicly available on Hugging Face. "CoT FT" indicates supervised fine-tuning on the ZeoSyn-derived chain-of-thought reasoning dataset (the `sft/` stage of this repo).

| Model label | Hugging Face model path | Base model | DAPT corpus | CoT FT |
|---|---|---|---|---|
| GPT-5.2 | (closed-source; no weights released) | GPT-5.2 | None | No |
| Llama-3-8B-Instruct | [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | Llama-3-8B-Instruct | None | No |
| Llama-3-8B-Instruct + CoT FT | [aleynabeste/zeolite-llama3-8b-instruct-cot-ft-nodapt](https://huggingface.co/aleynabeste/zeolite-llama3-8b-instruct-cot-ft-nodapt) | Llama-3-8B-Instruct | None | Yes |
| Llama-3-8B-Instruct, broad zeolite abstracts DAPT | [aleynabeste/zeolite-llama3-8b-instruct-dapt-broad](https://huggingface.co/aleynabeste/zeolite-llama3-8b-instruct-dapt-broad) | Llama-3-8B-Instruct | Broad zeolite abstracts | No |
| Llama-3-8B-Instruct, broad zeolite abstracts DAPT + CoT FT | [aleynabeste/zeolite-llama3-8b-instruct-dapt-cot-ft-broad](https://huggingface.co/aleynabeste/zeolite-llama3-8b-instruct-dapt-cot-ft-broad) | Llama-3-8B-Instruct | Broad zeolite abstracts | Yes |
| Llama-3-8B-Instruct, synthesis abstracts DAPT | [aleynabeste/zeolite-llama3-8b-instruct-dapt-syn-abs](https://huggingface.co/aleynabeste/zeolite-llama3-8b-instruct-dapt-syn-abs) | Llama-3-8B-Instruct | Synthesis abstracts | No |
| Llama-3-8B-Instruct, synthesis abstracts DAPT + CoT FT | [aleynabeste/zeolite-llama3-8b-instruct-dapt-cot-ft-syn-abs](https://huggingface.co/aleynabeste/zeolite-llama3-8b-instruct-dapt-cot-ft-syn-abs) | Llama-3-8B-Instruct | Synthesis abstracts | Yes |
| Llama-3-8B-Instruct, synthesis abstracts DAPT + label-only FT | [aleynabeste/zeolite-llama3-8b-instruct-dapt-syn-abs-label-ft](https://huggingface.co/aleynabeste/zeolite-llama3-8b-instruct-dapt-syn-abs-label-ft) | Llama-3-8B-Instruct | Synthesis abstracts | No (label-only FT) |
| Llama-3-8B base, synthesis abstracts DAPT + CoT FT | [aleynabeste/zeolite-llama3-8b-base-dapt-cot-ft-syn-abs](https://huggingface.co/aleynabeste/zeolite-llama3-8b-base-dapt-cot-ft-syn-abs) | Llama-3-8B base | Synthesis abstracts | Yes |
| Llama-3-8B-Instruct, synthesis full-paper DAPT | [aleynabeste/zeolite-llama3-8b-instruct-dapt-syn-full](https://huggingface.co/aleynabeste/zeolite-llama3-8b-instruct-dapt-syn-full) | Llama-3-8B-Instruct | Synthesis full papers | No |
| Llama-3-8B-Instruct, synthesis full-paper DAPT + CoT FT | [aleynabeste/zeolite-llama3-8b-instruct-dapt-cot-ft-syn-full](https://huggingface.co/aleynabeste/zeolite-llama3-8b-instruct-dapt-cot-ft-syn-full) | Llama-3-8B-Instruct | Synthesis full papers | Yes |

GPT-5.2 is a closed-source commercial model included for comparison only; no weights are associated with it. See [Evaluation](#evaluation) below for how commercial-model usage (model identifier and generation date) is logged for reproducibility.

## Environments

DAPT was run using LitGPT. The corresponding environment is documented in:

environment/litgpt_env.yml

SFT and inference dependencies are documented in:

environment/sft_requirements.txt

For SFT, install a CUDA-compatible PyTorch build first if needed, then install the remaining dependencies:

```
pip install -r environment/sft_requirements.txt
```

## Domain-adaptive pretraining

DAPT continues causal language-model pretraining from a Llama checkpoint on zeolite-domain text. See:

dapt/run_litgpt_dapt.sh

and:

dapt/README.md

## Supervised finetuning

SFT uses ZeoSyn-derived training and validation CSV files. The training script expects CSV files with at least:

* Question_for_ft
* Answer

Additional columns such as Question_for_Generation and True Code may be present and are ignored during training.

Training is performed with:

sft/train_qlora_ludwig.py

using the Ludwig config:

sft/qlora_ludwig_config.yaml

## Inference

Inference can be run with a base/DAPT model only, or with an additional SFT adapter.

Base or DAPT-only model:

```
python sft/inference_example.py \
  --base_model path-or-hf-repo-to-base-model \
  --validation_csv sft/zeosyn_sft_validation.csv \
  --output_csv results/base_model_predictions.csv
```

DAPT + SFT adapter model:

```
python sft/inference_example.py \
  --base_model path-or-hf-repo-to-base-model \
  --adapter_model path-or-hf-repo-to-sft-adapter \
  --validation_csv sft/zeosyn_sft_validation.csv \
  --output_csv results/sft_model_predictions.csv
```

## Evaluation

Framework recovery and reasoning evaluation can be run with:

```
python evaluation/framework_recovery_reasoning_eval.py \
  --input_pattern "results/predictions/*.csv" \
  --model gpt-4o \
  --threshold 8 \
  --suffix gpt4o
```

The evaluation script computes strict top-1 framework recovery, top-3 framework recovery, teacher top-3 overlap, near-miss and one-teacher-overlap categories, GPT-based mechanistic reasoning scores, and expanded acceptable rate.

## Data

Large raw literature corpora are not redistributed in this repository. Processed example or derived files may be included when allowed by data-sharing and licensing constraints.
