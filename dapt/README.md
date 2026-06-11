# Domain-Adaptive Pretraining

This folder contains scripts for domain-adaptive pretraining (DAPT) of Llama-based models on zeolite-domain text using LitGPT.

DAPT continues causal language-model pretraining from a base Llama checkpoint using a next-token prediction objective. The goal is to adapt the model to zeolite terminology, synthesis language, framework names, structure-property context, and experimental reporting patterns before supervised finetuning.

## Hardware requirements

DAPT requires GPU compute. The scripts in this folder were designed for CUDA-enabled cluster environments and are not intended to run efficiently on a CPU-only machine.

Memory requirements depend on the base model size, sequence length, batch size, precision, and number of training tokens. For Llama-scale models, use a high-memory GPU environment and adjust the micro-batch size and sequence length as needed.

## Main script

The main DAPT script is:

dapt/run_litgpt_dapt.sh

This script wraps the LitGPT pretraining command and exposes the key paths and training settings as configurable variables.

Before running, update the following paths in the script for your system:

* LITGPT_DIR
* TOKENIZER_DIR
* INITIAL_CHECKPOINT_DIR
* TRAIN_DATA_DIR
* VAL_DATA_DIR
* OUT_DIR

Example:

```
bash dapt/run_litgpt_dapt.sh
```

## Input data format

The DAPT corpus should be provided as plain-text files for LitGPT's TextFiles data interface. The text should contain zeolite-domain literature text or other domain-specific training text.

## Environment

The LitGPT environment used for DAPT is documented in:

environment/litgpt_env.yml

To recreate the environment:

```
conda env create -f environment/litgpt_env.yml
conda activate litgpt
```

## Checkpoint conversion

After DAPT, the LitGPT checkpoint can be converted to Hugging Face Transformers format using LitGPT's built-in conversion utilities. The exact conversion command may vary depending on the LitGPT version, so users should refer to the official LitGPT documentation and repository for the most current instructions.

Useful resources:
* LitGPT GitHub repository: https://github.com/Lightning-AI/litgpt


