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

## Convert checkpoint and upload to Hugging Face

After DAPT, the trained LitGPT checkpoint can be converted to Hugging Face format and uploaded to the Hugging Face Hub using:

dapt/upload_hf.sh

Example:

```
bash dapt/upload_hf.sh \
  --ckpt out/YOUR_DAPT_RUN/final \
  --repo YOUR_USERNAME/YOUR_MODEL_REPO
```

This script:

* reads the LitGPT checkpoint from the specified `--ckpt` directory
* converts it to Hugging Face format
* writes the converted model to `out/YOUR_DAPT_RUN/hf` by default
* shards model weights into safetensors
* initializes Git LFS tracking
* creates the Hugging Face model repository if needed
* pushes the converted model to the Hugging Face Hub

The converted Hugging Face folder typically contains files such as:

* config.json
* generation_config.json
* tokenizer.json
* tokenizer_config.json
* safetensors model shards
* model.safetensors.index.json

For a private Hugging Face repository, add:

```
--private
```

Optional arguments include:

* --hf-dir: custom local output directory for the converted Hugging Face model
* --keep-bin: keep the intermediate pytorch_model.bin file
* --shard-size: safetensors shard size, for example 2GB or 3GB
* --msg: commit message for the Hugging Face model repository

Do not hard-code Hugging Face tokens in the script. Use `huggingface-cli login` or pass credentials only at runtime if needed.

The exact LitGPT conversion command may vary by LitGPT version.
