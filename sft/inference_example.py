#!/usr/bin/env python
# coding: utf-8

"""
Generic inference script for ZeoSyn framework prediction.

This keeps the original notebook structure:
1. Load validation CSV
2. Load base model/tokenizer
3. Optionally load SFT adapter
4. Build text-generation pipeline
5. Generate answers for each validation row
6. Save prediction CSV

Base model only:
    python sft/inference_example.py \
        --base_model path-or-hf-repo-to-base-model \
        --validation_csv sft/zeosyn_sft_validation.csv \
        --output_csv results/base_model_predictions.csv

Base model + SFT adapter:
    python sft/inference_example.py \
        --base_model path-or-hf-repo-to-dapt-base-model \
        --adapter_model path-or-hf-repo-to-sft-adapter \
        --validation_csv sft/zeosyn_sft_validation.csv \
        --output_csv results/sft_model_predictions.csv
"""

import argparse
import os
import logging

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, pipeline


logging.getLogger("transformers").setLevel(logging.ERROR)


def clear_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def get_device_map():
    return "cuda" if torch.cuda.is_available() else "cpu"


def answer_llama(question, llm_pipeline):
    prompt_text = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{question}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
    raw_answer = llm_pipeline(prompt_text)
    return raw_answer[0]["generated_text"] if isinstance(raw_answer, list) else raw_answer


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base_model",
        required=True,
        help="Base model path or Hugging Face repo ID.",
    )
    parser.add_argument(
        "--adapter_model",
        default=None,
        help="Optional SFT adapter path or Hugging Face repo ID. If omitted, only the base model is used.",
    )
    parser.add_argument(
        "--validation_csv",
        required=True,
        help="Validation/test CSV file.",
    )
    parser.add_argument(
        "--output_csv",
        required=True,
        help="Output CSV file for model predictions.",
    )
    parser.add_argument(
        "--question_column",
        default="Question_for_ft",
        help="Column containing the label-hidden synthesis prompt.",
    )
    parser.add_argument(
        "--teacher_column",
        default="Answer",
        help="Column containing teacher/reference answer, if available.",
    )
    parser.add_argument(
        "--true_label_column",
        default="True Code",
        help="Column containing true framework label, if available.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for debugging.",
    )

    args = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    clear_cache()
    device = get_device_map()

    # Load validation CSV
    valid_df_loaded = pd.read_csv(args.validation_csv)

    if args.question_column not in valid_df_loaded.columns:
        raise ValueError(
            f"Question column '{args.question_column}' not found. "
            f"Available columns: {list(valid_df_loaded.columns)}"
        )

    if args.limit is not None:
        valid_df_loaded = valid_df_loaded.head(args.limit).copy()

    # Load base model and tokenizer
    MODEL_NAME = args.base_model
    peft_model_id = args.adapter_model

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map=device,
    )

    # Load adapter only if SFT adapter is provided
    if peft_model_id is not None:
        print(f"Loading adapter: {peft_model_id}")
        model.load_adapter(peft_model_id)
        model.tie_weights()
    else:
        print("No adapter provided. Using base model only.")

    # Generation configuration
    generation_config = GenerationConfig.from_pretrained(MODEL_NAME)
    generation_config.max_new_tokens = args.max_new_tokens
    generation_config.temperature = args.temperature
    generation_config.do_sample = args.temperature > 0

    text_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        generation_config=generation_config,
    )

    # Generate predictions
    llama_rows = []

    for idx, row in tqdm(valid_df_loaded.iterrows(), total=len(valid_df_loaded)):
        question = row[args.question_column]
        llama_answer = answer_llama(question, text_pipeline)

        output_row = {
            "index": idx,
            "Question_for_ft": question,
            "llama_model_answer": llama_answer,
        }

        if args.teacher_column in valid_df_loaded.columns:
            output_row["teacher_answer"] = row[args.teacher_column]

        if args.true_label_column in valid_df_loaded.columns:
            output_row["true_label"] = row[args.true_label_column]

        llama_rows.append(output_row)

    llama_predictions_df = pd.DataFrame(llama_rows)
    llama_predictions_df.to_csv(args.output_csv, index=False)

    print(f"Saved predictions to: {args.output_csv}")


if __name__ == "__main__":
    main()
