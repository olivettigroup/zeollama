"""
Train a QLoRA supervised-finetuned Llama model with Ludwig.

This script expects ZeoSyn-derived training and validation CSV files with:
  - Question_for_ft: label-hidden synthesis prompt
  - Answer: target teacher-generated response

It converts these columns into the Ludwig LLM format:
  - instruction
  - output

Example:
  python sft/train_qlora_ludwig.py \
    --train_csv zeosyn_training_df.csv \
    --validation_csv zeosyn_validation_df.csv \
    --config sft/qlora_ludwig_config.yaml \
    --output_dir outputs/zeosyn_qlora_sft
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml
from ludwig.api import LudwigModel


logging.basicConfig(level=logging.INFO)


def build_instruction(question: str) -> str:
    """
    Format a ZeoSyn synthesis prompt as a Llama-style user/assistant turn.
    The framework label should not be included in the question.
    """
    return f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{question}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""


def load_and_format_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load a ZeoSyn-derived CSV and convert it to Ludwig instruction/output format.
    Required input columns:
      - Question_for_ft
      - Answer
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    required_columns = {"Question_for_ft", "Answer"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    formatted = pd.DataFrame(
        {
            "instruction": df["Question_for_ft"].apply(build_instruction),
            "output": df["Answer"],
        }
    )

    formatted = formatted.dropna(subset=["instruction", "output"]).reset_index(drop=True)
    return formatted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True, help="Training CSV with Question_for_ft and Answer columns.")
    parser.add_argument("--validation_csv", required=True, help="Validation CSV with Question_for_ft and Answer columns.")
    parser.add_argument("--config", required=True, help="Path to Ludwig QLoRA YAML config.")
    parser.add_argument("--output_dir", default="outputs/zeosyn_qlora_sft", help="Directory for Ludwig outputs.")
    args = parser.parse_args()

    train_data = load_and_format_dataset(args.train_csv)
    validation_data = load_and_format_dataset(args.validation_csv)

    print(f"Training shape: {train_data.shape}")
    print(f"Validation shape: {validation_data.shape}")
    print(f"Training columns: {list(train_data.columns)}")
    print(f"Validation columns: {list(validation_data.columns)}")
    print("Training missing values:")
    print(train_data.isna().sum())
    print("Validation missing values:")
    print(validation_data.isna().sum())

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    model = LudwigModel(config=config, logging_level=logging.INFO)
    results = model.train(
        training_set=train_data,
        validation_set=validation_data,
        output_directory=args.output_dir,
    )

    print(results)


if __name__ == "__main__":
    main()
