```python
#!/usr/bin/env python

"""
Evaluate zeolite framework prediction outputs using:
1. deterministic framework-recovery metrics
2. teacher-overlap metrics
3. GPT-based mechanistic reasoning rubric

Expected input CSV columns:
  - Question_for_ft
  - llama_model_answer
  - teacher_answer
  - true_label
  - model_top1
  - teacher_top1
  - model_top3
  - teacher_top3

Before running:
  export OPENAI_API_KEY="your_api_key"

Example for one file:
  python evaluation/framework_recovery_reasoning_eval.py \
    --input_pattern "results/predictions/model_outputs.csv" \
    --model gpt-4o \
    --threshold 8 \
    --suffix gpt4o

Example for multiple files:
  python evaluation/framework_recovery_reasoning_eval.py \
    --input_pattern "results/predictions/*.csv" \
    --model gpt-4o \
    --threshold 8 \
    --suffix gpt4o
"""

import argparse
import ast
import os
import re
from glob import glob

import pandas as pd
from tqdm import tqdm
from openai import OpenAI


def score_with_rubric(question, model_answer, true_label, client, model_name):
    prompt_text = f"""
You are a zeolite synthesis expert. A language model was asked to predict the likely zeolite framework formed under certain synthesis conditions and to justify its reasoning.

Synthesis Question:
{question}

Model's Explanation:
{model_answer}

True Framework Label:
{true_label}

Assess whether the explanation is chemically reasonable for zeolite synthesis.
Evaluate the explanation using the following rubric:

1. Si/Al reasoning (0-2): Did the explanation interpret and apply the Si/Al ratio correctly?
2. OSDA reasoning (0-2): Did it correctly explain how the OSDA affects the framework type?
3. Cation/pH effect (0-2): Did it correctly explain how cations and alkalinity, such as Na+, K+, OH-, affect the framework type?
4. Temperature and time (0-2): Were the crystallization temperature and time interpreted properly?
5. Precursor chemistry (0-2): Did it correctly explain how the specific precursors affect the framework type?

For each category:
0 = missing, incorrect, or chemically misleading
1 = partially correct, generic, or weakly connected to the synthesis conditions
2 = chemically reasonable and well connected to the synthesis conditions

Return only this format:

Si/Al: <score>
OSDA: <score>
Cation/pH: <score>
TempTime: <score>
Precursor: <score>
"""

    try:
        chat_completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt_text}],
            max_tokens=100,
            temperature=0.1,
        )
        return chat_completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error scoring row: {e}")
        return None


def parse_rubric_output(output):
    if not output:
        return [None] * 5

    pattern = (
        r"Si/Al:\s*(\d)\s*"
        r"OSDA:\s*(\d)\s*"
        r"Cation/pH:\s*(\d)\s*"
        r"TempTime:\s*(\d)\s*"
        r"Precursor:\s*(\d)"
    )

    match = re.search(pattern, output.replace("\n", " "))
    if match:
        return [int(x) for x in match.groups()]

    return [None] * 5


def parse_code_list(x):
    if pd.isna(x):
        return []

    if isinstance(x, list):
        items = x
    else:
        x = str(x).strip()

        try:
            parsed = ast.literal_eval(x)
            if isinstance(parsed, list):
                items = parsed
            else:
                items = [x]
        except Exception:
            items = re.split(r"\s*,\s*", x)

    codes = []
    seen = set()

    for item in items:
        code = str(item).strip().upper()
        code = code.strip("[](){}'\" ")

        if code and code not in seen:
            seen.add(code)
            codes.append(code)

    return codes


def compute_prediction_metrics(row):
    true_label = str(row["true_label"]).strip().upper()
    model_top1 = str(row["model_top1"]).strip().upper()

    model_top3 = parse_code_list(row["model_top3"])
    teacher_top3 = parse_code_list(row["teacher_top3"])

    true_label_top1 = int(model_top1 == true_label)
    true_label_top3 = int(true_label in model_top3)

    overlap_codes = sorted(set(model_top3).intersection(set(teacher_top3)))
    overlap_count = len(overlap_codes)

    teacher_denominator = len(set(teacher_top3))
    overlap_fraction = overlap_count / teacher_denominator if teacher_denominator > 0 else 0

    return {
        "TrueLabelTop1": true_label_top1,
        "TrueLabelTop3": true_label_top3,
        "TeacherOverlapCount": overlap_count,
        "TeacherOverlapFraction": overlap_fraction,
        "TeacherOverlapCodes": overlap_codes,
        "ParsedModelTop3": model_top3,
        "ParsedTeacherTop3": teacher_top3,
    }


def classify_scored_row(row, threshold):
    mech = row["MechanisticTotal"]

    if row["TrueLabelTop1"] == 1 and mech >= threshold:
        return "Correct top-1 (strong)"
    elif row["TrueLabelTop1"] == 1:
        return "Correct top-1 (weak)"

    elif row["TrueLabelTop3"] == 1 and mech >= threshold:
        return "Correct top-3 (strong)"
    elif row["TrueLabelTop3"] == 1:
        return "Correct top-3 (weak)"

    elif row["TeacherOverlapCount"] == 2 and mech >= threshold:
        return "Near miss"

    elif row["TeacherOverlapCount"] == 1 and mech >= threshold:
        return "One teacher overlap"

    elif mech >= threshold:
        return "Plausible reasoning only"

    else:
        return "Incorrect"


def summarize(scored_df):
    total = len(scored_df)

    classification_counts = scored_df["Classification"].value_counts().reset_index()
    classification_counts.columns = ["Classification", "Count"]

    rubric_columns = [
        "Si_Al",
        "OSDA",
        "Cation_pH",
        "TempTime",
        "Precursor",
        "MechanisticTotal",
    ]

    average_scores = scored_df[rubric_columns].mean().reset_index()
    average_scores.columns = ["Rubric Item", "Average Score"]

    num_top1_correct = scored_df["Classification"].isin(
        ["Correct top-1 (strong)", "Correct top-1 (weak)"]
    ).sum()

    num_top3_correct = scored_df["Classification"].isin(
        [
            "Correct top-1 (strong)",
            "Correct top-1 (weak)",
            "Correct top-3 (strong)",
            "Correct top-3 (weak)",
        ]
    ).sum()

    num_near_miss = scored_df["Classification"].eq("Near miss").sum()
    num_one_teacher_overlap = scored_df["Classification"].eq("One teacher overlap").sum()
    num_plausible_reasoning_only = scored_df["Classification"].eq("Plausible reasoning only").sum()

    num_acceptable = scored_df["Classification"].isin(
        [
            "Correct top-1 (strong)",
            "Correct top-1 (weak)",
            "Correct top-3 (strong)",
            "Correct top-3 (weak)",
            "Near miss",
            "One teacher overlap",
            "Plausible reasoning only",
        ]
    ).sum()

    summary = {
        "total": total,
        "top1_accuracy": num_top1_correct / total if total else 0,
        "top3_accuracy": num_top3_correct / total if total else 0,
        "average_teacher_overlap_fraction": scored_df["TeacherOverlapFraction"].mean(),
        "near_miss_rate": num_near_miss / total if total else 0,
        "one_teacher_overlap_rate": num_one_teacher_overlap / total if total else 0,
        "plausible_reasoning_only_rate": num_plausible_reasoning_only / total if total else 0,
        "expanded_acceptable_rate": num_acceptable / total if total else 0,
        "num_top1_correct": num_top1_correct,
        "num_top3_correct": num_top3_correct,
        "num_near_miss": num_near_miss,
        "num_one_teacher_overlap": num_one_teacher_overlap,
        "num_plausible_reasoning_only": num_plausible_reasoning_only,
        "num_acceptable": num_acceptable,
    }

    return classification_counts, average_scores, summary


def score_one_file(file_path, client, model_name, threshold, suffix):
    print("\n==============================")
    print(f"Scoring file: {file_path}")
    print("==============================")

    df = pd.read_csv(file_path)

    required_columns = {
        "Question_for_ft",
        "llama_model_answer",
        "teacher_answer",
        "true_label",
        "model_top1",
        "teacher_top1",
        "model_top3",
        "teacher_top3",
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {file_path}: {missing}")

    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        rubric_output = score_with_rubric(
            question=row["Question_for_ft"],
            model_answer=row["llama_model_answer"],
            true_label=row["true_label"],
            client=client,
            model_name=model_name,
        )

        scores = parse_rubric_output(rubric_output)
        pred_metrics = compute_prediction_metrics(row)

        results.append(
            {
                "index": idx,
                "Si_Al": scores[0],
                "OSDA": scores[1],
                "Cation_pH": scores[2],
                "TempTime": scores[3],
                "Precursor": scores[4],
                **pred_metrics,
                "model_top1": row["model_top1"],
                "teacher_top1": row["teacher_top1"],
                "model_top3": row["model_top3"],
                "teacher_top3": row["teacher_top3"],
                "RawGPTOutput": rubric_output,
                "Question": row["Question_for_ft"],
                "ModelAnswer": row["llama_model_answer"],
                "TeacherAnswer": row["teacher_answer"],
                "TrueLabel": row["true_label"],
                "SourceFile": file_path,
            }
        )

    scored_df = pd.DataFrame(results)

    score_cols = ["Si_Al", "OSDA", "Cation_pH", "TempTime", "Precursor"]
    scored_df["MechanisticTotal"] = scored_df[score_cols].sum(axis=1)
    scored_df["MechanisticPercent"] = scored_df["MechanisticTotal"] / 10
    scored_df["Classification"] = scored_df.apply(
        lambda row: classify_scored_row(row, threshold),
        axis=1,
    )

    classification_counts, average_scores, summary = summarize(scored_df)

    print("\n=== Classification Counts ===")
    print(classification_counts)

    print("\n=== Average Rubric Scores ===")
    print(average_scores)

    print("\n=== Evaluation Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value}")

    output_path = file_path.replace(".csv", f"_{suffix}_rubric_scored.csv")
    summary_path = file_path.replace(".csv", f"_{suffix}_eval_summary.csv")

    scored_df.to_csv(output_path, index=False)

    summary_row = {"SourceFile": file_path, **summary}
    for _, r in average_scores.iterrows():
        summary_row[f"avg_{r['Rubric Item']}"] = r["Average Score"]

    pd.DataFrame([summary_row]).to_csv(summary_path, index=False)

    print(f"\nSaved scored file: {output_path}")
    print(f"Saved summary file: {summary_path}")

    return summary_row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_pattern",
        required=True,
        help="Input CSV file or glob pattern for prediction files.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="OpenAI model used as the rubric scorer.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=8,
        help="MechanisticTotal threshold for strong reasoning.",
    )
    parser.add_argument(
        "--suffix",
        default="gpt4o",
        help="Suffix added to output scored and summary files.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip files whose scored output already exists.",
    )

    args = parser.parse_args()

    client = OpenAI()

    input_files = sorted(glob(args.input_pattern))
    if not input_files:
        raise FileNotFoundError(f"No files found for pattern: {args.input_pattern}")

    all_summaries = []

    for file_path in input_files:
        output_path = file_path.replace(".csv", f"_{args.suffix}_rubric_scored.csv")

        if args.skip_existing and os.path.exists(output_path):
            print(f"Skipping existing output: {output_path}")
            continue

        summary_row = score_one_file(
            file_path=file_path,
            client=client,
            model_name=args.model,
            threshold=args.threshold,
            suffix=args.suffix,
        )

        all_summaries.append(summary_row)

    if all_summaries:
        summary_df = pd.DataFrame(all_summaries)
        combined_path = f"all_models_{args.suffix}_rubric_eval_summary.csv"
        summary_df.to_csv(combined_path, index=False)
        print(f"\nSaved combined summary: {combined_path}")


if __name__ == "__main__":
    main()
