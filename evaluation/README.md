

# Evaluation



This folder contains scripts for evaluating zeolite framework prediction and synthesis reasoning outputs.



The main evaluation script is:



framework_recovery_reasoning_eval.py





It combines deterministic prediction metrics with GPT-based mechanistic reasoning scores.



## Expected input columns



The input CSV should contain:



Question_for_ft

llama_model_answer

teacher_answer

true_label

model_top1

teacher_top1

model_top3

teacher_top3





## Metrics



The evaluation computes:



Strict top-1 accuracy: whether the model's first predicted framework matches the true framework.

Top-3 accuracy: whether the true framework appears anywhere in the model's top-3 predictions.

Teacher overlap: overlap between the model top-3 and teacher top-3 framework predictions.

Near miss: true framework is absent from the model top-3, but the model overlaps with two teacher top-3 predictions and has strong mechanistic reasoning.

One teacher overlap: true framework is absent from the model top-3, but the model overlaps with one teacher top-3 prediction and has strong mechanistic reasoning.

Plausible reasoning only: no true-label or teacher-overlap match, but the mechanistic reasoning score is above threshold.

Expanded acceptable rate: combined rate across exact matches, near misses, teacher-overlap cases, and plausible reasoning-only cases.



## Mechanistic reasoning rubric



The GPT-based rubric scores five categories from 0 to 2:





Si/Al reasoning

OSDA reasoning

Cation/pH reasoning

Temperature/time reasoning

Precursor chemistry





The total mechanistic reasoning score ranges from 0 to 10.



The default strong-reasoning threshold is:8





## Example usage



Before running, set your OpenAI API key as an environment variable:





export OPENAI_API_KEY="your_api_key"





Run evaluation on one file:





python evaluation/framework_recovery_reasoning_eval.py \

  --input_pattern "results/predictions/model_outputs.csv" \

  --model gpt-4o \

  --threshold 8 \

  --suffix gpt4o





Run evaluation on multiple files:





python evaluation/framework_recovery_reasoning_eval.py \

  --input_pattern "results/predictions/*.csv" \

  --model gpt-4o \

  --threshold 8 \

  --suffix gpt4o





## Outputs



For each input file, the script writes:





*_gpt4o_rubric_scored.csv

*_gpt4o_eval_summary.csv





It also writes a combined summary file:





all_models_gpt4o_rubric_eval_summary.csv


