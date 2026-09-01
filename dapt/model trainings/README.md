# Model Trainings

This folder contains loss curves from DAPT (domain-adaptive pretraining) runs on Llama-3-8B over zeolite synthesis abstracts.

## Best checkpoint

The checkpoint pushed to GitHub / Hugging Face is the one taken near the **minimum validation loss** (~2.02), around 20-22M tokens seen. Past that point, train loss keeps dropping (down to ~1.81 by 30M tokens) while validation loss flattens and creeps back up slightly — a sign of overfitting. We don't use the final-step checkpoint; we use the one closest to where val loss was lowest.

## Reading the plots

Each `*_loss.png` file plots train (blue) vs val (orange) loss against tokens seen:
- Both curves drop together early on (good generalization).
- The gap that opens up after the val curve flattens marks the overfitting point.
- The pushed checkpoint = the step nearest that flattening point, not the last step of training.

