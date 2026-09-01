
## Which checkpoint we used

For each run, we picked the checkpoint at the lowest validation loss.

- If val loss dips down and then flattens or rises again (overfitting), we
  used the checkpoint from the lowest point, not the final one.
- If val loss just kept improving the whole time with no clear turning
  point, we used the final checkpoint.

Either way: lowest val loss = checkpoint we kept.

## Files

Each image is a train vs val loss curve (tokens seen on x-axis) for one run.

