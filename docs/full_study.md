# Full-data class-imbalance and CUDA study

[Black-and-white study guide](LLM_Fine_Tuning_Advanced_Study_BW.pdf) · [GPU notebook](../notebooks/full_data_gpu_study.ipynb)

This is an **additive extension** for the existing repository at commit
`bff369767e3bf713367adc9f5ddefb2522ff101b`. Keep the original CPU pilot,
trained pilot adapters, and scripts unchanged. The earlier CPU measurements
are historical observations, not results from this new study.

## Why improve the pilot?

LoRA predicted neutral on all 90 pilot evaluation records. Its 65.56% accuracy
matches the majority-class rate; its macro-F1 is only 0.264. QLoRA also failed
on the minority classes. Higher accuracy alone would not demonstrate success.

## Planned experiment

- Reuse the pinned SmolLM2-135M-Instruct and pinned financial-news CSVs,
  prompt encoding, exact-text deduplication and train/evaluation leakage checks.
- Train on **all cleaned official training rows** and predict all cleaned
  official validation rows (`--train-limit 0 --eval-limit 0`).
- Compare majority class, TF-IDF + balanced logistic regression, frozen LLM,
  unweighted LoRA and QLoRA, weighted LoRA and QLoRA; optionally weighted full
  fine-tuning. Both adapter variants use identical rank, alpha, learning rate,
  sequence length, batch size, epochs and seed.
- Reconstruct the original 90-record pilot evaluation subset using seed 42.
  The main classification report excludes those IDs; the all-cleaned
  official-validation report is secondary/descriptive. The original validation
  split is not a newly collected independent test set: this mitigates prior
  pilot exposure, but cannot guarantee absence of all earlier exposure.
  Do not tune based on the pilot-excluded report. For tuning, make an additional
  stratified development split from training data and keep evaluation locked.
- Use inverse-frequency cross-entropy from the existing runner:
  `weight_c = N / (3 * count_c)`. The weights are computed using training only.
  No oversampling or evaluation rebalancing; preserve evaluation distribution.
- Start with one seed; use three seeds for variability. Fixed evaluation
  population, shuffled deterministically; every method shares the seed's data
  order and prompts. Report mean and sample standard deviation where applicable.
- Run each LLM variant in its own process. Record CUDA peak allocated and
  reserved memory, training wall-clock time, examples/s, and synchronized
  p50/p95 single-tokenized-example forward latency. No CPU fallback.
- The default is float32 for stable training on T4, including NF4 compute
  dtype for QLoRA. BF16 is optional on compatible GPUs; do not mix hardware or
  dtype and call it a controlled comparison.
- The majority/TF-IDF baselines are classification comparators; their CUDA
  and inference timing cells are blank (not measured). All LLM timing metrics
  use the original runner's full-validation scope, not the pilot-excluded subset.

## Run

Python 3.11/3.12 and a CUDA-compatible environment recommended. Use the
repository's requirements; install a compatible CUDA PyTorch 2.6 wheel first
if required. This extension does not change original dependencies.

```bash
python -m unittest discover -s tests -v
python -m peftlab.full_study --output runs/full_cuda --dry-run
python -m peftlab.full_study --output runs/full_cuda --seeds 42
```

The default uses 3 epochs, batch size 8, rank 8, alpha 16, LR 3e-4,
max length 160, 100 latency samples and CUDA device 0. For three independent
training seeds use a **new** output directory:

```bash
python -m peftlab.full_study --output runs/full_cuda_3seeds --seeds 42 43 44
```

Optional weighted full fine-tuning: append `--include-full`.
If memory is insufficient, reduce `--batch-size` for **all** variants and run
again in a fresh directory. Training the whole dataset 4 times per seed can be
time-consuming; Colab availability and runtime limits vary. The experiment
does not auto-resume and does not launch a paid service.

## Outputs

- `manifest.json`: completed or failed status and actual settings; failed jobs
  must not be presented as a complete comparison.
- `seed_42/data_audit.json`: class counts, weights, dataset fingerprints, excluded IDs.
- `seed_42/{variant}/metrics.json`: original raw measurements and predictions.
- `seed_42/{variant}/analysis.json`: metrics and confusion matrices for both scopes.
- `seed_42/{variant}/checkpoint/`: trained adapter (or full-model checkpoint if selected).
- `seed_42/{variant}/run.log`: complete training log.
- `summary.csv`: pilot-excluded classification metrics plus full-run benchmark data.
- `aggregate.csv`: means and sample SDs for the provided seeds.
- `partial_summary.csv`: checkpointed rows; it is not a complete result.

## Interpretation

The primary quality metric is macro-F1, supported by balanced accuracy,
bearish/bullish F1, the confusion matrix, and prediction counts. The
`collapsed` flag identifies a one-class predictor. Compare weighted vs
unweighted on the *same* method; compare LoRA vs QLoRA with the *same*
weighting. A weighted run is not automatically better: verify minority recall,
macro-F1 and the accuracy trade-off. Report memory reduction relative to
LoRA only where both GPU peak values are measured.

**Execution status:** New study source code was prepared and its seven
synthetic-fixture unit tests and dry-run command were checked. No actual
full-data model training or GPU benchmark was executed in the authoring
workspace. Do not present planned improvements as
measured results.

References: existing repository README and code at the commit above;
LoRA (Hu et al., arXiv:2106.09685); QLoRA (Dettmers et al., arXiv:2305.14314).
