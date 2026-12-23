# Academic methodology

## Research question

Can low-rank adapters specialize a compact pretrained causal language model for financial-news sentiment classification while updating only a small fraction of its weights? How does keeping the frozen base in NF4 change accuracy, macro-F1, storage and execution cost?

This experiment is deliberately scoped to a three-way classification task, not general instruction-following or stock-price forecasting. Sentiment labels describe the text, not investment recommendations.

## Data

The public [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) dataset is MIT-licensed. Labels: 0 bearish, 1 bullish, 2 neutral. CSVs are downloaded at revision `ccbe24de388e287beb92dd393a335c376b350ac3`. The downloaded files contain 9,543 training and 2,388 official validation rows (the data card counts differ). No original tweet text is committed here.

The official validation split is held out from optimization. Exact duplicates are removed using case-insensitive whitespace-normalized SHA-256 identifiers; contradictory duplicate labels are excluded within each split and validation items present anywhere in train are excluded. Sampling is stratified and deterministic with seed 42. Original label imbalance is retained, so macro-F1 and the majority-class reference complement accuracy. The small CPU pilot is not a substitute for a full-data, multi-seed study. No test-guided tuning is used in the reported pilot. An optional inverse-frequency weighted loss is included as a proposed follow-up; evaluate it on a fresh holdout when using prior pilot findings to choose it.

## Model and task

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache-2.0), pinned to revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, is small enough for this controlled experiment. The prompt uses its chat template. Options A/B/C correspond to bearish/bullish/neutral; each option is verified to encode as a single distinct token. The last-position logits of the causal LM are restricted to those tokens. Cross-entropy trains the resulting three-way classifier; argmax selects the answer. This is **constrained next-token classification**, not full response-generation SFT. Text truncation preserves the task instructions and assistant generation prefix.

## Methods

| Method | Base weights | Trainable weights |
|---|---|---|
| Frozen baseline | floating point | none |
| LoRA | frozen floating point | low-rank attention adapters |
| QLoRA | frozen bitsandbytes 4-bit NF4 with double quantization | same type/rank of attention adapters |
| Optional full | floating point | all weights |

For a dense linear weight W of shape d_out × d_in, LoRA learns B (d_out × r) and A (r × d_in). Its output is W x + (alpha/r) B A x. B initially has zero values; the initial update vanishes. With rank r=8, alpha=16, dropout 0.05 and q_proj/v_proj targets, trainable parameters for each targeted projection are r(d_in+d_out), rather than d_in*d_out. The model uses 30 transformer layers, with 576-wide query projections and 192-wide value projections. Hence the theoretical adapter count is 30 × 8 × ((576+576)+(576+192)) = 460,800. We verify the count from PEFT; logical denominator includes the base and adapter parameters.

QLoRA keeps quantized frozen weights, dequantizes for matrix computation as needed, and updates floating-point adapter parameters only. NF4 is a nonuniform four-bit representation; nested quantization compresses quantization statistics. The base is not simply four times smaller overall, since embeddings, normalization, activations, metadata and adapters have other precision/storage. On CUDA, Hugging Face loads bitsandbytes 4-bit projections directly. The CPU pilot uses native bitsandbytes Linear4bit conversion from the same pinned base because the Transformers 4.52.4 CPU backend gate requires IPEX. CPU conversion quantizes all 210 transformer linear projections (excluding the tied language-model head); it checks quantization state and uses actual packed NF4 weights. A native NF4 forward/backward smoke test confirmed 120 adapter gradients. This is not emulated quantization. This project uses attention-only targets for both PEFT methods, not the all-linear setting in the original QLoRA paper. AdamW, no gradient checkpointing, same data/seed, training steps and hyperparameters; full fine-tuning is an optional comparison with the same protocol, not tuned separately.

## Measurement protocol

- Accuracy = correct predictions / held-out examples.
- Macro-F1 = arithmetic mean of class F1; balances class contributions. Per-class recall, precision, confusion matrix, and restricted-label log loss are included.
- Trainable count and percent use logical parameter counts, including dequantized-equivalent parameter count for NF4, not packed physical tensor size.
- GPU peak allocated MiB is measured using PyTorch CUDA reset/max allocation at model loading, training and evaluation separately. Peak reserved is additionally reported for training/evaluation. Current model remains allocated when resetting each phase. This is PyTorch allocator usage, not total VRAM (driver and other allocations may differ).
- On CPU, GPU metrics are null. The independent method processes report Linux process peak RSS; it includes libraries, allocations and model/activations, not just weight storage.
- Inference latency: batch size one, same prompts, three warm-up calls, synchronize CUDA before/after each timed forward pass; median and p95. Excludes tokenization, loading, networking and generation of longer text.
- Training duration covers optimizer updates; total steps and loss per epoch are saved.

## Limitations

Small pretrained model and subset; no independently selected hyperparameter validation set or multiple seed confidence intervals in CPU pilot. Class imbalance and exact-match deduplication do not eliminate near-duplicate leakage. Text sentiment is subjective and may shift across time or domains. Latency is hardware-dependent. Do not treat pilot scores as production claims or GPU results. The executable GPU notebook records actual measurements when run.

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*: https://arxiv.org/abs/2106.09685
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*: https://arxiv.org/abs/2305.14314
- Hugging Face Transformers bitsandbytes docs (v4.52.2): https://huggingface.co/docs/transformers/v4.52.2/en/quantization/bitsandbytes
- Dataset and model cards above.
