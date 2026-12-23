# Interview notes

**Problem:** Adapt an existing language model to a narrow task without retraining all its weights. Here, an input financial message is classified as bearish, bullish or neutral.

**Why LoRA?** Instead of modifying the full weight matrix W, freeze it and learn two small matrices A and B. The effective update is (alpha/r) BA. This reduces trainable parameters and optimizer state.

**Why QLoRA?** The base model is kept in 4-bit NF4 with double quantization, so less weight memory is needed. The adapters are still updated in floating point. Quantization may change accuracy or latency; lower weight memory does not imply faster predictions.

**What is actually trained?** Low-rank attention adapters on query and value projections with the same rank for LoRA and QLoRA. Full fine-tuning optionally trains all parameters. The frozen baseline learns nothing. The training objective is a three-class next-token classification loss, not generic chatbot training.

**How was leakage controlled?** Use the dataset's separate train/validation CSVs, remove exact normalized text overlap and conflicting duplicates, seed stratified sampling, and reuse identical examples across methods. Never optimize on the test split.

**Why macro-F1?** Accuracy can look high if most samples are neutral. Macro-F1 gives every sentiment class equal weight. Look at the confusion matrix and compare to always predicting neutral.

**How is GPU memory measured?** On CUDA, reset peak counters for distinct phases and read PyTorch peak allocated/peak reserved. CPU runs cannot produce GPU measurements; report them as unavailable.

**Two-minute explanation:** Basically, I explored efficient ways of adapting a pretrained language model to financial-news sentiment classification. I downloaded a public labeled dataset, removed exact duplicates and held out the official validation split. I used the same small pretrained SmolLM2 checkpoint and prompt for each method. For LoRA, I froze the base weights and trained low-rank matrices in its query and value attention projections. For QLoRA, I loaded the base with 4-bit NF4 double quantization and trained equivalent adapters. I compared the frozen model and available fine-tuning methods on the same held-out questions using accuracy, macro-F1, trainable parameters and measured forward latency. I included GPU allocator measurements in the CUDA protocol, and I separate CPU pilot results from GPU measurements. The main contribution is a reproducible controlled comparison, not a claim of universal accuracy or speed.
