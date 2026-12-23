# Parameter-Efficient Fine-Tuning of Large Language Models

**Academic project | Python · PyTorch · Hugging Face Transformers · PEFT · LoRA · QLoRA · bitsandbytes**

A reproducible study of adapting a pretrained language model to financial-news sentiment classification. The project compares a frozen model, low-rank fine-tuning (LoRA), and 4-bit quantized low-rank fine-tuning (QLoRA) on identical held-out examples. It measures classification performance, trainable parameters, execution time and memory. An optional full fine-tuning baseline and a CUDA benchmark are provided.

[Open GPU benchmark in Google Colab](https://colab.research.google.com/github/Akhil-2024/parameter-efficient-llm-finetuning/blob/main/notebooks/gpu_benchmark.ipynb) · [Academic methodology](docs/methodology.md) · [Interview guide](docs/interview.md)

## Problem statement

Updating every parameter of a pretrained language model is expensive. Can a small set of learned parameters adapt it to a specific domain? How does quantizing the frozen base change the computational trade-off?

Given a financial-news message, predict **bearish**, **bullish**, or **neutral** sentiment. This is text classification, not a stock-price predictor or an investment advisory system.

## Architecture

```mermaid
flowchart TD
    D[Public financial-news dataset] --> P[Deduplicate and stratified sample]
    P --> T[Training split]
    P --> V[Held-out validation split]
    M[Pretrained SmolLM2 checkpoint] --> B[Frozen baseline]
    M --> L[Freeze base and add LoRA adapters]
    M --> Q[4-bit NF4 base and LoRA adapters]
    T --> L
    T --> Q
    L --> A[Save trained adapters]
    Q --> A
    B --> E[Constrained next-token classifier]
    L --> E
    Q --> E
    V --> E
    E --> R[Accuracy, macro-F1, parameter counts, latency and memory]
```

## Dataset and model

- **Dataset:** [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment), MIT license. Pinned revision: `ccbe24de388e287beb92dd393a335c376b350ac3`. Downloaded CSVs contain 9,543 train and 2,388 validation rows. Exact normalized duplicates and train-validation overlap are removed; split membership is preserved.
- **Base model:** [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), Apache-2.0. Pinned revision: `12fd25f77366fa6b3b4b768ec3050bf629380bac`. The base has 134,515,008 logical parameters.
- **Task:** a chat-template multiple-choice prompt (A bearish, B bullish, C neutral); score the three single-token choices at the last position. This is constrained classification rather than unrestricted generation.
- **LoRA settings:** rank 8, alpha 16, dropout 0.05, query/value attention projections. Freeze the base and train only A/B matrices with AdamW.
- **QLoRA settings:** same adapter configuration with genuine bitsandbytes 4-bit NF4 and double quantization. CPU uses native Linear4bit; CUDA uses Hugging Face BitsAndBytesConfig. No simulated quantization.
- **Pilot protocol:** 120 training rows, 90 held-out examples, 2 epochs, batch size 4, max sequence length 128, learning rate 0.0003, seed 42, CPU float32 with four PyTorch threads. 60 optimizer steps per adapter. Identical sample identifiers verified across runs.

## What is LoRA?

A pretrained matrix W remains unchanged; low-rank matrices A and B learn a small update. The effective transformation is W + (alpha/r)BA. With low rank, the optimizer updates far fewer parameters. QLoRA additionally stores the frozen linear weights in 4-bit NF4, while the trainable adapters remain floating point.

## Measured CPU pilot

| Method | Accuracy | Macro-F1 | Trainable parameters | % trainable | CPU peak RSS (MiB) | Median inference (ms) | GPU train peak |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen baseline | 13.33% | 0.082 | 0 | 0.000% | 1,239.25 | 276.12 | Not measured |
| LoRA | 65.56% | 0.264 | 460,800 | 0.341% | 2,176.90 | 298.96 | Not measured |
| QLoRA (NF4) | 63.33% | 0.259 | 460,800 | 0.341% | 1,726.20 | 695.28 | Not measured |

These are actual local measurements, **not GPU results** or a claim of production-level sentiment quality. Accuracy is sensitive to the neutral majority (59 of 90 evaluation examples). Macro-F1 and per-class recall are essential for interpretation. Times reflect one tokenized forward pass (12 samples, 3 warm-ups), not tokenization or model loading. CPU RSS includes Python, libraries and model allocations; it is not GPU VRAM or pure weight size.

Read [the complete pilot analysis](results/cpu_pilot/notes.md), [comparison CSV](results/cpu_pilot/comparison.csv), and individual JSON reports including per-example predictions, losses, class metrics and data hashes. The included checkpoints contain trained adapter tensors, not the full base model.

## Reproduce the experiment

Python 3.11/3.12 and Linux recommended. Internet is required for the pinned public model and dataset unless you supply local copies. Install the appropriate PyTorch 2.6 wheel for your CPU/CUDA environment first if needed.

```bash
git clone https://github.com/Akhil-2024/parameter-efficient-llm-finetuning.git
cd parameter-efficient-llm-finetuning
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run all three methods as separate processes and save comparable metrics and adapters:

```bash
python -m peftlab.experiment --output runs/reproduce-cpu --device cpu \
  --train-limit 120 --eval-limit 90 --epochs 2 --batch-size 4 \
  --max-length 128 --latency-samples 12 --threads 4
```

For a larger GPU study, use the Colab notebook linked above or:

```bash
python -m peftlab.experiment --output runs/gpu-study --device cuda:0 \
  --train-limit 1200 --eval-limit 600 --epochs 2 --batch-size 8
```

Set both limits to 0 to use all cleaned samples. Add `--methods baseline lora qlora full` for an optional full-fine-tuning comparator (higher memory requirement). A separate `--class-weighted` experiment can evaluate inverse-frequency cross-entropy, but a fresh independent evaluation set is recommended if selecting it based on pilot results. Do not report GPU measurements until a CUDA run completes. The notebook has not been executed on a GPU here.

### Try a saved adapter

```bash
python -m peftlab.predict "Company reports rising earnings." \
  --method lora --adapter artifacts/lora --max-length 128
python -m peftlab.predict "Company reports rising earnings." \
  --method qlora --adapter artifacts/qlora --max-length 128
```

Returns a label and normalized probabilities over the three options. These are research-pilot models, not production predictors.

## Repository structure

| Path | Purpose |
|---|---|
| `peftlab/data.py` | Data download, deduplication, stratified sampling, prompt encoding |
| `peftlab/model.py` | Model loading, PEFT adapters, NF4 quantization |
| `peftlab/run.py` | Training, held-out evaluation, memory and latency measurement |
| `peftlab/experiment.py` | One-command controlled comparison |
| `peftlab/compare.py` | Protocol checks and CSV generation |
| `peftlab/predict.py` | Adapter inference CLI |
| `artifacts/` | Trained LoRA and QLoRA adapters |
| `results/cpu_pilot/` | Actual measurements, predictions, analysis |
| `notebooks/gpu_benchmark.ipynb` | CUDA benchmark and visualization |
| `docs/` | Methodology, provenance, interview explanation |
| `tests/` | Data leakage, deterministic sampling and protocol tests |

## Limitations and next steps

This is a small, single-seed, CPU proof of concept. Run larger samples with multiple seeds, a fresh validation/test protocol, stronger baselines, class weighting and systematic hyperparameter selection to assess generalization. Compare actual CUDA peak allocated and reserved memory on the same GPU, and consider full fine-tuning if resources permit. Quantization reduces base-weight storage but does not automatically reduce end-to-end peak memory or latency.

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face bitsandbytes quantization guide](https://huggingface.co/docs/transformers/v4.52.2/en/quantization/bitsandbytes)
- Dataset and model cards linked above; [exact source and weight provenance](docs/provenance.md).
