# CPU pilot: results and interpretation

All three methods completed on the same pinned checkpoint, data samples and evaluation protocol. This is a measured CPU proof of concept, not a GPU experiment. The three-way classification test used 13 bearish, 18 bullish and 59 neutral examples. No exact normalized example overlap was found.

## Accuracy and class-balanced performance

| Method | Correct / 90 | Accuracy | Macro-F1 | Choice log loss |
|---|---:|---:|---:|---:|
| Frozen baseline | 12 | 13.33% | 0.0825 | 2.0980 |
| Always neutral (calculated reference) | 59 | 65.56% | 0.2640 | — |
| LoRA | 59 | 65.56% | 0.2640 | 0.8884 |
| QLoRA | 57 | 63.33% | 0.2585 | 0.8750 |

Confusion matrices (rows = true bearish/bullish/neutral; columns = predicted bearish/bullish/neutral):

```
Frozen    [[12, 0,  1],
           [17, 0,  1],
           [55, 4,  0]]

LoRA      [[ 0, 0, 13],
           [ 0, 0, 18],
           [ 0, 0, 59]]

QLoRA     [[ 0, 0, 13],
           [ 0, 0, 18],
           [ 1, 1, 57]]
```

Neither trained adapter correctly identifies bearish or bullish examples in this pilot. LoRA matches a constant majority-class rule, and QLoRA is slightly below that rule. Both reduce the restricted-label log loss versus the frozen baseline; QLoRA's log loss is slightly lower than LoRA's, but this does not establish superior accuracy. An impressive-looking accuracy increase versus the unadapted checkpoint does **not** support a claim of good minority-class discrimination. The actual small-sample result motivates a larger, class-balanced study.

## Trainable parameters

Each adapter trains exactly 460,800 parameters out of 134,975,808 logical parameters (0.3414%). Thus over 99.65% of logical parameters remain frozen. Each saved safetensors file is approximately 1.77 MiB. The full base model is not stored in this repository.

## Runtime and memory

| Method | Train time (s) | Peak process RSS (MiB) | p50 latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|
| Frozen baseline | Not trained | 1,239.25 | 276.12 | 310.99 |
| LoRA | 138.50 | 2,176.90 | 298.96 | 334.10 |
| QLoRA | 179.06 | 1,726.20 | 695.28 | 960.33 |

QLoRA consumed about 20.7% less peak process RSS than LoRA on this host, but median single-forward latency was about 2.33 times higher. Quantized weight storage can reduce memory while dequantization and the CPU backend add computation overhead. RSS measures the entire Linux process and inference time is measured on only 12 prompts, with warm-up and single-example inputs. Do not generalize this magnitude to GPU or other hardware. GPU peak allocated/reserved values are null in all three JSONs because no CUDA device was available.

## Experimental limitations

120 training examples, 90 held-out examples, one seed and no independently selected hyperparameters. The neutral majority was retained in both samples. The public model's pretraining data may overlap with the public dataset. Exact-match deduplication does not guarantee removal of near duplicates. CPU quantization uses bitsandbytes Linear4bit directly, as older Transformers CPU quantization requires an IPEX backend. A larger GPU study and fresh held-out test, including weighted/class-balanced training and a conventional classifier baseline, would be necessary before drawing claims about task suitability. The CUDA notebook provides an executable protocol; GPU results have not been generated.

## Evidence

- [Frozen model report](baseline.json)
- [LoRA report](lora.json)
- [QLoRA report](qlora.json)
- [Machine-readable comparison](comparison.csv)
- [Local test results](tests.txt)
