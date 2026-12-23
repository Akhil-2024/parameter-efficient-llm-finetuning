# Dataset and checkpoint provenance

The original public files were downloaded using immutable Hugging Face revisions. The project contains reproducible download code, no raw tweets, and the trained adapter weights only. The unchanged base model is fetched from the source.

| File | SHA-256 |
|---|---|
| SmolLM2 model.safetensors | 5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c |
| sent_train.csv | 71aa99d0d37feced03c999ec23b5b25302c92f39d69b6acb0a37aa076c5420e8 |
| sent_valid.csv | 31ea8274c98b52212daa68f2fb962811bf1913c1efe51b99765c8e2311806de6 |

Model source: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac

Dataset source: https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment/tree/ccbe24de388e287beb92dd393a335c376b350ac3

The trained adapters were saved by PEFT. Their configuration's base path was changed from the local download directory to the original pinned checkpoint ID for portability; the trained tensor bytes were not modified.
