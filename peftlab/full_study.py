"""Controlled full-data study, extending the original peftlab.run without changing it.

The default is a single CUDA seed, all cleaned training/evaluation rows,
and both unweighted and inverse-frequency-weighted adapter methods.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

LABELS = ("bearish", "bullish", "neutral")
PILOT_SEED = 42
PILOT_TRAIN_LIMIT = 120
PILOT_EVAL_LIMIT = 90


def class_weights(labels):
    """Calculate inverse-frequency weights using training labels only."""
    counts = Counter(labels)
    if set(counts) != {0, 1, 2}:
        raise ValueError("All three sentiment classes must be present")
    n = sum(counts.values())
    return [n / (3 * counts[i]) for i in range(3)]


def classification_metrics(y, pred):
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, confusion_matrix,
        f1_score, classification_report,
    )
    if not y or len(y) != len(pred) or set(y) != {0, 1, 2}:
        raise ValueError("Evaluation requires aligned predictions and all three classes")
    if not set(pred) <= {0, 1, 2}:
        raise ValueError("Unknown predicted label")
    report = classification_report(
        y, pred, labels=[0, 1, 2], target_names=LABELS,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2],
                                   average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "minority_macro_f1": (report["bearish"]["f1-score"] +
                              report["bullish"]["f1-score"]) / 2,
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        "predicted_counts": {LABELS[i]: pred.count(i) for i in range(3)},
        "collapsed": len(set(pred)) == 1,
        "n": len(y),
    }


def variants(include_full=False):
    runs = [("baseline", "baseline", False)]
    runs += [(f"{method}_{'weighted' if weighted else 'unweighted'}", method, weighted)
             for method in ("lora", "qlora") for weighted in (False, True)]
    if include_full:
        runs.append(("full_weighted", "full", True))
    return runs


def commands(args, seed):
    out = Path(args.output) / f"seed_{seed}"
    common = [
        "--device", args.device, "--dtype", args.dtype,
        "--train-limit", "0", "--eval-limit", "0",
        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--max-length", str(args.max_length), "--latency-samples", str(args.latency_samples),
        "--threads", str(args.threads), "--seed", str(seed),
        "--rank", str(args.rank), "--alpha", str(args.alpha), "--lr", str(args.lr),
    ]
    if args.data_dir:
        common += ["--data-dir", str(Path(args.data_dir).resolve())]
    if args.model_dir:
        common += ["--model-dir", str(Path(args.model_dir).resolve())]
    for name, method, weighted in variants(args.include_full):
        command = [sys.executable, "-m", "peftlab.run", "--method", method,
                   "--output", str(out / name), *common]
        if weighted:
            command.append("--class-weighted")
        if method != "baseline":
            command.append("--save-model")
        yield name, method, weighted, command


def verify_result(result, method, weighted, stats, eval_rows, device, seed):
    if (result.get("status"), result.get("method"), result.get("class_weighted")) != (
            "completed", method, weighted):
        raise ValueError("Incomplete run or unexpected method/weighting")
    if result["data"] != stats:
        raise ValueError("Dataset fingerprint or counts changed")
    if result["protocol"]["seed"] != seed or result["device"] != device:
        raise ValueError("Unexpected seed or device")
    expected = {row["id"]: row["label"] for row in eval_rows}
    evidence = result["predictions"]
    ids = [row["id"] for row in evidence]
    if len(ids) != len(expected) or len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError("Prediction IDs do not match evaluation records")
    for row in evidence:
        if row["true"] != expected[row["id"]] or row["pred"] not in (0, 1, 2):
            raise ValueError("Invalid prediction evidence")
        probs = row["probabilities"]
        if (len(probs) != 3 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probs)
                or abs(sum(probs) - 1) > 1e-4
                or row["pred"] != max(range(3), key=lambda i: probs[i])):
            raise ValueError("Invalid prediction probabilities")
    if device.startswith("cuda"):
        if not result["hardware"]["gpu"]:
            raise ValueError("CUDA hardware not recorded")
        peaks = result["gpu_peak_allocated_mib"]
        if peaks["evaluation"] is None or (method != "baseline" and peaks["train"] is None):
            raise ValueError("CUDA peak memory measurements missing")
    if method == "qlora" and "NF4" not in (result.get("quantization") or ""):
        raise ValueError("QLoRA must use actual NF4 quantization")
    if method != "baseline" and result["optimizer_steps"] != (
            math.ceil(stats["train"] / result["protocol"]["batch_size"]) *
            result["protocol"]["epochs"]):
        raise ValueError("Training did not cover all requested examples and epochs")


def verify_protocol(reference, result):
    """Allow method / weighting differences only; other recorded settings must match."""
    for key in ("model", "model_revision", "data", "protocol",
                "device", "dtype", "hardware", "versions"):
        if reference[key] != result[key]:
            raise ValueError(f"Incomparable experiment: {key}")


def evidence_metrics(evidence, excluded=frozenset()):
    rows = [row for row in evidence if row["id"] not in excluded]
    return classification_metrics([row["true"] for row in rows],
                                  [row["pred"] for row in rows])


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def summary_row(seed, name, metrics, result=None):
    row = {
        "seed": seed, "variant": name, "scope": "pilot_excluded",
        "n": metrics["n"], "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"], "balanced_accuracy": metrics["balanced_accuracy"],
        "minority_macro_f1": metrics["minority_macro_f1"],
        "bearish_f1": metrics["per_class"]["bearish"]["f1-score"],
        "bullish_f1": metrics["per_class"]["bullish"]["f1-score"],
        "neutral_f1": metrics["per_class"]["neutral"]["f1-score"],
        "collapsed": metrics["collapsed"],
        "trainable_parameters": None, "trainable_pct": None,
        "train_seconds": None, "gpu_train_peak_allocated_mib": None,
        "gpu_train_peak_reserved_mib": None, "gpu_eval_peak_allocated_mib": None,
        "latency_p50_ms": None, "latency_p95_ms": None, "gpu": None,
        "examples_per_second": None, "benchmark_scope": None,
    }
    if result is not None:
        seconds = result["train_seconds"]
        row.update(
            trainable_parameters=result["trainable_parameters"],
            trainable_pct=result["trainable_pct"], train_seconds=seconds,
            gpu_train_peak_allocated_mib=result["gpu_peak_allocated_mib"]["train"],
            gpu_train_peak_reserved_mib=result["gpu_peak_reserved_mib"]["train"],
            gpu_eval_peak_allocated_mib=result["gpu_peak_allocated_mib"]["evaluation"],
            latency_p50_ms=result["latency_ms"]["p50"],
            latency_p95_ms=result["latency_ms"]["p95"], gpu=result["hardware"]["gpu"],
            benchmark_scope="full evaluation / full training (not pilot-excluded timing)",
            examples_per_second=(result["data"]["train"] * result["protocol"]["epochs"] / seconds
                                 if seconds > 0 else None),
        )
    return row


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    fields = ("accuracy", "macro_f1", "balanced_accuracy", "minority_macro_f1",
              "gpu_train_peak_allocated_mib", "latency_p50_ms", "examples_per_second")
    groups = {}
    for row in rows:
        groups.setdefault(row["variant"], []).append(row)
    out = []
    for variant, group in groups.items():
        entry = {"variant": variant, "seeds": len(group),
                 "collapse_runs": sum(r["collapsed"] for r in group)}
        for field in fields:
            values = [r[field] for r in group if r[field] is not None]
            entry[field + "_mean"] = statistics.mean(values) if values else None
            entry[field + "_sample_sd"] = statistics.stdev(values) if len(values) > 1 else None
        out.append(entry)
    return out


def run_study(args):
    import torch
    from .data import load_splits
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a GPU runtime; no CPU substitution.")
    if args.device.startswith("cuda") and args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bfloat16; use --dtype float32")
    if args.device == "cpu" and args.dtype != "float32":
        raise ValueError("Use float32 for CPU")
    root = Path(args.output)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Choose a new empty output directory")
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "config": vars(args), "completed": [],
                "note": "Pilot exclusion uses the old 90 evaluation IDs; no hyperparameter selection on final scores."}
    write_json(root / "manifest.json", manifest)
    combined = []
    try:
        _, pilot, _ = load_splits(args.data_dir, PILOT_TRAIN_LIMIT, PILOT_EVAL_LIMIT, PILOT_SEED)
        excluded = {row["id"] for row in pilot}
        if len(excluded) != PILOT_EVAL_LIMIT:
            raise ValueError("Could not recreate the old 90-record pilot evaluation")
        for seed in args.seeds:
            train, ev, stats = load_splits(args.data_dir, 0, 0, seed)
            train_ids = {r["id"] for r in train}
            eval_ids = {r["id"] for r in ev}
            if train_ids & eval_ids or not excluded <= eval_ids:
                raise ValueError("Data overlap or pilot IDs not in official cleaned evaluation")
            weights = class_weights([row["label"] for row in train])
            seed_dir = root / f"seed_{seed}"
            seed_dir.mkdir()
            write_json(seed_dir / "data_audit.json", {
                "stats": stats, "inverse_frequency_weights": dict(zip(LABELS, weights)),
                "pilot_excluded_ids": sorted(excluded), "pilot_excluded_n": len(ev)-len(excluded),
            })
            majority = Counter(row["label"] for row in train).most_common(1)[0][0]
            traditional = [("majority", [majority] * len(ev))]
            # A strong, inexpensive non-LLM baseline fitted only on training rows.
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                LogisticRegression(class_weight="balanced", max_iter=1000,
                                                   random_state=seed))
            clf.fit([r["text"] for r in train], [r["label"] for r in train])
            traditional.append(("tfidf_balanced", clf.predict([r["text"] for r in ev]).tolist()))
            for name, predictions in traditional:
                evidence = [{"id": r["id"], "true": r["label"], "pred": int(p)}
                            for r, p in zip(ev, predictions)]
                m = evidence_metrics(evidence, excluded)
                write_json(seed_dir / f"{name}.json", {"all_cleaned": evidence_metrics(evidence),
                           "pilot_excluded": m, "predictions": evidence})
                combined.append(summary_row(seed, name, m))
            reference = None
            for name, method, weighted, command in commands(args, seed):
                print("RUN", seed, name, flush=True)
                run_dir = seed_dir / name
                run_dir.mkdir()
                with (run_dir / "run.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, text=True, bufsize=1)
                    assert process.stdout is not None
                    for line in process.stdout:
                        log.write(line)
                        if not line.startswith("step ") or line.startswith("step 5:"):
                            print(line, end="", flush=True)
                    if process.wait():
                        raise RuntimeError(f"{name} failed; see {run_dir / 'run.log'}")
                result = json.loads((run_dir / "metrics.json").read_text())
                verify_result(result, method, weighted, stats, ev, args.device, seed)
                if reference is None:
                    reference = result
                else:
                    verify_protocol(reference, result)
                m = evidence_metrics(result["predictions"], excluded)
                write_json(run_dir / "analysis.json", {"all_cleaned": evidence_metrics(result["predictions"]),
                                                       "pilot_excluded": m})
                combined.append(summary_row(seed, name, m, result))
                manifest["completed"].append({"seed": seed, "variant": name})
                write_json(root / "manifest.json", manifest)
                write_csv(root / "partial_summary.csv", combined)
            print(f"Completed seed {seed}", flush=True)
        write_csv(root / "summary.csv", combined)
        write_csv(root / "aggregate.csv", aggregate(combined))
        manifest["status"] = "completed"
        write_json(root / "manifest.json", manifest)
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        write_json(root / "manifest.json", manifest)
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--data-dir")
    p.add_argument("--model-dir")
    p.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                   help="Float32 default avoids unstable FP16 optimizer updates on T4; BF16 optional")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-length", type=int, default=160)
    p.add_argument("--latency-samples", type=int, default=100)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--include-full", action="store_true",
                   help="Optional weighted full fine-tuning baseline; needs more VRAM")
    p.add_argument("--dry-run", action="store_true", help="Print commands without loading data/models")
    return p


def main():
    p = parser()
    a = p.parse_args()
    if (len(set(a.seeds)) != len(a.seeds) or any(s < 0 or s >= 2**32 - 1 for s in a.seeds)
            or min(a.epochs, a.batch_size, a.rank, a.alpha, a.max_length,
                   a.latency_samples, a.threads) < 1
            or not math.isfinite(a.lr) or a.lr <= 0):
        p.error("Use distinct valid seeds and positive numeric settings")
    if a.dry_run:
        print(json.dumps({str(seed): list(commands(a, seed)) for seed in a.seeds}, indent=2))
        return
    run_study(a)


if __name__ == "__main__":
    main()
