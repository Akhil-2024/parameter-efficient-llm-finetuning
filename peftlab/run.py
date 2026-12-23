"""Train/evaluate a single method in a fresh process; record only actual measurements."""
import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

from .data import load_splits, label_tokens, encode_rows, LABELS
from .model import setup, batch, choice_logits, MODEL_ID, MODEL_REVISION, TARGETS

def sync(device):
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)

def gpu_peak(device):
    if not device.startswith("cuda"): return None
    import torch
    return round(torch.cuda.max_memory_allocated(device) / 2**20, 2)

def gpu_reserved(device):
    if not device.startswith("cuda"): return None
    import torch
    return round(torch.cuda.max_memory_reserved(device) / 2**20, 2)

def peak_rss_linux():
    if not sys.platform.startswith("linux"): return None
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)

def metrics(y, pred):
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0,1,2], average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0,1,2]).tolist(),
        "per_class": classification_report(y, pred, labels=[0,1,2], target_names=LABELS,
                                             output_dict=True, zero_division=0),
    }

def run(args):
    import numpy as np
    import torch
    import transformers
    import peft
    import importlib.metadata as md
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto": device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    dtype = args.dtype
    if dtype == "auto":
        dtype = "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported() else (
            "float16" if device.startswith("cuda") else "float32")
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    train, ev, ds = load_splits(args.data_dir, args.train_limit, args.eval_limit, args.seed)
    print(json.dumps(ds), flush=True)
    start = time.perf_counter()
    tok, model, trainable, total = setup(args.method, args.model_dir, device, dtype, args.rank, args.alpha)
    sync(device); load_seconds = time.perf_counter()-start; load_peak = gpu_peak(device)
    ids = label_tokens(tok)
    train, ev = encode_rows(train, tok, args.max_length), encode_rows(ev, tok, args.max_length)
    train_seconds = 0.; losses = []; step = 0; train_peak = None; train_reserved = None
    if args.method != "baseline":
        if not trainable: raise RuntimeError("No trainable parameters")
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=args.lr, weight_decay=0.01)
        if device.startswith("cuda"): torch.cuda.reset_peak_memory_stats(device)
        weights = None
        if args.class_weighted:
            counts = torch.bincount(torch.tensor([r["label"] for r in train]), minlength=3).float()
            if (counts == 0).any(): raise ValueError("Class weighting needs all three labels")
            weights = (counts.sum()/(3*counts)).to(device)
        model.train(); begin = time.perf_counter()
        for epoch in range(args.epochs):
            shuffled = list(train); random.Random(args.seed + epoch).shuffle(shuffled)
            running = []
            for offset in range(0, len(shuffled), args.batch_size):
                features, labels = batch(shuffled[offset:offset+args.batch_size], tok, device)
                optimizer.zero_grad(set_to_none=True)
                logits = choice_logits(model, features, ids)
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights)
                if not torch.isfinite(loss): raise RuntimeError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                optimizer.step()
                step += 1; running.append((float(loss.detach()), len(labels)))
                if step % 5 == 0 or offset == 0:
                    print(f"step {step}: loss={float(loss.detach()):.4f}", flush=True)
            losses.append(sum(v*n for v,n in running)/sum(n for _,n in running))
        sync(device); train_seconds=time.perf_counter()-begin; train_peak=gpu_peak(device); train_reserved=gpu_reserved(device)
        del optimizer
    model.eval()
    if device.startswith("cuda"): torch.cuda.reset_peak_memory_stats(device)
    y=[]; pred=[]; evidence=[]; loglosses=[]
    with torch.inference_mode():
        for offset in range(0,len(ev),args.batch_size):
            part = ev[offset:offset+args.batch_size]
            features, labels=batch(part,tok,device)
            logits=choice_logits(model,features,ids); probs=logits.softmax(-1)
            predictions=probs.argmax(-1)
            loglosses.extend(torch.nn.functional.cross_entropy(logits,labels,reduction="none").cpu().tolist())
            y.extend(labels.cpu().tolist()); pred.extend(predictions.cpu().tolist())
            for r,p,score in zip(part,predictions.cpu().tolist(),probs.cpu().tolist()):
                evidence.append({"id":r["id"],"true":r["label"],"pred":p,"probabilities":score})
        # Same deterministic prompts for every method; timed end-to-end tokenized forward only.
        probes=ev[:min(args.latency_samples,len(ev))]
        for r in probes[:min(3,len(probes))]:
            feat,_=batch([r],tok,device); choice_logits(model,feat,ids); sync(device)
        latencies=[]
        for r in probes:
            feat,_=batch([r],tok,device); sync(device); t=time.perf_counter()
            choice_logits(model,feat,ids); sync(device); latencies.append((time.perf_counter()-t)*1000)
    eval_peak=gpu_peak(device); eval_reserved=gpu_reserved(device)
    params_pct=100*trainable/total
    result={
      "status":"completed","method":args.method,"model":MODEL_ID,"model_revision":MODEL_REVISION,
      "protocol":{"seed":args.seed,"epochs":args.epochs,"batch_size":args.batch_size,
                  "learning_rate":args.lr,"rank":args.rank,"alpha":args.alpha,"target_modules":TARGETS,
                  "dropout":0.05,"max_length":args.max_length,"label_tokens":ids,
                  "task":"3-way constrained next-token sentiment classification",
                  "test_split":"official validation after exact duplicate removal","latency_samples":len(latencies)},
      "data":ds,"device":device,"dtype":dtype,
      "hardware":{"cpu":platform.machine(),"threads":args.threads,"gpu":torch.cuda.get_device_name(device) if device.startswith("cuda") else None},
      "versions":{"python":platform.python_version(),"torch":torch.__version__,"transformers":transformers.__version__,
                  "peft":peft.__version__,"bitsandbytes":md.version("bitsandbytes")},
      "trainable_parameters":trainable,"logical_total_parameters":total,"trainable_pct":params_pct,
      "quantization":"NF4 + double quantization" if args.method=="qlora" else None,
      "quantization_backend":("native bitsandbytes CPU" if device=="cpu" else "Hugging Face bitsandbytes CUDA") if args.method=="qlora" else None,
      "class_weighted":args.class_weighted,
      "metrics":{**metrics(y,pred),"choice_log_loss":statistics.mean(loglosses)},
      "train_loss_by_epoch":losses,"optimizer_steps":step,"train_seconds":train_seconds,"model_load_seconds":load_seconds,
      "gpu_peak_allocated_mib":{"load":load_peak,"train":train_peak,"evaluation":eval_peak},
      "gpu_peak_reserved_mib":{"train":train_reserved,"evaluation":eval_reserved},
      "process_peak_rss_mib_linux":peak_rss_linux(),
      "latency_ms":{"p50":statistics.median(latencies),"p95":float(np.percentile(latencies,95)),"samples":len(latencies),
                    "scope":"single-example forward pass, excludes tokenization and model load"},
      "predictions":evidence,
    }
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    if args.save_model and args.method != "baseline":
        model.save_pretrained(out/"checkpoint"); tok.save_pretrained(out/"checkpoint")
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("method","metrics","trainable_parameters","train_seconds","latency_ms","gpu_peak_allocated_mib")},indent=2),flush=True)
    return result

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method",choices=["baseline","lora","qlora","full"],required=True)
    p.add_argument("--model-dir",default=None,help="Local copy of pinned checkpoint")
    p.add_argument("--data-dir",default=None,help="Local copies of pinned sent_train.csv and sent_valid.csv")
    p.add_argument("--output",required=True)
    p.add_argument("--device",default="auto",choices=["auto","cpu","cuda:0"])
    p.add_argument("--dtype",default="auto",choices=["auto","float32","float16","bfloat16"])
    p.add_argument("--train-limit",type=int,default=1200)
    p.add_argument("--eval-limit",type=int,default=600)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--alpha",type=int,default=16)
    p.add_argument("--max-length",type=int,default=160)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--latency-samples",type=int,default=20)
    p.add_argument("--class-weighted",action="store_true",help="Use inverse-frequency training loss weights")
    p.add_argument("--save-model",action="store_true")
    return p

def main():
    p=parser(); args=p.parse_args()
    if min(args.epochs,args.batch_size,args.rank,args.alpha,args.threads,args.latency_samples) < 1 or args.lr <= 0:
        p.error("Positive training and timing settings are required")
    run(args)

if __name__=="__main__": main()
