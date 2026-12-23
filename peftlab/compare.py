"""Compare completed runs only, checking that data and protocol match."""
import argparse
import csv
import json
from pathlib import Path

def compare(dirs):
    results = [json.loads((Path(d)/"metrics.json").read_text()) for d in dirs]
    if len({x["method"] for x in results}) != len(results): raise ValueError("Duplicate methods")
    ref=results[0]
    for r in results:
        if r["status"]!="completed": raise ValueError("Incomplete run")
        if r.get("class_weighted",False) != ref.get("class_weighted",False): raise ValueError("Incomparable class-weighted settings")
        for key in ("model","model_revision","data","protocol","device","dtype","hardware","versions"):
            if r[key]!=ref[key]: raise ValueError(f"Incomparable runs: {key}")
    rows=[]
    for r in results:
        rows.append({
            "method":r["method"],"accuracy":r["metrics"]["accuracy"],"macro_f1":r["metrics"]["macro_f1"],
            "trainable_parameters":r["trainable_parameters"],"trainable_pct":r["trainable_pct"],
            "train_seconds":r["train_seconds"],"gpu_train_peak_mib":r["gpu_peak_allocated_mib"]["train"],
            "gpu_eval_peak_mib":r["gpu_peak_allocated_mib"]["evaluation"],
            "cpu_process_peak_rss_mib":r["process_peak_rss_mib_linux"],
            "latency_p50_ms":r["latency_ms"]["p50"],"latency_p95_ms":r["latency_ms"]["p95"],
        })
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+");p.add_argument("--output",required=True)
    a=p.parse_args(); rows=compare(a.runs);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(out.read_text())
if __name__=="__main__":main()
