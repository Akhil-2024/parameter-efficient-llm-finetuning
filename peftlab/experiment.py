"""Run a complete comparison, one method per process for isolated memory peaks."""
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods",nargs="+",choices=["baseline","lora","qlora","full"],default=["baseline","lora","qlora"])
    p.add_argument("--output",required=True,help="New directory for the experiment")
    p.add_argument("--model-dir");p.add_argument("--data-dir")
    p.add_argument("--device",choices=["auto","cpu","cuda:0"],default="auto")
    p.add_argument("--dtype",choices=["auto","float32","float16","bfloat16"],default="auto")
    p.add_argument("--train-limit",type=int,default=1200);p.add_argument("--eval-limit",type=int,default=600)
    p.add_argument("--epochs",type=int,default=2);p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--max-length",type=int,default=160);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--latency-samples",type=int,default=20);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--rank",type=int,default=8);p.add_argument("--alpha",type=int,default=16)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--class-weighted",action="store_true")
    a=p.parse_args(); out=Path(a.output)
    if len(set(a.methods))!=len(a.methods): p.error("Duplicate method")
    if out.exists() and any(out.iterdir()): p.error("Choose a fresh output directory")
    out.mkdir(parents=True,exist_ok=True)
    args=[]
    for field in ["model_dir","data_dir","device","dtype","train_limit","eval_limit","epochs",
                  "batch_size","max_length","threads","latency_samples","seed","rank","alpha","lr"]:
        value=getattr(a,field)
        if value is not None:args.extend(["--"+field.replace("_","-"),str(value)])
    if a.class_weighted:args.append("--class-weighted")
    for method in a.methods:
        subprocess.run([sys.executable,"-m","peftlab.run","--method",method,"--output",str(out/method),
                        "--save-model",*args],check=True)
    subprocess.run([sys.executable,"-m","peftlab.compare",*[str(out/m) for m in a.methods],
                    "--output",str(out/"comparison.csv")],check=True)
if __name__=="__main__":main()
