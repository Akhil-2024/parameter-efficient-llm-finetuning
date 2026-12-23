"""Use a previously trained adapter to classify a single message."""
import argparse
import json
from .data import LABELS, label_tokens, prompt_tokens
from .model import setup, batch, choice_logits

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("text");p.add_argument("--method",choices=["baseline","lora","qlora"],default="baseline")
    p.add_argument("--adapter",help="Directory containing adapter checkpoint")
    p.add_argument("--model-dir",default=None);p.add_argument("--device",choices=["cpu","cuda:0"],default="cpu")
    p.add_argument("--dtype",choices=["float32","float16","bfloat16"],default="float32")
    p.add_argument("--max-length",type=int,default=160)
    args=p.parse_args()
    import torch
    from peft import PeftModel
    if args.method!="baseline" and not args.adapter: p.error("--adapter required for adapted model")
    if args.method=="baseline" and args.adapter: p.error("--adapter not supported with baseline")
    torch.set_num_threads(4)
    # Prepare the correct frozen base, then load the saved adapter directly.
    tok,model,_,_=setup(args.method,args.model_dir,args.device,args.dtype,attach_adapter=False)
    if args.adapter:
        model=PeftModel.from_pretrained(model,args.adapter,is_trainable=False)
    model.eval()
    features,_=batch([{"input_ids":prompt_tokens(tok,args.text,args.max_length),"label":0}],tok,args.device)
    with torch.inference_mode():
        probs=choice_logits(model,features,label_tokens(tok)).softmax(-1)[0].cpu().tolist()
    print(json.dumps({"prediction":LABELS[max(range(3),key=lambda i:probs[i])],"probabilities":dict(zip(LABELS,probs))},indent=2))
if __name__=="__main__":main()
