"""Frozen baseline, attention LoRA, and genuine bitsandbytes NF4 QLoRA."""
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
TARGETS = ["q_proj", "v_proj"]

def quantize_cpu_nf4(model, compute_dtype):
    """Native bitsandbytes CPU conversion, rather than the legacy HF CPU gate.

    Quantize every transformer linear projection except the tied LM head,
    using the same NF4 and nested quantization settings as the CUDA path.
    """
    import torch
    import bitsandbytes as bnb
    count = 0
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, torch.nn.Linear) or name == "lm_head":
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        quantized = bnb.nn.Linear4bit(
            layer.in_features, layer.out_features, bias=layer.bias is not None,
            compute_dtype=compute_dtype, compress_statistics=True, quant_type="nf4")
        quantized.weight = bnb.nn.Params4bit(
            layer.weight.detach().cpu(), requires_grad=False,
            compress_statistics=True, quant_type="nf4", module=quantized)
        if layer.bias is not None:
            quantized.bias = torch.nn.Parameter(layer.bias.detach().cpu(), requires_grad=False)
        quantized = quantized.to("cpu")
        if quantized.weight.quant_state is None:
            raise RuntimeError(f"NF4 conversion did not initialize {name}")
        setattr(parent, attr, quantized)
        count += 1
    if not count:
        raise RuntimeError("No linear projections found for NF4 conversion")
    model.is_loaded_in_4bit = True  # identify actual quantized modules for PEFT dispatch
    return model

def setup(method, model_dir=None, device="cpu", dtype="float32", rank=8, alpha=16, attach_adapter=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    source = str(model_dir) if model_dir else MODEL_ID
    revision = {} if model_dir else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    compute_dtype = getattr(torch, dtype)
    kwargs = {"torch_dtype": compute_dtype, **revision, "trust_remote_code": False}
    if method == "qlora" and device.startswith("cuda"):
        # True 4-bit NF4 weights and nested quantization. Never silently fall back to FP32.
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype,
        )
        kwargs["device_map"] = {"": device}
    model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
    model.config.use_cache = False
    if method != "qlora":
        model.to(device)
    else:
        import bitsandbytes as bnb
        if device == "cpu":
            model = quantize_cpu_nf4(model, compute_dtype)
        if not any(isinstance(m, bnb.nn.Linear4bit) for m in model.modules()):
            raise RuntimeError("QLoRA requested but no genuine Linear4bit layers loaded")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if method in ("lora", "qlora") and attach_adapter:
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=alpha,
            lora_dropout=0.05, bias="none", target_modules=TARGETS,
        ))
        trainable, total = model.get_nb_trainable_parameters()
    elif method in ("baseline", "lora", "qlora"):
        model.requires_grad_(False)
        trainable, total = 0, sum(p.numel() for p in model.parameters())
    elif method == "full":
        model.requires_grad_(True)
        trainable = total = sum(p.numel() for p in model.parameters())
    else:
        raise ValueError("Unknown method")
    return tokenizer, model, int(trainable), int(total)

def batch(rows, tokenizer, device):
    import torch
    width = max(len(r["input_ids"]) for r in rows)
    input_ids, masks = [], []
    for row in rows:
        seq = row["input_ids"]
        pad = width-len(seq)
        input_ids.append([tokenizer.pad_token_id]*pad + seq)
        masks.append([0]*pad + [1]*len(seq))
    attention = torch.tensor(masks, dtype=torch.long, device=device)
    positions = (attention.cumsum(-1)-1).clamp_min(0)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": attention, "position_ids": positions,
    }, torch.tensor([r["label"] for r in rows], dtype=torch.long, device=device)

def choice_logits(model, features, ids):
    """Only last-token vocabulary logits, restricted to three option tokens."""
    out = model(**features, logits_to_keep=1, use_cache=False)
    return out.logits[:, -1, ids].float()
