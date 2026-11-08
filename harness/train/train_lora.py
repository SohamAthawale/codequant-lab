"""LoRA / QLoRA fine-tuning. Runs INSIDE codequant/train (GPU), launched by `lab train`.

argv[1] = JSON config: base_dir, dataset, out_dir, params (validated by harness.finetune.validate_params).
Writes <out_dir>/log.jsonl (one JSON object per line: kind=start|step|eval|done|error) for the UI's live
curves, the PEFT adapter to <out_dir>/adapter, and stops cleanly if <out_dir>/STOP appears.
"""
import json
import math
import os
import random
import sys
import time
import traceback

sys.path.insert(0, "/lab")  # harness/train is mounted at /lab/harness/train
from harness.train.encode import IGNORE, encode_example  # noqa: E402

cfg = json.load(open(sys.argv[1]))
P, OUT = cfg["params"], cfg["out_dir"]
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.jsonl"), "a", buffering=1)


def emit(**kw):
    kw["t"] = round(time.time(), 3)
    LOG.write(json.dumps(kw) + "\n")


def main():
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(P["seed"])
    torch.manual_seed(P["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["base_dir"])
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = [json.loads(line) for line in open(cfg["dataset"]) if line.strip()]
    rng = random.Random(P["seed"])
    rng.shuffle(rows)
    if any(r.get("split") == "heldout" for r in rows):
        # an explicit held-out split is never trained on (the ft_heldout suite scores exactly these rows)
        eval_rows = [r for r in rows if r.get("split") == "heldout"]
        train_rows = [r for r in rows if r.get("split") != "heldout"]
    else:
        n_eval = int(round(len(rows) * P["eval_frac"])) if len(rows) >= 10 else 0
        eval_rows, train_rows = rows[:n_eval], rows[n_eval:]
    if not train_rows:
        raise ValueError("dataset has no training examples")
    enc = lambda xs: [encode_example(tok, ex, P["max_len"]) for ex in xs]  # noqa: E731
    train, evals = enc(train_rows), enc(eval_rows)
    if any(not any(label != IGNORE for label in labels[1:]) for _, labels in train + evals):
        raise ValueError("an example has no assistant tokens after truncation; increase max_len or shorten prompts")
    with open(os.path.join(OUT, "heldout.jsonl"), "w") as f:
        for ex in eval_rows:
            f.write(json.dumps(ex) + "\n")

    kw = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if P["quant"] == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(cfg["base_dir"], **kw)
    if P["quant"] == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=P["r"], lora_alpha=P["alpha"], lora_dropout=P["dropout"],
                                             target_modules=P["targets"], task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    n_batches = math.ceil(len(train) / P["batch"])
    steps_per_epoch = math.ceil(n_batches / P["grad_accum"])
    total = steps_per_epoch * P["epochs"]
    emit(kind="start", n_train_examples=len(train), n_eval_examples=len(evals), trainable_params=n_train,
         total_params=n_all, total_steps=total, params=P, gpu=torch.cuda.get_device_name(0))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=P["lr"], weight_decay=0.0)
    warm = max(1, int(total * P["warmup_frac"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    def batches(data, bs, shuffle):
        idx = list(range(len(data)))
        if shuffle:
            rng.shuffle(idx)
        for i in range(0, len(idx), bs):
            chunk = [data[j] for j in idx[i:i + bs]]
            L = max(len(x[0]) for x in chunk)
            ids = torch.full((len(chunk), L), pad, dtype=torch.long)
            lab = torch.full((len(chunk), L), IGNORE, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for k, (a, b) in enumerate(chunk):
                ids[k, :len(a)], lab[k, :len(b)], att[k, :len(a)] = torch.tensor(a), torch.tensor(b), 1
            yield ids.cuda(), att.cuda(), lab.cuda()

    def evaluate():
        if not evals:
            return None
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for ids, att, lab in batches(evals, P["batch"], False):
                out = model(input_ids=ids, attention_mask=att, labels=lab)
                k = int((lab != IGNORE).sum())
                tot, n = tot + out.loss.item() * k, n + k
        model.train()
        return tot / max(1, n)

    emit(kind="eval", epoch=0, step=0, eval_loss=evaluate())
    model.train()
    opt.zero_grad(set_to_none=True)
    step, t0, toks = 0, time.time(), 0
    for epoch in range(1, P["epochs"] + 1):
        acc_loss, micro = 0.0, 0
        for ids, att, lab in batches(train, P["batch"], True):
            if os.path.exists(os.path.join(OUT, "STOP")):
                emit(kind="stopped", step=step)
                model.save_pretrained(os.path.join(OUT, "adapter"))
                return
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            # Flush the final partial accumulation window before evaluation. Otherwise its gradients
            # spill into the next epoch, and the advertised total_steps is never reached.
            window_size = min(P["grad_accum"], n_batches - (micro // P["grad_accum"]) * P["grad_accum"])
            (out.loss / window_size).backward()
            acc_loss += out.loss.item()
            toks += int(att.sum())
            micro += 1
            if micro % P["grad_accum"] == 0 or micro == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                dt = time.time() - t0
                emit(kind="step", step=step, epoch=epoch, loss=acc_loss / window_size, lr=sched.get_last_lr()[0],
                     tokens_per_s=round(toks / max(dt, 1e-6)), vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
                acc_loss = 0.0
        emit(kind="eval", epoch=epoch, step=step, eval_loss=evaluate())
    model.save_pretrained(os.path.join(OUT, "adapter"))
    emit(kind="done", step=step, seconds=round(time.time() - t0, 1))


try:
    main()
except Exception as e:  # visible to the UI, never a silent crash
    emit(kind="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=6))
    sys.exit(1)
