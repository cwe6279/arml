#!/usr/bin/env python3
"""Fine-tune a small model on the ARML distill set with QLoRA (step 2 of the fine-tune).

The data is datagen/finetune/{train,val}.jsonl: chat examples whose last message is the
assistant turn to learn. Each example is rendered the way llama.cpp will prompt the model at
benchmark time: the chat template over every message but the last, with the generation prompt
and thinking off, then the target turn and the end-of-turn token. Only the target's tokens
count toward the loss.

    python finetune/train_qlora.py prepare                  # check the data and masking (tokenizer only)
    python finetune/train_qlora.py train                    # QLoRA on one GPU
    torchrun --nproc_per_node 2 finetune/train_qlora.py train   # or both GPUs, one copy each
    python finetune/train_qlora.py check --adapter runs/qwen3-8b-arml/adapter   # quick score on val
    python finetune/train_qlora.py check                    # the same score for the base model
    python finetune/train_qlora.py merge --adapter runs/qwen3-8b-arml/adapter --out runs/qwen3-8b-arml/merged

`check` is a quick check on held-out turns, not the benchmark. The benchmark score (step 3)
comes from bench/native_vs_arml.py on the merged model as a GGUF, with the same llama.cpp build
and flags as the base model's run.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                    # the arml package, for `check`
DATA = ROOT / "datagen" / "finetune"
END = "<|im_end|>"                               # Qwen's end of turn; falls back to eos_token


# ── data ────────────────────────────────────────────────────────────────────
def load(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def prompt_text(tok, messages) -> str:
    """The prompt for the last assistant turn, as the server renders it with thinking off."""
    return tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def encode(tok, example, max_len: int):
    """input_ids and labels for one example, or None if it is longer than max_len.
    The prompt and the target are tokenized apart, as at inference, where the model continues
    a tokenized prompt."""
    msgs = example["messages"]
    assert msgs[-1]["role"] == "assistant", "the last message must be the turn to learn"
    end = END if END in tok.get_vocab() else tok.eos_token
    p = tok(prompt_text(tok, msgs), add_special_tokens=False)["input_ids"]
    t = tok(msgs[-1]["content"].strip() + end, add_special_tokens=False)["input_ids"]
    if len(p) + len(t) > max_len:
        return None
    return {"input_ids": p + t, "labels": [-100] * len(p) + t}


def encode_all(tok, rows, max_len: int):
    out = [e for e in (encode(tok, r, max_len) for r in rows) if e is not None]
    return out, len(rows) - len(out)


class Collator:
    """Pads a batch on the right: pad id for inputs, -100 for labels."""
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask)}


def tokenizer(model: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


# ── prepare: check the data without a GPU ──────────────────────────────────
def cmd_prepare(a):
    tok = tokenizer(a.model)
    for name in ("train", "val"):
        rows = load(DATA / f"{name}.jsonl")
        enc, dropped = encode_all(tok, rows, a.max_len)
        lens = [len(e["input_ids"]) for e in enc]
        tgt = [sum(x != -100 for x in e["labels"]) for e in enc]
        print(f"{name}: {len(enc)} examples, {dropped} over {a.max_len} tokens dropped; "
              f"tokens median {statistics.median(lens):.0f}, max {max(lens)}, total {sum(lens):,}; "
              f"target tokens median {statistics.median(tgt):.0f}, total {sum(tgt):,}")
    e = encode(tok, rows[0], a.max_len)
    cut = e["labels"].index(next(x for x in e["labels"] if x != -100))
    print("\n── end of a prompt (masked) ──\n" + tok.decode(e["input_ids"][max(0, cut - 40):cut]))
    print("── target (learned) ──\n" + tok.decode(e["input_ids"][cut:]))


# ── train ───────────────────────────────────────────────────────────────────
def cmd_train(a):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    accum = max(1, a.effective_batch // (a.batch * world))
    tok = tokenizer(a.model)
    train, d1 = encode_all(tok, load(DATA / "train.jsonl"), a.max_len)
    val, d2 = encode_all(tok, load(DATA / "val.jsonl"), a.max_len)
    if rank == 0:
        print(f"train {len(train)} (dropped {d1}), val {len(val)} (dropped {d2}); "
              f"{world} GPU(s) x batch {a.batch} x accumulation {accum} = {a.batch * world * accum}")

    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map={"": rank}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
    model.config.use_cache = False
    model.enable_input_require_grads()            # gradient checkpointing with a frozen base
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    if rank == 0:
        model.print_trainable_parameters()

    out = Path(a.out)
    args = TrainingArguments(
        output_dir=str(out), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=accum, lr_scheduler_type="cosine", warmup_ratio=0.03,
        weight_decay=0.0, max_grad_norm=1.0, bf16=True, optim="paged_adamw_8bit",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        group_by_length=True, logging_steps=10, eval_strategy="steps", eval_steps=a.eval_steps,
        save_strategy="steps", save_steps=a.eval_steps, save_total_limit=3,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", ddp_find_unused_parameters=False, remove_unused_columns=False,
        dataloader_num_workers=2, seed=a.seed)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=Collator(tok.pad_token_id), processing_class=tok)
    trainer.train(resume_from_checkpoint=a.resume or None)
    if rank == 0:
        trainer.save_model(str(out / "adapter"))   # the best checkpoint, by eval loss
        tok.save_pretrained(str(out / "adapter"))
        with open(out / "train_summary.json", "w") as f:
            json.dump({"model": a.model, "best_eval_loss": trainer.state.best_metric,
                       "best_checkpoint": trainer.state.best_model_checkpoint,
                       "log": trainer.state.log_history, "args": vars(a)}, f, indent=1)
        print(f"adapter saved to {out / 'adapter'}; best eval loss {trainer.state.best_metric}")


# ── check: a quick score on held-out turns ──────────────────────────────────
def first_action(text: str):
    """(tag, tool name, params) of the first block that is not <think>, or None."""
    from arml import parse
    for b in parse(text):
        if b.tag != "think":
            return (b.tag, getattr(b, "name", None), getattr(b, "params", None) if b.tag == "tool" else None)
    return None


def cmd_check(a):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    from arml import lint

    tok = tokenizer(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16))
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    rows = load(DATA / "val.jsonl")
    random.Random(0).shuffle(rows)
    rows = rows[:a.n]
    counts = {"clean": 0, "same block": 0, "same tool": 0, "same call": 0, "tool turns": 0}
    errors = {}
    samples = []
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        enc = tok([prompt_text(tok, r["messages"]) for r in chunk], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for r, g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            got = tok.decode(g, skip_special_tokens=True).strip()
            want = r["messages"][-1]["content"]
            issues = [x for x in lint(got) if x.level == "error"]
            for x in issues:
                errors[x.code] = errors.get(x.code, 0) + 1
            counts["clean"] += not issues
            ga, wa = first_action(got), first_action(want)
            counts["same block"] += bool(ga and wa and ga[0] == wa[0])
            if wa and wa[0] == "tool":
                counts["tool turns"] += 1
                counts["same tool"] += bool(ga and ga[0] == "tool" and ga[1] == wa[1])
                counts["same call"] += bool(ga and ga[0] == "tool" and ga[1] == wa[1] and ga[2] == wa[2])
            if len(samples) < 5 and (issues or not ga or not wa or ga[:2] != wa[:2]):
                samples.append({"want": want, "got": got})
    n, t = len(rows), max(1, counts["tool turns"])
    print(f"{a.adapter or a.model}, {n} held-out turns, thinking off, greedy")
    print(f"  clean ARML (no lint errors)   {counts['clean']}/{n}")
    print(f"  same first block as teacher   {counts['same block']}/{n}")
    print(f"  tool turns: same tool         {counts['same tool']}/{t}")
    print(f"  tool turns: same exact call   {counts['same call']}/{t}")
    print(f"  lint errors                   {errors or 'none'}")
    for s in samples:
        print("\n  teacher:", s["want"][:300], "\n  model:  ", s["got"][:300])


# ── merge: fold the adapter in, for GGUF conversion ─────────────────────────
def cmd_merge(a):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    tokenizer(a.model).save_pretrained(a.out)    # keeps the chat template for the GGUF
    print(f"merged model saved to {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B", help="base model (Hugging Face id or path)")
    ap.add_argument("--max-len", type=int, default=2048)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="check the data and the masking; needs only the tokenizer")
    t = sub.add_parser("train", help="QLoRA training")
    t.add_argument("--out", default="runs/qwen3-8b-arml")
    t.add_argument("--epochs", type=float, default=2)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16, help="LoRA rank; alpha is twice this")
    t.add_argument("--batch", type=int, default=2, help="examples per GPU per step")
    t.add_argument("--effective-batch", type=int, default=16)
    t.add_argument("--eval-steps", type=int, default=100)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", default="", help="a checkpoint directory to resume from")
    c = sub.add_parser("check", help="a quick score on held-out turns")
    c.add_argument("--adapter", default="", help="leave out to score the base model")
    c.add_argument("--n", type=int, default=150)
    c.add_argument("--batch", type=int, default=8)
    c.add_argument("--max-new", type=int, default=400)
    m = sub.add_parser("merge", help="merge the adapter into the base model")
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train, "check": cmd_check, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
