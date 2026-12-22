"""Project 3 extension: LoRA fine-tuning on multi-turn split chats.

Each training row of train.csv becomes one chat. The standard task prompt is split into k
user turns (k drawn at random from --train-turns) exactly as the evaluation does. For every
turn but the last the target reply is a short acknowledgement; for the last turn the target
is the verified step-by-step working from Project 2 (make_trace) ending in FINAL: <answer>.
The loss is the cross-entropy on assistant tokens only.

The adapter starts from the Project 2 adapter (--init-adapter), which solves the task in a
single turn, or from a fresh LoRA when --init-adapter is "none". After every epoch the
adapter is saved and scored on validation rows with greedy decoding; the best epoch is
copied to <output>/adapter.

Example:
    python train_multiturn.py --seed 0 --output runs/mt_seed0
"""
import argparse
import csv
import json
import math
import random
import shutil
import time
from argparse import Namespace
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import FINAL_REQUEST, set_seed, split_task
from multiturn_eval import MODEL, pick_device, run_condition
from reward import messages
from train_pipeline import make_trace

ACK = "Noted. Please send the rest of the task."
A_START = "<|im_start|>assistant\n"
A_END = "<|im_end|>"


def build_chat(row, k):
    """One training chat: the task in k user turns, acknowledgements, then the worked answer."""
    pieces = split_task(messages(row["expression"])[0]["content"], k)
    if k > 1:
        pieces[-1] = pieces[-1] + " " + FINAL_REQUEST
    chat = []
    for j, piece in enumerate(pieces):
        chat.append({"role": "user", "content": piece})
        reply = ACK if j < k - 1 else make_trace(row["expression"], int(row["answer"]))
        chat.append({"role": "assistant", "content": reply})
    return chat


def encode(tok, chat):
    """Token ids for the whole chat, and labels that are -100 everywhere except assistant replies."""
    text = tok.apply_chat_template(chat, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    labels = [-100] * len(ids)
    pos = 0
    while True:
        start = text.find(A_START, pos)
        if start < 0:
            break
        start += len(A_START)
        end = text.find(A_END, start) + len(A_END)
        for j, (a, b) in enumerate(enc["offset_mapping"]):
            if a >= start and b <= end:
                labels[j] = ids[j]
        pos = end
    return ids, labels


def collate(tok, examples, device):
    """Right-pad a list of (ids, labels) to one batch."""
    width = max(len(ids) for ids, _ in examples)
    input_ids, labels, mask = [], [], []
    for ids, lab in examples:
        pad = width - len(ids)
        input_ids.append(ids + [tok.pad_token_id] * pad)
        labels.append(lab + [-100] * pad)
        mask.append([1] * len(ids) + [0] * pad)
    as_tensor = lambda x: torch.tensor(x, dtype=torch.long, device=device)
    return as_tensor(input_ids), as_tensor(mask), as_tensor(labels)


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True, help="new folder for this run")
    p.add_argument("--init-adapter", default="/home/hs6259/P2/exp_grpo3_hardfocus/adapter", help="adapter to start from, or 'none' for a fresh LoRA")
    p.add_argument("--rank", type=int, default=7, help="LoRA rank when --init-adapter is none (q, k, v, o projections)")
    p.add_argument("--train-data", type=Path, default=here / "train.csv")
    p.add_argument("--val-data", type=Path, default=here / "validation.csv")
    p.add_argument("--n-train", type=int, default=1800, help="training rows used per epoch")
    p.add_argument("--train-turns", default="1,2,4,5,8,10", help="numbers of turns sampled for training chats")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=float, default=0.05, help="fraction of steps with linear warm-up")
    p.add_argument("--val-n", type=int, default=40, help="validation rows (from the start of the file) scored after each epoch")
    p.add_argument("--val-turns", default="3,12")
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()

    if args.output.exists():
        raise SystemExit(f"{args.output} already exists. Choose a new --output.")
    args.output.mkdir(parents=True)
    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    rng = random.Random(args.seed)
    device, _ = pick_device()
    train_turns = [int(t) for t in args.train_turns.split(",")]
    val_turns = [int(t) for t in args.val_turns.split(",")]

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="sdpa").to(device)
    if args.init_adapter.lower() == "none":
        cfg = LoraConfig(task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        model = get_peft_model(base, cfg)
    else:
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
    params = [q for q in model.parameters() if q.requires_grad]
    n_params = sum(q.numel() for q in params)
    print(f"seed={args.seed} device={device} trainable LoRA parameters={n_params:,}", flush=True)

    with args.train_data.open(newline="") as f:
        train_rows = list(csv.DictReader(f))
    rng.shuffle(train_rows)
    train_rows = train_rows[: args.n_train]
    with args.val_data.open(newline="") as f:
        val_rows = list(csv.DictReader(f))[: args.val_n]

    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(args.warmup * total_steps))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def lr_at(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    log_path = args.output / "train_log.csv"
    with log_path.open("w", newline="") as f:
        csv.writer(f).writerow(["step", "epoch", "loss", "lr", "seconds"])
    eval_args = Namespace(batch=args.val_n, temperature=0.0, max_new_tokens=128)
    t0 = time.monotonic()
    step, window, epochs_info = 0, [], []

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train_rows[:]
        rng.shuffle(order)
        examples = [encode(tok, build_chat(r, rng.choice(train_turns))) for r in order]
        for i in range(0, len(examples), args.batch):
            input_ids, mask, labels = collate(tok, examples[i : i + args.batch], device)
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            loss = model(input_ids=input_ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            window.append(loss.item())
            if step % 10 == 0 or step == total_steps:
                mean_loss = sum(window) / len(window)
                window = []
                secs = time.monotonic() - t0
                with log_path.open("a", newline="") as f:
                    csv.writer(f).writerow([step, epoch, round(mean_loss, 5), f"{lr_at(step - 1):.2e}", round(secs, 1)])
                print(f"step {step}/{total_steps} epoch {epoch} loss {mean_loss:.4f} seconds {secs:.0f}", flush=True)

        model.save_pretrained(str(args.output / f"epoch{epoch}"))
        model.eval()
        val = {}
        for t in val_turns:
            records = run_condition(model, tok, device, val_rows, t, eval_args)
            val[t] = sum(r["correct"] for r in records) / len(records)
        mean_val = sum(val.values()) / len(val)
        epochs_info.append({"epoch": epoch, "val_accuracy_by_turns": val, "val_mean": mean_val, "seconds": round(time.monotonic() - t0, 1)})
        print(f"epoch {epoch} validation (greedy, n={len(val_rows)}): {val} mean {mean_val:.2%}", flush=True)

    best = max(epochs_info, key=lambda e: e["val_mean"])
    shutil.copytree(args.output / f"epoch{best['epoch']}", args.output / "adapter")
    summary = {
        "model": MODEL,
        "seed": args.seed,
        "init_adapter": args.init_adapter,
        "lora_parameters": n_params,
        "n_train": len(train_rows),
        "train_turns": train_turns,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "warmup": args.warmup,
        "schedule": "linear warm-up then cosine decay",
        "optimizer": "AdamW, weight decay 0, gradient clipping 1.0",
        "steps": step,
        "device": device,
        "val_n": len(val_rows),
        "val_turns": val_turns,
        "epochs_info": epochs_info,
        "best_epoch": best["epoch"],
        "train_seconds": round(time.monotonic() - t0, 1),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Best epoch {best['epoch']} (validation mean {best['val_mean']:.2%}) copied to {args.output / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
