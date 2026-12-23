"""Multi-turn baseline for Project 3: one arithmetic task given in 1, 3, 6 or 12 user turns."""
import argparse
import csv
import random
import re
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from infer import MODEL, get_device
from reward import messages, parse_answer

TURNS = (1, 3, 6, 12)
SEEDS = (0, 1, 2)
FINAL_REQUEST = "That was the last part of the task. Now give the final answer. End your reply with a line of the form FINAL: <number>."


def load_model(adapter=None):
    """Same loading steps as main() in infer.py, which has no loader function to import."""
    device = get_device()
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, attn_implementation="sdpa").to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    model.config.use_cache = True
    return model, tok, device


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def group(units, k):
    """Join consecutive units into exactly k pieces of roughly equal length."""
    total = sum(len(u) for u in units)
    pieces, current, done = [], [], 0
    for i, unit in enumerate(units):
        current.append(unit)
        done += len(unit)
        units_left = len(units) - i - 1
        pieces_left = k - len(pieces) - 1
        if pieces_left == 0:
            continue
        if units_left == pieces_left or done >= total * (len(pieces) + 1) / k:
            pieces.append(" ".join(current))
            current = []
    pieces.append(" ".join(current))
    return pieces


def split_task(text, k):
    """Split text into k pieces at sentence boundaries, or at word boundaries when it has fewer than k sentences."""
    if k == 1:
        return [text]
    units = [s for s in re.split("(?<=[.?]) +", text.strip()) if s]
    if len(units) < k:
        units = text.split()
    if len(units) < k:
        raise ValueError(f"Cannot split {len(units)} words into {k} turns: {text}")
    return group(units, k)


def generate(model, tok, device, chats, args):
    """One batched reply per chat, built like the generation call in infer.py."""
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
    inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
    if args.temperature > 0:
        sampling = {"do_sample": True, "temperature": args.temperature}
    else:
        sampling = {"do_sample": False}
    ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id, use_cache=True, **sampling)
    gen_ids = ids[:, inputs["input_ids"].shape[1] :]
    return tok.batch_decode(gen_ids, skip_special_tokens=True)


def run_condition(model, tok, device, rows, turns, args):
    """Accuracy when each task is given over this many user turns, with the full chat history kept."""
    correct = 0
    with torch.inference_mode():
        for i in range(0, len(rows), args.batch):
            batch = rows[i : i + args.batch]
            plans = []
            for r in batch:
                pieces = split_task(messages(r["expression"])[0]["content"], turns)
                if turns > 1:
                    pieces[-1] = pieces[-1] + " " + FINAL_REQUEST
                plans.append(pieces)
            chats = [[] for _ in batch]
            for t in range(turns):
                for chat, pieces in zip(chats, plans):
                    chat.append({"role": "user", "content": pieces[t]})
                replies = generate(model, tok, device, chats, args)
                for chat, reply in zip(chats, replies):
                    chat.append({"role": "assistant", "content": reply})
            for r, chat in zip(batch, chats):
                correct += int(parse_answer(chat[-1]["content"]) == int(r["answer"]))
    return correct / len(rows)


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Accuracy of Qwen2.5-0.5B when one task is split over several user turns.")
    p.add_argument("--n", type=int, default=100, help="number of validation examples")
    p.add_argument("--data", type=Path, default=here / "validation.csv")
    p.add_argument("--output", type=Path, default=here / "baseline_results.csv")
    p.add_argument("--adapter", type=Path, default=None, help="optional LoRA adapter folder; the default is the base model")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.7, help="0 means greedy decoding as in infer.py, where seeds change nothing")
    args = p.parse_args()

    with args.data.open(newline="") as f:
        rows = list(csv.DictReader(f))[: args.n]
    model, tok, device = load_model(args.adapter)

    results = []
    for seed in SEEDS:
        for turns in TURNS:
            set_seed(seed)
            acc = run_condition(model, tok, device, rows, turns, args)
            results.append({"turns": turns, "seed": seed, "n": len(rows), "accuracy": round(acc, 4)})
            print(f"turns={turns} seed={seed} n={len(rows)} accuracy={acc:.2%}", flush=True)
    for turns in TURNS:
        accs = [r["accuracy"] for r in results if r["turns"] == turns]
        print(f"turns={turns} mean accuracy over {len(accs)} seeds: {sum(accs) / len(accs):.2%}")

    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["turns", "seed", "n", "accuracy"])
        w.writeheader()
        w.writerows(results)
    print(f"Saved {len(results)} rows to {args.output}")


if __name__ == "__main__":
    main()
