"""Project 3 evaluation: accuracy when one arithmetic task is split over several user turns.

Runs one method (the base model, or the base model plus a LoRA adapter) on a slice of a
labelled CSV, for each number of turns and each sampling seed, with the same protocol as
baseline.py: the task prompt is split into k pieces, each piece is sent as a user turn,
the model replies after every turn, the full chat history is kept, and only the last
reply is scored with the strict FINAL: parser from reward.py.

Differences from baseline.py: it also runs on CPU (float32), it records every final reply
in a JSONL file for qualitative analysis, it appends each finished condition to the CSV
at once, and it refuses to overwrite an existing results file.

Example:
    python multiturn_eval.py --method base --start 100 --n 60 --output results_test_base.csv
    python multiturn_eval.py --method mt_lora --adapter "runs/mt_seed{seed}/adapter" \
        --start 100 --n 60 --output results_test_mt_lora.csv
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import FINAL_REQUEST, generate, set_seed, split_task
from reward import INVALID, messages, parse_answer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FIELDS = ["method", "turns", "seed", "n", "accuracy", "invalid", "seconds"]


def pick_device():
    """CUDA when there is one, otherwise CPU. Returns the device and the dtype to load in."""
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def load_model(adapter=None):
    """Load Qwen2.5-0.5B-Instruct, with an optional LoRA adapter merged into the weights."""
    device, dtype = pick_device()
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, attn_implementation="sdpa").to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.eval()
    model.config.use_cache = True
    return model, tok, device


def build_pieces(expression, turns):
    """The user turns for one task: the standard prompt split into `turns` pieces."""
    pieces = split_task(messages(expression)[0]["content"], turns)
    if turns > 1:
        pieces[-1] = pieces[-1] + " " + FINAL_REQUEST
    return pieces


def run_condition(model, tok, device, rows, turns, args):
    """Chat with the model for `turns` user turns per task. Returns one record per task."""
    records = []
    with torch.inference_mode():
        for i in range(0, len(rows), args.batch):
            batch = rows[i : i + args.batch]
            plans = [build_pieces(r["expression"], turns) for r in batch]
            chats = [[] for _ in batch]
            for t in range(turns):
                for chat, pieces in zip(chats, plans):
                    chat.append({"role": "user", "content": pieces[t]})
                replies = generate(model, tok, device, chats, args)
                for chat, reply in zip(chats, replies):
                    chat.append({"role": "assistant", "content": reply})
            for r, chat in zip(batch, chats):
                pred = parse_answer(chat[-1]["content"])
                records.append(
                    {
                        "id": r["id"],
                        "expression": r["expression"],
                        "difficulty": r.get("difficulty", ""),
                        "answer": int(r["answer"]),
                        "prediction": pred,
                        "correct": int(pred == int(r["answer"])),
                        "first_reply": chat[1]["content"],
                        "final_reply": chat[-1]["content"],
                    }
                )
    return records


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, help="label written to the CSV, for example base, p2_adapter or mt_lora")
    p.add_argument("--adapter", default=None, help="LoRA adapter folder; '{seed}' in the path is replaced by the seed")
    p.add_argument("--data", type=Path, default=here / "validation.csv")
    p.add_argument("--start", type=int, default=0, help="first row of the data file to use")
    p.add_argument("--n", type=int, default=100, help="number of rows to use")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--turns", default="1,3,6,12")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="continue an unfinished results file instead of stopping")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.7, help="0 means greedy decoding")
    p.add_argument("--threads", type=int, default=0, help="CPU threads for torch; 0 keeps the default")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    seeds = [int(s) for s in args.seeds.split(",")]
    turn_counts = [int(t) for t in args.turns.split(",")]
    samples_path = args.output.with_name(args.output.stem + "_samples.jsonl")

    done = set()
    if args.output.exists():
        if not args.resume:
            raise SystemExit(f"{args.output} already exists. Choose a new --output, or pass --resume to continue it.")
        with args.output.open(newline="") as f:
            done = {(int(r["turns"]), int(r["seed"])) for r in csv.DictReader(f)}
    else:
        with args.output.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    with args.data.open(newline="") as f:
        rows = list(csv.DictReader(f))[args.start : args.start + args.n]
    print(f"method={args.method} rows {args.start}..{args.start + len(rows) - 1} of {args.data.name} device={pick_device()[0]}", flush=True)

    per_seed_adapter = bool(args.adapter) and "{seed}" in args.adapter
    model = tok = device = None
    if not per_seed_adapter:
        model, tok, device = load_model(args.adapter)

    for seed in seeds:
        if all((t, seed) in done for t in turn_counts):
            continue
        if per_seed_adapter:
            model, tok, device = load_model(args.adapter.format(seed=seed))
        for turns in turn_counts:
            if (turns, seed) in done:
                continue
            set_seed(seed)
            t0 = time.monotonic()
            records = run_condition(model, tok, device, rows, turns, args)
            secs = time.monotonic() - t0
            acc = sum(r["correct"] for r in records) / len(records)
            invalid = sum(r["prediction"] == INVALID for r in records) / len(records)
            row = {
                "method": args.method,
                "turns": turns,
                "seed": seed,
                "n": len(records),
                "accuracy": round(acc, 4),
                "invalid": round(invalid, 4),
                "seconds": round(secs, 1),
            }
            with args.output.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
            with samples_path.open("a") as f:
                for r in records:
                    f.write(json.dumps({"method": args.method, "turns": turns, "seed": seed, **r}) + "\n")
            print(f"method={args.method} turns={turns} seed={seed} n={len(records)} accuracy={acc:.2%} invalid={invalid:.2%} seconds={secs:.0f}", flush=True)
    print(f"Finished. Results in {args.output}, replies in {samples_path}", flush=True)


if __name__ == "__main__":
    main()
