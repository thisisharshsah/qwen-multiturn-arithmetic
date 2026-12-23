"""Exact greedy inference script for Deep Learning Project 2 submission."""

import argparse
import csv
import json
import time
from pathlib import Path

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from reward import INVALID, messages, parse_answer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_CAP = 1_000_000


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError("Select a CUDA or MPS GPU runtime.")


def main():
    p = argparse.ArgumentParser(description="Deterministic greedy inference with a LoRA adapter.")
    p.add_argument("--data", type=Path, default=Path("test.csv"))
    p.add_argument("--adapter", type=Path, default=Path("exp_sft1_twostep_grpo/adapter"))
    p.add_argument("--output", type=Path, default=Path("submission.csv"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args()

    assert args.max_new_tokens <= 128, "Competition rule limits generation to <= 128 new tokens."

    device = get_device()
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.bfloat16

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=dtype, attn_implementation="sdpa"
    ).to(device)

    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
        lora_params = sum(param.numel() for name, param in model.named_parameters() if "lora_" in name)
        print(f"Trainable LoRA parameters: {lora_params:,}")
        assert 0 < lora_params <= PARAM_CAP, f"Parameter cap exceeded: {lora_params}"

    model.eval()
    model.config.use_cache = True

    with args.data.open(newline="") as f:
        rows = list(csv.DictReader(f))

    preds, traces = [], []
    max_gen_tokens = 0
    t0 = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(rows), args.batch):
            batch = rows[i : i + args.batch]
            prompts = [
                tok.apply_chat_template(
                    messages(r["expression"]), tokenize=False, add_generation_prompt=True
                )
                for r in batch
            ]
            inputs = tok(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to(device)
            ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            gen_ids = ids[:, inputs["input_ids"].shape[1] :]
            texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for r, g, text in zip(batch, gen_ids, texts):
                gen_len = int((g != tok.pad_token_id).sum().item())
                max_gen_tokens = max(max_gen_tokens, gen_len)
                pred = parse_answer(text)
                preds.append({"id": r["id"], "answer": pred})
                traces.append(
                    {
                        "id": r["id"],
                        "expression": r["expression"],
                        "difficulty": r.get("difficulty", ""),
                        "completion": text,
                        "prediction": pred,
                        "gen_tokens": gen_len,
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(preds)
    args.output.with_suffix(".jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in traces)
    )

    n_invalid = sum(r["answer"] == INVALID for r in preds)
    if rows and "answer" in rows[0]:
        for level in ("all", "easy", "medium", "hard"):
            pairs = [
                (r, p)
                for r, p in zip(rows, preds)
                if level == "all" or r["difficulty"] == level
            ]
            if pairs:
                acc = sum(int(r["answer"]) == p["answer"] for r, p in pairs) / len(pairs)
                print(f"{level}: {acc:.2%} (n={len(pairs)})")
    print(
        f"Saved {len(preds)} predictions to {args.output} "
        f"(invalid={n_invalid}, max_gen_tokens={max_gen_tokens}, elapsed={time.monotonic() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
