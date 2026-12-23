"""Reproducible SFT warm-start, GRPO RLVR training, and greedy evaluation for Project 2."""

import argparse
import ast
import csv
import inspect
import json
import operator
import re
import time
from pathlib import Path

from reward import INVALID, arithmetic_reward, messages, parse_answer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_CAP = 1_000_000

LORA_PRESETS = {
    "qv8": (["q_proj", "v_proj"], 8),
    "qv14": (["q_proj", "v_proj"], 14),
    "qkvo7": (["q_proj", "k_proj", "v_proj", "o_proj"], 7),
    "qvmlp2": (["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"], 2),
    "all1": (
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        1,
    ),
}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}


def get_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError("Select a CUDA or MPS GPU runtime.")


def load_base(padding_side="left"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device()
    if device == "cuda":
        bf16 = torch.cuda.get_device_capability()[0] >= 8
        dtype = torch.bfloat16 if bf16 else torch.float16
    else:
        bf16 = True
        dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side=padding_side)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=dtype, attn_implementation="sdpa"
    ).to(device)
    return model, tok, bf16, device


def _mul_steps(a, b, mode="full"):
    """Return step-by-step multiplication lines using place-value decomposition."""
    sa, sb = abs(a), abs(b)
    if mode == "two_step":
        if sb < 10 or sb % 10 == 0:
            return [f"{a} * {b} = {a * b}"]
        bt, bo = (sb // 10) * 10, sb % 10
        if b < 0:
            bt, bo = -bt, -bo
        p1, p2 = a * bt, a * bo
        return [f"{a} * {bt} = {p1}", f"{a} * {bo} = {p2}", f"{p1} + {p2} = {a * b}"]

    if sa < 10 and sb < 10:
        return [f"{a} * {b} = {a * b}"]
    if sb >= 10 and sb % 10 != 0:
        bt, bo = (sb // 10) * 10, sb % 10
        if b < 0:
            bt, bo = -bt, -bo
        s1 = _mul_steps(a, bt, mode="full")
        s2 = _mul_steps(a, bo, mode="full")
        return s1 + s2 + [f"{a * bt} + {a * bo} = {a * b}"]
    if sa >= 10 and sa % 10 != 0:
        at, ao = (sa // 10) * 10, sa % 10
        if a < 0:
            at, ao = -at, -ao
        return [
            f"{at} * {b} = {at * b}",
            f"{ao} * {b} = {ao * b}",
            f"{at * b} + {ao * b} = {a * b}",
        ]
    return [f"{a} * {b} = {a * b}"]


def make_trace(expr, ans, mode="full"):
    """Build a verified step-by-step trace from a training expression and label."""
    nums = [int(x) for x in re.findall(r"\d+", expr)]
    pat = re.sub(r"\d+", "N", expr)
    if pat in ("N + N", "N - N"):
        steps = [f"{expr} = {ans}"]
    elif pat == "N * N":
        steps = _mul_steps(nums[0], nums[1], mode=mode)
    elif pat == "N + N * N":
        a, b, c = nums
        steps = _mul_steps(b, c, mode=mode) + [f"{a} + {b * c} = {ans}"]
    elif pat == "N * N - N":
        a, b, c = nums
        steps = _mul_steps(a, b, mode=mode) + [f"{a * b} - {c} = {ans}"]
    elif pat == "(N - N) * N":
        a, b, c = nums
        diff = a - b
        steps = [f"{a} - {b} = {diff}"] + _mul_steps(diff, c, mode=mode)
    else:
        raise ValueError(f"Unsupported expression pattern: {pat}")
    out = "\n".join(steps + [f"FINAL: {ans}"])
    assert parse_answer(out) == ans, f"Trace mismatch for {expr}: {out}"
    return out


def _eval_simple_step(lhs):
    """Evaluate a simple integer binary expression 'A op B' safely via AST."""
    node = ast.parse(lhs, mode="eval").body
    if not isinstance(node, ast.BinOp) or type(node.op) not in _BIN_OPS:
        return None
    if not (isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant)):
        return None
    if not (isinstance(node.left.value, int) and isinstance(node.right.value, int)):
        return None
    return _BIN_OPS[type(node.op)](node.left.value, node.right.value)


def shaped_reward(completions, answer, **kwargs):
    """RLVR reward: 1.0 exact, 0.1 valid format, +0.15 if intermediate steps are all valid."""
    texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
    rewards = []
    step_re = re.compile(r"^\s*(-?\d+\s*[+\-*]\s*-?\d+)\s*=\s*(-?\d+)\s*$")
    for text, gold in zip(texts, answer):
        pred = parse_answer(text)
        if pred == int(gold):
            rewards.append(1.0)
            continue
        if pred == INVALID:
            rewards.append(0.0)
            continue
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()][:-1]
        step_matches = [step_re.match(ln) for ln in lines]
        valid_steps = 0
        all_ok = len(lines) > 0
        for m in step_matches:
            if m is None:
                all_ok = False
                break
            val = _eval_simple_step(m.group(1))
            if val is None or val != int(m.group(2)):
                all_ok = False
                break
            valid_steps += 1
        rewards.append(0.25 if (all_ok and valid_steps > 0) else 0.1)
    return rewards


def _peak_stats(device, start, n_params, extra):
    import torch

    if device == "cuda":
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        gpu_name = torch.cuda.get_device_name()
    else:
        peak_gib = torch.mps.driver_allocated_memory() / 2**30
        gpu_name = "Apple MPS"
    stats = {
        "trainable_parameters": n_params,
        "seconds": time.monotonic() - start,
        "peak_allocated_gib": peak_gib,
        "gpu": gpu_name,
    }
    stats.update(extra)
    return stats


def _save_single_adapter(model, tok, out_dir):
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "peft_config") and "ref" in model.peft_config:
        model.delete_adapter("ref")
    if hasattr(model, "set_adapter"):
        model.set_adapter("default")
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))


def run_sft(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(a.seed)
    model, tok, bf16, device = load_base(padding_side="right")
    target_modules, rank = LORA_PRESETS[a.preset]
    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=2 * rank,
        target_modules=target_modules,
        lora_dropout=0.0,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    if not bf16:
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"SFT Trainable parameters ({a.preset}): {n:,}")
    assert 0 < n <= PARAM_CAP

    with open(a.data, newline="") as f:
        rows = list(csv.DictReader(f))
    records = [
        {
            "prompt": messages(r["expression"]),
            "completion": [
                {
                    "role": "assistant",
                    "content": make_trace(
                        r["expression"], int(r["answer"]), mode=a.trace_mode
                    ),
                }
            ],
        }
        for r in rows
    ]
    ds = Dataset.from_list(records).shuffle(seed=a.seed)

    sig = inspect.signature(SFTConfig.__init__).parameters
    cfg_kw = dict(
        output_dir=str(a.output),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        warmup_steps=15,
        lr_scheduler_type="cosine",
        bf16=bf16,
        fp16=(device == "cuda" and not bf16),
        max_length=256,
        packing=False,
        dataloader_pin_memory=(device == "cuda"),
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=a.seed,
    )
    if "completion_only_loss" in sig:
        cfg_kw["completion_only_loss"] = True
    if a.steps > 0:
        cfg_kw["max_steps"] = a.steps
    cfg = SFTConfig(**cfg_kw)

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        processing_class=tok,
        train_dataset=ds,
    )
    start = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    _save_single_adapter(model, tok, a.output)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = _peak_stats(
        device,
        start,
        n,
        {
            "stage": "sft",
            "preset": a.preset,
            "target_modules": target_modules,
            "rank": rank,
            "trace_mode": a.trace_mode,
            "epochs": a.epochs,
            "lr": a.lr,
            "seed": a.seed,
        },
    )
    (a.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


def run_grpo(a):
    import random
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(a.seed)
    rng = random.Random(a.seed)
    model, tok, bf16, device = load_base(padding_side="left")

    if a.init_adapter:
        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
        lora_info = {"init_adapter": str(a.init_adapter)}
    else:
        target_modules, rank = LORA_PRESETS[a.preset]
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=rank,
                lora_alpha=2 * rank,
                target_modules=target_modules,
                lora_dropout=0.0,
                bias="none",
            ),
        )
        lora_info = {"preset": a.preset, "target_modules": target_modules, "rank": rank}

    if not bf16:
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"GRPO Trainable parameters: {n:,}")
    assert 0 < n <= PARAM_CAP

    with open(a.data, newline="") as f:
        rows = list(csv.DictReader(f))

    if a.mix == "hard_focus":
        easy = [r for r in rows if r["difficulty"] == "easy"]
        med = [r for r in rows if r["difficulty"] == "medium"]
        hard = [r for r in rows if r["difficulty"] == "hard"]
        rows = easy[:150] + med * 2 + hard * 4
        rng.shuffle(rows)
    elif a.mix == "curriculum":
        order = {"easy": 0, "medium": 1, "hard": 2}
        rows = sorted(rows, key=lambda r: (order[r["difficulty"]], rng.random()))
    else:
        rng.shuffle(rows)

    ds = Dataset.from_list(
        [{"prompt": messages(r["expression"]), "answer": int(r["answer"])} for r in rows]
    )
    reward_fn = shaped_reward if a.reward == "shaped" else arithmetic_reward

    sig = inspect.signature(GRPOConfig.__init__).parameters
    cfg_kwargs = dict(
        output_dir=str(a.output),
        max_steps=a.steps,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        num_generations=a.num_generations,
        max_completion_length=a.max_comp_len,
        learning_rate=a.lr,
        warmup_steps=15,
        lr_scheduler_type="cosine",
        temperature=a.temp,
        top_p=1.0,
        top_k=None,
        beta=a.beta,
        loss_type="grpo",
        num_iterations=1,
        fp16=(device == "cuda" and not bf16),
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_pin_memory=(device == "cuda"),
        use_vllm=False,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=a.seed,
    )
    if "max_prompt_length" in sig:
        cfg_kwargs["max_prompt_length"] = 128
    cfg = GRPOConfig(**cfg_kwargs)

    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        processing_class=tok,
        reward_funcs=reward_fn,
        train_dataset=ds,
    )
    start = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    _save_single_adapter(model, tok, a.output)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = _peak_stats(
        device,
        start,
        n,
        {
            "stage": "grpo",
            "steps": a.steps,
            "lr": a.lr,
            "beta": a.beta,
            "temp": a.temp,
            "num_generations": a.num_generations,
            "max_comp_len": a.max_comp_len,
            "reward": a.reward,
            "mix": a.mix,
            "seed": a.seed,
            **lora_info,
        },
    )
    (a.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


def run_predict(a):
    import torch
    from peft import PeftModel

    model, tok, _, device = load_base(padding_side="left")
    n_trainable = 0
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter))
        adapter_params = sum(
            p.numel() for name, p in model.named_parameters() if "lora_" in name
        )
        assert 0 < adapter_params <= PARAM_CAP, f"Cap exceeded: {adapter_params}"
        n_trainable = adapter_params
        print(f"Loaded adapter {a.adapter} (LoRA params: {n_trainable:,})")

    model.eval()
    model.config.use_cache = True
    with open(a.data, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[: a.limit]

    preds, traces = [], []
    max_gen_tokens = 0
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(rows), a.batch):
            batch = rows[i : i + a.batch]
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
                max_new_tokens=a.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            gen_ids = ids[:, inputs["input_ids"].shape[1] :]
            texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for r, g, t in zip(batch, gen_ids, texts):
                tok_len = int((g != tok.pad_token_id).sum().item())
                max_gen_tokens = max(max_gen_tokens, tok_len)
                pred = parse_answer(t)
                preds.append({"id": r["id"], "answer": pred})
                traces.append(
                    {
                        "id": r["id"],
                        "expression": r["expression"],
                        "difficulty": r.get("difficulty", ""),
                        "completion": t,
                        "prediction": pred,
                        "gen_tokens": tok_len,
                    }
                )

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(preds)
    a.output.with_suffix(".jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in traces)
    )
    elapsed = time.monotonic() - start
    n_invalid = sum(p["answer"] == INVALID for p in preds)
    metrics = {
        "n": len(preds),
        "invalid": n_invalid,
        "max_gen_tokens": max_gen_tokens,
        "seconds": elapsed,
        "lora_params": n_trainable,
    }
    if rows and "answer" in rows[0]:
        for level in ("all", "easy", "medium", "hard"):
            pairs = [
                (r, p)
                for r, p in zip(rows, preds)
                if level == "all" or r["difficulty"] == level
            ]
            if pairs:
                acc = sum(int(r["answer"]) == p["answer"] for r, p in pairs) / len(pairs)
                metrics[level] = acc
                print(f"{level}: {acc:.2%} (n={len(pairs)})")
    print(f"invalid: {n_invalid}, max_gen_tokens: {max_gen_tokens}, elapsed: {elapsed:.1f}s")
    a.output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved {len(preds)} predictions to {a.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("sft")
    s.add_argument("--data", type=Path, default=Path("train.csv"))
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--preset", choices=sorted(LORA_PRESETS), default="qkvo7")
    s.add_argument("--trace-mode", choices=["full", "two_step"], default="full")
    s.add_argument("--epochs", type=float, default=3.0)
    s.add_argument("--steps", type=int, default=-1)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--grad-accum", type=int, default=2)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--seed", type=int, default=42)

    g = sub.add_parser("grpo")
    g.add_argument("--data", type=Path, default=Path("train.csv"))
    g.add_argument("--output", type=Path, required=True)
    g.add_argument("--init-adapter", type=Path)
    g.add_argument("--preset", choices=sorted(LORA_PRESETS), default="qkvo7")
    g.add_argument("--reward", choices=["starter", "shaped"], default="shaped")
    g.add_argument("--mix", choices=["uniform", "hard_focus", "curriculum"], default="hard_focus")
    g.add_argument("--steps", type=int, default=150)
    g.add_argument("--batch", type=int, default=2)
    g.add_argument("--grad-accum", type=int, default=6)
    g.add_argument("--num-generations", type=int, default=6)
    g.add_argument("--max-comp-len", type=int, default=128)
    g.add_argument("--lr", type=float, default=1e-5)
    g.add_argument("--beta", type=float, default=0.02)
    g.add_argument("--temp", type=float, default=0.9)
    g.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("predict")
    e.add_argument("--data", type=Path, default=Path("validation.csv"))
    e.add_argument("--adapter", type=Path)
    e.add_argument("--output", type=Path, default=Path("predictions.csv"))
    e.add_argument("--batch", type=int, default=16)
    e.add_argument("--max-new-tokens", type=int, default=128)
    e.add_argument("--limit", type=int, default=0)

    args = p.parse_args()
    {"sft": run_sft, "grpo": run_grpo, "predict": run_predict}[args.mode](args)
