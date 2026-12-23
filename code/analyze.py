"""Project 3 analysis: summary table and plots of accuracy against number of turns.

Reads the per-seed result files written by multiturn_eval.py (columns
method,turns,seed,n,accuracy,invalid,seconds) for validation.csv rows 100 to 149
(since test.csv has no answer column), averages over seeds, and writes the CSVs to
results/ and the plots to figures/ (both at the top of the repository):
    results_summary.csv          mean and standard deviation per method and number of turns
    plot_accuracy_vs_turns.png   accuracy against turns, one line per method, error bars = std over seeds
    plot_invalid_vs_turns.png    share of final replies with no valid FINAL: line
    plot_per_seed.png            all methods shown separately, one thin line per seed
    results_by_difficulty.csv    accuracy by task difficulty (from the *_samples.jsonl files)
    plot_difficulty.png          accuracy by task difficulty across turn counts, when sample files are present

Nothing is overwritten unless --force is given.

Example, from the top of the repository:
    python code/analyze.py results/results_test_base.csv results/results_test_mt_lora.csv results/results_test_p2_adapter.csv
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "base": "Base model (baseline)",
    "p2_adapter": "Single-turn adapter (Project 2)",
    "mt_lora": "Multi-turn LoRA (extension)",
}
COLORS = {"base": "#4c72b0", "p2_adapter": "#8c8c8c", "mt_lora": "#c44e52"}
MARKERS = {"base": "o", "p2_adapter": "s", "mt_lora": "^"}
ORDER = ["base", "p2_adapter", "mt_lora"]
SPLIT_LABEL = "validation.csv rows 100 to 149"


def read_results(paths):
    """rows[method][turns] -> list of (seed, n, accuracy, invalid)."""
    rows = defaultdict(lambda: defaultdict(list))
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                rows[r["method"]][int(r["turns"])].append(
                    (int(r["seed"]), int(r["n"]), float(r["accuracy"]), float(r["invalid"]))
                )
    return rows


def mean_std(values):
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def check_new(path, force):
    if path.exists() and not force:
        raise SystemExit(f"{path} already exists; pass --force or choose another --prefix.")


def methods_in_order(rows):
    return [m for m in ORDER if m in rows] + sorted(m for m in rows if m not in ORDER)


def line_plot(rows, index, ylabel, title, path):
    """One line per method; index 2 is accuracy, 3 is the invalid share."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in methods_in_order(rows):
        turns = sorted(rows[m])
        stats = [mean_std([v[index] * 100 for v in rows[m][t]]) for t in turns]
        ax.errorbar(
            range(len(turns)), [s[0] for s in stats], yerr=[s[1] for s in stats],
            label=LABELS.get(m, m), color=COLORS.get(m), marker=MARKERS.get(m, "o"),
            linewidth=2, capsize=4,
        )
        ax.set_xticks(range(len(turns)))
        ax.set_xticklabels([str(t) for t in turns])
    ax.set_xlabel("Number of user turns the task is split over")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-3, 103)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def per_seed_plot(rows, n, path):
    """Plot all methods with one thin line per seed."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in methods_in_order(rows):
        turns = sorted(rows[m])
        seeds = sorted({v[0] for t in turns for v in rows[m][t]})
        for i, seed in enumerate(seeds):
            ys = [next((v[2] * 100 for v in rows[m][t] if v[0] == seed), None) for t in turns]
            ax.plot(
                range(len(turns)), ys, color=COLORS.get(m), marker=MARKERS.get(m, "o"),
                linewidth=1.2, alpha=0.75, label=LABELS.get(m, m) if i == 0 else None,
            )
        ax.set_xticks(range(len(turns)))
        ax.set_xticklabels([str(t) for t in turns])
    ax.set_xlabel("Number of user turns the task is split over")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(-3, 103)
    ax.set_title(f"Every seed shown separately ({SPLIT_LABEL}, n={n})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def difficulty_table(paths):
    """acc[method][difficulty][turns] -> [correct, total] from the samples files."""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for path in paths:
        samples = Path(path).with_name(Path(path).stem + "_samples.jsonl")
        if not samples.exists():
            continue
        with open(samples) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                cell = acc[r["method"]][r.get("difficulty", "all")][int(r["turns"])]
                cell[0] += int(bool(r["correct"]))
                cell[1] += 1
    return acc


def difficulty_plot(acc, path):
    methods = methods_in_order(acc)
    levels = [d for d in ["easy", "medium", "hard"] if any(d in acc[m] for m in methods)]
    if not levels:
        return False
    fig, axes = plt.subplots(1, len(levels), figsize=(4.0 * len(levels), 4.1), sharey=True)
    if len(levels) == 1:
        axes = [axes]
    for ax, level in zip(axes, levels):
        for m in methods:
            turns = sorted(acc[m][level])
            ys = [100 * acc[m][level][t][0] / max(1, acc[m][level][t][1]) for t in turns]
            ax.plot(range(len(turns)), ys, color=COLORS.get(m), marker=MARKERS.get(m, "o"),
                    linewidth=2, label=LABELS.get(m, m))
            ax.set_xticks(range(len(turns)))
            ax.set_xticklabels([str(t) for t in turns])
        ax.set_title(f"{level} tasks")
        ax.set_xlabel("User turns")
        ax.set_ylim(-3, 103)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy (%), seeds pooled")
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"Accuracy by difficulty ({SPLIT_LABEL}, seeds pooled)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def main():
    repo = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--prefix", default="", help="text put in front of every output file name")
    p.add_argument("--results-dir", type=Path, default=repo / "results", help="where the CSV outputs go")
    p.add_argument("--figures-dir", type=Path, default=repo / "figures", help="where the PNG plots go")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    rows = read_results(a.results)
    out = lambda name: (a.results_dir if name.endswith(".csv") else a.figures_dir) / f"{a.prefix}{name}"
    targets = [out(n) for n in ["results_summary.csv", "plot_accuracy_vs_turns.png",
                                "plot_invalid_vs_turns.png", "plot_per_seed.png",
                                "results_by_difficulty.csv", "plot_difficulty.png"]]
    for t in targets:
        check_new(t, a.force)

    with open(targets[0], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "turns", "seeds", "n_per_seed", "mean_accuracy", "std_accuracy",
                    "min_accuracy", "max_accuracy", "mean_invalid"])
        for m in methods_in_order(rows):
            for t in sorted(rows[m]):
                accs = [v[2] for v in rows[m][t]]
                mean, std = mean_std(accs)
                w.writerow([m, t, len(accs), rows[m][t][0][1], f"{mean:.4f}", f"{std:.4f}",
                            f"{min(accs):.4f}", f"{max(accs):.4f}",
                            f"{statistics.mean(v[3] for v in rows[m][t]):.4f}"])
                print(f"{m:11s} turns={t:2d} accuracy={mean:7.2%} +- {std:6.2%} "
                      f"(seeds={len(accs)}, n={rows[m][t][0][1]})")

    n = next(iter(next(iter(rows.values())).values()))[0][1]
    line_plot(rows, 2, "Accuracy (%)",
              f"Accuracy vs turns ({SPLIT_LABEL}, n={n}, mean and std over seeds)", targets[1])
    line_plot(rows, 3, "Final replies without a valid FINAL: line (%)",
              f"Format failures vs turns ({SPLIT_LABEL}, n={n})", targets[2])
    per_seed_plot(rows, n, targets[3])

    acc = difficulty_table(a.results)
    if acc:
        with open(targets[4], "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "difficulty", "turns", "correct", "total", "accuracy"])
            for m in methods_in_order(acc):
                for level in sorted(acc[m]):
                    for t in sorted(acc[m][level]):
                        c, tot = acc[m][level][t]
                        w.writerow([m, level, t, c, tot, f"{c / max(1, tot):.4f}"])
        difficulty_plot(acc, targets[5])
    print("Wrote", ", ".join(str(t) for t in targets if t.exists()))


if __name__ == "__main__":
    main()