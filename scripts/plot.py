"""Draw docs/results.png and docs/saudi_curve.png, and print the results table for the README."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lahja import data

MODELS = {
    "qwen3-4b-zero-shot": ("Qwen3-4B, prompt only", "#a8a29e"),
    "tfidf-svm": ("TF-IDF + linear SVM", "#d6a24a"),
    "qwen-lora": ("Qwen3-0.6B + LoRA", "#5b8fb9"),
    "camelbert": ("CAMeLBERT fine-tuned", "#0f5c57"),
}
NAMES = {
    "msa": "MSA",
    "palestinian": "Palestinian",
    "saudi": "Saudi",
    "moroccan": "Moroccan",
    "tunisian": "Tunisian",
}


def load(name: str) -> dict:
    return json.loads((data.ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7e5e4", linewidth=0.8)
    ax.set_axisbelow(True)


def bars() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=160)
    width = 0.2
    print("| Model | " + " | ".join(NAMES.values()) + " |\n|---|" + "---|" * len(NAMES))
    for i, (key, (label, color)) in enumerate(MODELS.items()):
        tests = load(key)["tests"]
        acc = [100 * tests[t]["accuracy"] for t in NAMES]
        err = [
            [a - 100 * tests[t]["accuracy_95"][0] for a, t in zip(acc, NAMES, strict=True)],
            [100 * tests[t]["accuracy_95"][1] - a for a, t in zip(acc, NAMES, strict=True)],
        ]
        x = [n + (i - 1.5) * width for n in range(len(NAMES))]
        ax.bar(
            x,
            acc,
            width * 0.92,
            color=color,
            label=label,
            yerr=err,
            error_kw={"lw": 0.8, "ecolor": "#44403c"},
        )
        for xi, a in zip(x, acc, strict=True):
            ax.text(xi, 2, f"{a:.0f}", ha="center", fontsize=8, color="white" if i > 1 else "#1c1917")
        print(f"| {label} | " + " | ".join(f"{a:.1f}" for a in acc) + " |")
    ax.set_xticks(range(len(NAMES)), [f"{v}\n{'not in training' if k in data.UNSEEN else 'in training'}" for k, v in NAMES.items()])  # fmt: skip
    ax.set_ylabel("Accuracy, %")
    ax.set_ylim(0, 100)
    style(ax)
    ax.legend(frameon=False, ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(data.ROOT / "docs" / "results.png")


def curve() -> None:
    s = load("saudi_curve")["summary"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    x = [r["per_intent"] for r in s]
    for key, color in (("msa", "#a8a29e"), ("palestinian", "#5b8fb9"), ("saudi", "#0f5c57")):
        y = [100 * r[key] for r in s]
        ax.plot(x, y, color=color, marker="o", lw=2)
        ax.annotate(NAMES[key], (x[-1], y[-1]), xytext=(8, -3), textcoords="offset points", color=color)
    ax.set_xticks(x)
    ax.set_xlim(-0.5, max(x) * 1.18)
    ax.set_xlabel("Labelled Saudi messages per intent")
    ax.set_ylabel("Accuracy, %")
    style(ax)
    fig.tight_layout()
    fig.savefig(data.ROOT / "docs" / "saudi_curve.png")


if __name__ == "__main__":
    bars()
    curve()
