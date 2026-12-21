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


def tests_of(key: str) -> dict:
    """Test scores; for CAMeLBERT the mean of its three seeds."""
    tests = load(key)["tests"]
    if key == "camelbert":
        runs = [tests, *(load(f"camelbert-seed{i}")["tests"] for i in (1, 2))]
        tests = {t: tests[t] | {"accuracy": sum(r[t]["accuracy"] for r in runs) / 3} for t in tests}
        for t in NAMES:
            print(f"  seeds, {t}: " + ", ".join(f"{100 * r[t]['accuracy']:.1f}" for r in runs))
    return tests


def bars() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=160)
    width = 0.2
    table = []
    for i, (key, (label, color)) in enumerate(MODELS.items()):
        tests = tests_of(key)
        acc = [100 * tests[t]["accuracy"] for t in NAMES]
        x = [n + (i - 1.5) * width for n in range(len(NAMES))]
        ax.bar(x, acc, width * 0.92, color=color, label=label)
        for xi, a in zip(x, acc, strict=True):
            ax.text(xi, a + 1, f"{a:.0f}", ha="center", fontsize=8.5, color="#44403c")
        table.append(f"| {label} | " + " | ".join(f"{a:.1f}" for a in acc) + " |")
    print("| Accuracy, % | " + " | ".join(NAMES.values()) + " |\n|---|" + "---|" * len(NAMES))
    print("\n".join(table))
    ax.set_xticks(range(len(NAMES)), [f"{v}\n{'not in training' if k in data.UNSEEN else 'in training'}" for k, v in NAMES.items()])  # fmt: skip
    ax.set_ylabel("Accuracy, %")
    ax.set_ylim(0, 100)
    style(ax)
    ax.legend(frameon=False, ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(data.ROOT / "docs" / "results.png")


def curve() -> None:
    s = load("saudi_curve")["summary"]
    shots = sorted(int(k) for k in s if k.isdigit())
    acc = [100 * s[str(k)]["accuracy"] for k in shots]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    ax.fill_between(
        shots,
        [100 * s[str(k)]["lowest"] for k in shots],
        [100 * s[str(k)]["highest"] for k in shots],
        color="#0f5c57",
        alpha=0.15,
        lw=0,
    )
    ax.plot(shots, acc, color="#0f5c57", marker="o", lw=2)
    for x, y in zip(shots, acc, strict=True):
        ax.annotate(
            f"{y:.1f}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", color="#0f5c57"
        )
    control = 100 * s["control"]["accuracy"]
    ax.axhline(control, color="#a8a29e", ls="--", lw=1.4)
    ax.text(max(shots), control - 0.25, f"same training time, no Saudi messages: {control:.1f}", ha="right", va="top", color="#57534e", fontsize=9)  # fmt: skip
    ax.set_xticks(shots)
    ax.set_ylim(min(control, *acc) - 2, max(acc) + 2)
    ax.set_xlabel("Labelled Saudi messages per intent")
    ax.set_ylabel("Accuracy on unseen Saudi messages, %")
    style(ax)
    fig.tight_layout()
    fig.savefig(data.ROOT / "docs" / "saudi_curve.png")


if __name__ == "__main__":
    bars()
    curve()
