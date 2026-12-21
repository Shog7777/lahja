"""Train one neural model on MSA + Palestinian, then test it on five varieties of Arabic.

python scripts/train.py camelbert
python scripts/train.py qwen-lora
"""

import argparse
import json

import pandas as pd

from lahja import data, models
from lahja.metrics import score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=models.RECIPES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="use only this many training rows (smoke test)")
    args = ap.parse_args()

    recipe = models.RECIPES[args.name]
    frames, labels = data.load()
    ids = {name: i for i, name in enumerate(labels)}
    split = {k: (f["text"].tolist(), f["label"].map(ids).tolist()) for k, f in frames.items()}
    if args.limit:
        order = frames["train"].sample(args.limit, random_state=0).index
        split["train"] = tuple([col[i] for i in order] for col in split["train"])

    models.seed_all(args.seed)
    tok, model = models.build(recipe, labels)
    out = {"model": args.name, "base": recipe.base, "seed": args.seed}
    out["training"] = models.fit(tok, model, recipe, split["train"], split["val"], seed=args.seed)
    out["tests"], preds = {}, []
    for name in ["val", *data.TESTS]:
        probs = models.predict(tok, model, split[name][0], recipe)
        guess = probs.argmax(1)
        out["tests"][name] = score(split[name][1], guess)
        print(name, out["tests"][name], flush=True)
        preds.append(
            pd.DataFrame(
                {
                    "split": name,
                    "text": split[name][0],
                    "label": [labels[i] for i in split[name][1]],
                    "predicted": [labels[i] for i in guess],
                    "confidence": probs.max(1).round(4),
                }
            )
        )
    if args.limit:
        return
    tag = args.name if args.seed == 0 else f"{args.name}-seed{args.seed}"
    results = data.ROOT / "results"
    (results / f"{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    if args.seed == 0:
        pd.concat(preds).to_csv(results / f"{tag}_predictions.csv", index=False, encoding="utf-8")
        model.save_pretrained(data.ROOT / "models" / args.name)
        tok.save_pretrained(data.ROOT / "models" / args.name)


if __name__ == "__main__":
    main()
