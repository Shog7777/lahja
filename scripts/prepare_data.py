"""Download ArBanking77 and write the cleaning report (results/data.json)."""

import json
import urllib.request

from lahja import data


def main() -> None:
    data.RAW.mkdir(parents=True, exist_ok=True)
    for name in [*data.FILES.values(), data.CORPUS]:
        target = data.RAW / name
        if not target.exists():
            urllib.request.urlretrieve(data.SOURCE + name, target)
    raw = {n: data.read(n) for n in data.FILES}
    sources = data.source_ids()
    groups = {n: set(raw[n]["text"].map(data.key).map(sources.get).dropna()) for n in ("train", "val", "msa")}
    _, report = data.clean(raw)
    frames, labels = data.load()
    report["intents"] = len(labels)
    report["share_of_source_questions_also_in_train"] = {
        n: round(len(groups[n] & groups["train"]) / len(groups[n]), 4) for n in ("val", "msa")
    }
    report["our_split"] = {"train": len(frames["train"]), "val": len(frames["val"])}
    (data.ROOT / "results" / "data.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
