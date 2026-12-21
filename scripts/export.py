"""Export the fine-tuned model to ONNX with 8-bit weights and check what that costs in accuracy.

Writes models/lahja-onnx (used by the API) and results/export.json.
"""

import json
import shutil
import time

import numpy as np
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification

from lahja import data
from lahja.predict import Classifier

SAMPLE = 1000  # messages per split, enough to see a loss of about one point


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main() -> None:
    src, out = data.ROOT / "models" / "camelbert", data.ROOT / "models" / "lahja-onnx"
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(src, attn_implementation="eager").eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    ids = torch.randint(5, 100, (2, 12))
    full = out / "full.onnx"
    torch.onnx.export(
        Logits(model),
        (ids, torch.ones_like(ids)),
        str(full),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "length"},
            "attention_mask": {0: "batch", 1: "length"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(full, out / "model.onnx", weight_type=QuantType.QInt8, per_channel=True)
    threshold = json.loads(
        (data.ROOT / "results" / "review_threshold_camelbert.json").read_text(encoding="utf-8")
    )
    config = {"labels": labels, "threshold": threshold["threshold"]}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy(src / "tokenizer.json", out)

    frames, _ = data.load()
    clf, report = Classifier(out), {}
    # Written by train.py in the same row order as `frames`.
    before = pd.read_csv(data.ROOT / "results" / "camelbert_predictions.csv")
    for name in ("msa", "saudi"):
        rows = frames[name].sample(SAMPLE, random_state=0)
        old = before[before["split"] == name].reset_index(drop=True).loc[rows.index]
        assert (old["label"].to_numpy() == rows["label"].to_numpy()).all()
        texts = rows["text"].tolist()
        guess = [
            labels[i] for k in range(0, SAMPLE, 50) for i in clf.probabilities(texts[k : k + 50]).argmax(1)
        ]
        report[name] = {
            "sample": SAMPLE,
            "int8_accuracy": round(float(np.mean(np.array(guess) == rows["label"].to_numpy())), 4),
            "original_accuracy": round(float((old["label"] == old["predicted"]).mean()), 4),
        }
    clf(["تجربة"])
    times = []
    for text in frames["saudi"]["text"].head(200):
        t = time.perf_counter()
        clf([text])
        times.append(1000 * (time.perf_counter() - t))
    report["cpu_ms_per_message"] = {"median": round(float(np.median(times)), 1), "p95": round(float(np.percentile(times, 95)), 1)}  # fmt: skip
    report["size_mb"] = {
        "full": round(full.stat().st_size / 1e6),
        "int8": round((out / "model.onnx").stat().st_size / 1e6),
    }
    full.unlink()
    (data.ROOT / "results" / "export.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
