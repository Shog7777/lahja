"""The two neural classifiers: a fine-tuned Arabic BERT and a small LLM with LoRA."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

os.environ.setdefault("USE_HUB_KERNELS", "0")  # do not let transformers fetch extra code from the hub
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


@dataclass(frozen=True)
class Recipe:
    base: str
    epochs: int
    batch: int
    lr: float
    lora: bool = False
    max_len: int = 64


RECIPES = {
    "camelbert": Recipe("CAMeL-Lab/bert-base-arabic-camelbert-mix", epochs=4, batch=32, lr=3e-5),
    "qwen-lora": Recipe("Qwen/Qwen3-0.6B", epochs=3, batch=16, lr=2e-4, lora=True),
}


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build(recipe: Recipe, labels: list[str]):
    tok = AutoTokenizer.from_pretrained(recipe.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        recipe.base,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)},
        # The LoRA base is frozen, so half precision is enough and saves memory.
        dtype=torch.bfloat16 if recipe.lora else torch.float32,
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id
    if recipe.lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                task_type="SEQ_CLS",
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            ),
        )
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    return tok, model.to(device())


def batches(tok, texts, labels=None, batch=32, max_len=64, shuffle=False, generator=None):
    rows = list(zip(texts, labels if labels is not None else [0] * len(texts), strict=True))

    def collate(items):
        enc = tok(
            [t for t, _ in items], padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        )
        enc["labels"] = torch.tensor([y for _, y in items])
        return enc

    return DataLoader(rows, batch_size=batch, shuffle=shuffle, collate_fn=collate, generator=generator)


def fit(tok, model, recipe: Recipe, train, val, epochs: int | None = None, seed: int = 0, log=print) -> dict:
    """Train and keep the weights of the best validation epoch. `train`/`val` are (texts, label ids)."""
    epochs = epochs or recipe.epochs
    gen = torch.Generator().manual_seed(seed)
    loader = batches(tok, *train, recipe.batch, recipe.max_len, shuffle=True, generator=gen)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=recipe.lr, weight_decay=0.01)
    steps = len(loader) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    use_amp = device() == "cuda"
    best, best_state, history, started = -1.0, None, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            batch = {k: v.to(device()) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            total += loss.item()
        acc = float((predict(tok, model, val[0], recipe).argmax(1) == np.asarray(val[1])).mean())
        history.append({"epoch": epoch, "loss": round(total / len(loader), 4), "val_accuracy": round(acc, 4)})
        log(history[-1], f"{time.time() - started:.0f}s", flush=True)
        if acc > best:
            best = acc
            best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best_state:
                p.copy_(best_state[n].to(p.device))
    return {
        "history": history,
        "minutes": round((time.time() - started) / 60, 1),
        "trainable_parameters": sum(p.numel() for p in params),
        "parameters": sum(p.numel() for p in model.parameters()),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_amp else None,
    }


@torch.inference_mode()
def predict(tok, model, texts, recipe: Recipe, batch: int = 128) -> np.ndarray:
    """Class probabilities, one row per text."""
    model.eval()
    out = []
    for enc in batches(tok, list(texts), batch=batch, max_len=recipe.max_len):
        enc.pop("labels")
        enc = {k: v.to(device()) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device() == "cuda"):
            logits = model(**enc).logits
        out.append(logits.float().softmax(-1).cpu().numpy())
    return np.concatenate(out)
