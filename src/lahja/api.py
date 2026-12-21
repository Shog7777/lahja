"""HTTP API: POST /predict with up to 64 messages."""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import __version__, predict

app = FastAPI(title="Lahja", version=__version__)
Message = Annotated[str, Field(min_length=1, max_length=1000)]


class Messages(BaseModel):
    texts: list[Message] = Field(min_length=1, max_length=64)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/predict")
def label(body: Messages) -> list[dict]:
    return predict.default()(body.texts)
