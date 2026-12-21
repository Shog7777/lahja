"""Prompt-only comparison: Qwen3-4B with the list of intents and no training.

Needs a llama.cpp server (see README). The JSON schema only allows the 77 real intents, so every
reply is a valid label. Runs on a fixed random sample because each question takes about a second.
"""

import argparse
import json
import time

import httpx

from lahja import data
from lahja.metrics import score

PROMPT = """You label customer messages sent to a bank, written in any Arabic dialect.
Reply with the one intent that fits the message best. The intents are:
{labels}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--per-test", type=int, default=300)
    args = ap.parse_args()

    frames, labels = data.load()
    schema = {
        "type": "object",
        "properties": {"intent": {"type": "string", "enum": labels}},
        "required": ["intent"],
        "additionalProperties": False,
    }
    system = PROMPT.format(labels="\n".join(f"- {name}" for name in labels))
    out = {"model": "qwen3-4b-zero-shot", "sample_per_test": args.per_test, "tests": {}}
    with httpx.Client(timeout=120) as http:
        for name in data.TESTS:
            rows = frames[name].sample(min(args.per_test, len(frames[name])), random_state=0)
            started, guesses = time.time(), []
            for text in rows["text"]:
                r = http.post(
                    args.url,
                    json={
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": text},
                        ],
                        "temperature": 0,
                        "max_tokens": 80,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "intent", "strict": True, "schema": schema},
                        },
                    },
                )
                r.raise_for_status()
                try:
                    guesses.append(json.loads(r.json()["choices"][0]["message"]["content"])["intent"])
                except (json.JSONDecodeError, KeyError):
                    guesses.append("")
            out["tests"][name] = score(rows["label"], guesses) | {
                "seconds_per_message": round((time.time() - started) / len(rows), 2)
            }
            print(name, out["tests"][name], flush=True)
    (data.ROOT / "results" / "qwen3-4b-zero-shot.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
