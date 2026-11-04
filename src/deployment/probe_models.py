"""Probe the model server directly (through the tunnel or on the VM): vLLM and the SigLIP scorer.

    python src/deployment/probe_models.py [--vllm http://localhost:8001] [--scorer http://localhost:8003]

Reads MODEL_API_KEY from .env. Scores the committed sample dish photo against three gate prompts
and asks vLLM for a tiny structured answer, so each half can be debugged on its own.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_env() -> dict[str, str]:
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.split("#")[0].strip()
    return env


def call(url: str, body: dict | None, key: str, timeout: float = 120.0) -> tuple[int, dict | str, float]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            status = r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read().decode(), e.code
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, str(e), time.perf_counter() - t0
    try:
        return status, json.loads(raw), time.perf_counter() - t0
    except json.JSONDecodeError:
        return status, raw[:500], time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm", default="http://localhost:8001")
    ap.add_argument("--scorer", default="http://localhost:8003")
    args = ap.parse_args()
    key = os.environ.get("MODEL_API_KEY") or load_env().get("MODEL_API_KEY", "")
    img = (ROOT / "reports/ms2/sample/dish_photo.jpg").read_bytes()
    b64 = base64.b64encode(img).decode()
    ok = True

    print("== scorer /health")
    print(call(f"{args.scorer}/health", None, key)[1])
    print("== scorer /v1/score: gate prompts on the dish photo")
    gate = ["a photo of a restaurant menu, a printed list of dishes with prices",
            "a photo of a plate of food, a dish or a meal", "a photo of something else"]
    status, body, dt = call(f"{args.scorer}/v1/score", {"image_b64": b64, "texts": gate}, key)
    if isinstance(body, dict) and "p_choice" in body:
        print(status, "p(menu, food, other) =", [round(x, 3) for x in body["p_choice"]], f"{body['timing_ms']} ms server, {dt:.2f}s total")
    else:
        print(status, body, f"{dt:.2f}s")
    ok &= status == 200

    print("== vllm /v1/models")
    status, body, dt = call(f"{args.vllm}/v1/models", None, key)
    print(status, [m.get("id") for m in body.get("data", [])] if isinstance(body, dict) else body)
    ok &= status == 200
    print("== vllm structured answer about the dish photo")
    schema = {"type": "object", "properties": {"dish": {"type": "string"}, "ingredients": {"type": "array", "items": {"type": "string"}}},
              "required": ["dish", "ingredients"]}
    status, body, dt = call(f"{args.vllm}/v1/chat/completions", {
        "model": load_env().get("VLLM_MODEL", "qwen3.5-4b"), "temperature": 0, "max_tokens": 120,
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                                                  {"type": "text", "text": "Name the dish and list its visible ingredients as JSON."}]}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "Dish", "schema": schema}},
        "chat_template_kwargs": {"enable_thinking": False},
    }, key)
    content = body["choices"][0]["message"]["content"] if isinstance(body, dict) and "choices" in body else body
    print(status, content, f"{dt:.2f}s")
    ok &= status == 200
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
