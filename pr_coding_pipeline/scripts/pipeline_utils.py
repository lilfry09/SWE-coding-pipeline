#!/usr/bin/env python3
"""Shared helpers for the PR coding pipeline scripts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, Optional


def iter_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[warn] skip malformed json at line {line_no}: {path}")


def safe_text(x: object) -> str:
    if isinstance(x, str):
        return x.strip()
    return ""


def safe_int(x: object, default: int = 0) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def ensure_parent_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def repo_slug(repo: str) -> str:
    text = safe_text(repo) or "unknown_repo"
    return text.replace("/", "__")


def stable_hash(text: str, algo: str = "sha1") -> str:
    raw = text.encode("utf-8")
    if algo == "md5":
        return hashlib.md5(raw).hexdigest()
    if algo == "sha256":
        return hashlib.sha256(raw).hexdigest()
    return hashlib.sha1(raw).hexdigest()


def split_train_val(uid: str, val_ratio: float) -> str:
    h = int(hashlib.md5(uid.encode("utf-8")).hexdigest(), 16)
    bucket = (h % 10000) / 10000.0
    return "val" if bucket < val_ratio else "train"


def shorten(text: str, limit: int) -> str:
    text = safe_text(text)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n...[truncated]"


def patch_total_chars(files: list[Dict]) -> int:
    total = 0
    for f in files:
        total += len(safe_text((f or {}).get("patch")))
    return total


def patch_hunk_count(files: list[Dict]) -> int:
    count = 0
    for f in files:
        patch = safe_text((f or {}).get("patch"))
        # Each hunk header has the form "@@ -x,y +a,b @@", containing "@@" twice.
        # Counting "@@" directly would double the real hunk count.
        # Instead, match hunk header lines reliably.
        for line in patch.splitlines():
            if line.startswith("@@ "):
                count += 1
    return count


def json_dumps_pretty(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


def extract_json_object(text: str) -> Optional[Dict]:
    text = safe_text(text)
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return None

    candidate = text[start : end + 1]
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def build_openai_chat_url(base_url: str) -> str:
    base = safe_text(base_url).rstrip("/")
    if not base:
        raise ValueError("base_url is required for OpenAI-compatible requests")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def openai_compatible_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 700,
    timeout_sec: int = 120,
) -> str:
    url = build_openai_chat_url(base_url)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTPError {e.code}: {detail[:500]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"URLError: {e}") from e

    data = json.loads(raw)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"missing choices in response: {raw[:500]}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"missing content in response: {raw[:500]}")
    return content.strip()


def load_api_key(env_name: str) -> str:
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise EnvironmentError(f"{env_name} is required")
    return value
