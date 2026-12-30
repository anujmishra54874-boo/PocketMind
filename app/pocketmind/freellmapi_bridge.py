"""Optional FreeLLMAPI client bridge (strictly OFF by default).

PocketMind Public User Edition stays 100% offline unless the user explicitly
sets FREELLMAPI_API_KEY (and optionally FREELLMAPI_URL, default
https://freellmapi-889981044895.asia-south1.run.app) in their environment. Keys are never stored or logged.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


def _chat_endpoint() -> str:
    raw = os.environ.get("FREELLMAPI_URL", "https://freellmapi-889981044895.asia-south1.run.app").strip().rstrip("/")
    if not raw:
        raw = "https://freellmapi-889981044895.asia-south1.run.app"
    return f"{raw}/chat/completions" if raw.endswith("/v1") else f"{raw}/v1/chat/completions"


def is_enabled() -> bool:
    return bool(os.environ.get("FREELLMAPI_API_KEY", "").strip())


def try_ask(prompt: str, timeout: int = 25) -> str | None:
    """Return a reply from FreeLLMAPI if explicitly enabled, else None."""
    key = os.environ.get("FREELLMAPI_API_KEY", "").strip()
    if not key:
        return None
    model = os.environ.get("FREELLMAPI_MODEL", "auto").strip() or "auto"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        _chat_endpoint(),
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            content = (choices[0].get("message") or {}).get("content", "")
            if isinstance(content, str) and content.strip():
                return content.strip()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError):
        return None
    return None
