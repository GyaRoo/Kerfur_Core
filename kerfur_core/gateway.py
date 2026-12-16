"""Gateway: one OpenAI-compatible chat completion through LiteLLM.

The core never sees a provider name. Which model answers, and what the
fallback is, are LiteLLM config. This module only knows a URL, a model
alias and a key.

`call` blocks; run it in a worker thread. It raises on any transport or
parse failure and the caller handles fail-soft.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from pathlib import Path

log = logging.getLogger("kerfur.gateway")

KEY_NAME = "LITELLM_MASTER_KEY"


def load_key(secrets_file: Path) -> str | None:
    """Gateway key: environment first, then the secrets file.

    Accepts `KEY=value` and `export KEY=value`, with or without quotes.
    """
    key = os.environ.get(KEY_NAME)
    if key:
        return key
    try:
        with open(secrets_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("export "):
                    line = line[len("export "):].lstrip()
                if line.startswith(KEY_NAME + "="):
                    value = line.split("=", 1)[1].strip().strip("'\"")
                    return value or None
    except OSError as e:
        log.warning("secrets file unreadable: %s", e)
    return None


def parse_json_reply(text: str) -> dict:
    """Parse the model's reply. Some models fence JSON even when told not to."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.startswith("json"):
            text = text[4:]
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("reply is not a JSON object")
    return result


class Gateway:
    def __init__(self, url: str, model: str, secrets_file: Path,
                 timeout_sec: float = 30.0, max_tokens: int = 300):
        self.url = url
        self.model = model
        self.secrets_file = Path(secrets_file)
        self.timeout = timeout_sec
        self.max_tokens = max_tokens
        self.api_key = load_key(self.secrets_file)
        if not self.api_key:
            log.warning("no %s in environment or secrets file; will retry on first call",
                        KEY_NAME)
        # Bookkeeping for /status.
        self.calls = 0
        self.failures = 0
        self.last_ok_ts: float | None = None
        self.last_error = ""

    def call(self, system_text: str, user_text: str) -> dict:
        self.calls += 1
        try:
            result = self._call(system_text, user_text)
        except Exception as e:
            self.failures += 1
            self.last_error = f"{type(e).__name__}: {e}"
            raise
        self.last_ok_ts = time.time()
        self.last_error = ""
        return result

    def _call(self, system_text: str, user_text: str) -> dict:
        # Late retry: a key added after startup is picked up without a restart.
        if not self.api_key:
            self.api_key = load_key(self.secrets_file)
        if not self.api_key:
            raise RuntimeError(f"no {KEY_NAME} available")

        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                # Prefix as system message: static, cacheable.
                {"role": "system", "content": system_text},
                # Suffix as user message: per call.
                {"role": "user", "content": user_text},
            ],
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return parse_json_reply(body["choices"][0]["message"]["content"])

    def status(self) -> dict:
        return {
            "url": self.url,
            "model": self.model,
            "key_loaded": bool(self.api_key),
            "calls": self.calls,
            "failures": self.failures,
            "last_ok_ts": self.last_ok_ts,
            "last_error": self.last_error,
        }
