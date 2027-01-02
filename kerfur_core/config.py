"""Configuration: one TOML file, every key optional.

Everything persistent lives under KERFUR_HOME (default ~/.kerfur). Moving
her to other hardware is copying that directory and starting the service.

    ~/.kerfur/
      core.toml          this file's settings (optional)
      secrets.env        LITELLM_MASTER_KEY=...
      memory.db          SQLite store
      state.json         affect between runs (written by the service)
      shutdown.json      clean-shutdown marker (written by the service)
      persona/
        identity.md
        voice.md
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


def kerfur_home() -> Path:
    return Path(os.environ.get("KERFUR_HOME", "~/.kerfur")).expanduser()


@dataclass
class Config:
    # --- paths ---
    home: Path
    persona_dir: Path
    memory_db_path: Path
    secrets_file: Path

    # --- server ---
    host: str = "0.0.0.0"
    port: int = 8500

    # --- context ---
    core_max_tokens: int = 500       # hard cap on the tier-1 memory slot
    core_reload_sec: float = 30.0    # how often tier-1 rows are re-read
    log_full_prompt: bool = False

    # --- conversation history ---
    history_max_turns: int = 20      # most turns put in the prompt; 0 switches history off
    history_max_tokens: int = 600    # budget for the history block (whole turns only)
    history_gap_sec: float = 1800.0  # a pause longer than this is spelled out in the prompt

    # --- memory writer (batch extraction from the conversation) ---
    memory_min_turns: int = 6            # unread turns needed for a batch; 0 switches the writer off
    memory_quiet_sec: float = 300.0      # nobody has spoken for this long before a batch runs
    memory_max_wait_sec: float = 3600.0  # fewer turns than the minimum are still read after this; 0 = never
    memory_max_batch_turns: int = 40     # most turns sent to the model in one batch
    memory_max_per_batch: int = 8        # most memories kept from one batch
    memory_retry_sec: float = 300.0      # wait after a failed batch
    memory_check_sec: float = 15.0       # how often the heartbeat asks whether a batch is due
    memory_model: str = ""               # LiteLLM alias for extraction; empty = llm_model
    memory_max_tokens: int = 700         # reply budget for the extraction call

    # --- recall (tier-2 memories searched into the prompt) ---
    recall_max_items: int = 5            # most memories recalled per wake; 0 switches recall off
    recall_max_tokens: int = 150         # budget for the recall block (whole rows only)

    # --- affect ---
    tick_rate_hz: float = 10.0       # decay step and state broadcast rate
    decay_tau_sec: float = 25.0      # seconds for a mood to fall to ~37%
    initial_mode: str = "default"
    max_llm_nudge: float = 0.5       # clamp on what consciousness may push per axis

    # --- gateway (LiteLLM, OpenAI-compatible) ---
    llm_url: str = "http://127.0.0.1:8400/v1/chat/completions"
    llm_model: str = "kerfur-consciousness"
    llm_timeout_sec: float = 30.0
    llm_max_tokens: int = 300

    # --- input limits ---
    max_address_chars: int = 500     # cap on what a text box can push into the prompt

    # --- persistence and shutdown ---
    state_persist_sec: float = 30.0      # how often affect is written to state.json
    shutdown_deadline_sec: float = 30.0  # budget for everything before the backup
    shutdown_inflight_sec: float = 10.0  # how long a reply in progress may finish
    shutdown_local_only: bool = True     # POST /shutdown only from this machine

    # --- backup ---
    backup_target: str = ""              # rsync destination, e.g. "roo@192.168.88.20:kerfur-backups"
    backup_ssh_key: str = ""             # private key for that login; empty = ssh's default
    backup_timeout_sec: float = 60.0     # whole backup, staging included
    backup_include_secrets: bool = False # copy secrets.env too


_PATH_FIELDS = {"home", "persona_dir", "memory_db_path", "secrets_file"}


def load(path: Path | None = None) -> Config:
    """Build a Config from defaults, then overlay the TOML file if present.

    The file may use flat keys or group them under any section names; the
    section names are ignored. An unknown key raises, so a typo cannot
    silently leave a default in place.
    """
    home = kerfur_home()
    cfg = Config(
        home=home,
        persona_dir=home / "persona",
        memory_db_path=home / "memory.db",
        secrets_file=home / "secrets.env",
    )
    path = path or home / "core.toml"
    if not path.exists():
        return cfg

    with open(path, "rb") as f:
        raw = tomllib.load(f)

    flat: dict = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            flat.update(value)
        else:
            flat[key] = value

    known = {f.name: f for f in fields(Config)}
    for key, value in flat.items():
        if key not in known:
            raise ValueError(f"{path}: unknown setting '{key}'")
        if key in _PATH_FIELDS:
            value = Path(str(value)).expanduser()
        else:
            default = getattr(cfg, key)
            # bool is an int in Python; keep "true" from landing in a number.
            if isinstance(default, bool) != isinstance(value, bool):
                raise ValueError(f"{path}: '{key}' has the wrong type")
            if isinstance(default, float) and isinstance(value, int):
                value = float(value)
            if not isinstance(value, type(default)):
                raise ValueError(f"{path}: '{key}' has the wrong type")
        setattr(cfg, key, value)
    return cfg
