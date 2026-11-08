"""Paths and config files. Everything is relative to the repo root (the directory holding compose.yaml)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

LAB_DIR = Path(os.environ.get("LAB_DIR", Path(__file__).resolve().parent.parent))
CONFIGS = LAB_DIR / "configs"
RESULTS = LAB_DIR / "results"
MODELS = LAB_DIR / "models"
DATA = LAB_DIR / "data"
LOGS = LAB_DIR / "logs"
GPU_LOCK = LAB_DIR / ".gpu.lock"
GPU_CSV = RESULTS / "gpu.csv"


def load_yaml(name: str) -> dict:
    p = CONFIGS / name
    return yaml.safe_load(p.read_text()) if p.exists() else {}


@lru_cache(maxsize=1)
def dotenv() -> dict[str, str]:
    env: dict[str, str] = {}
    p = LAB_DIR / ".env"
    if not p.exists():
        return env
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #", 1)[0].strip().strip('"').strip("'")
        env[k.strip()] = v
    return env


def api_key() -> str:
    key = os.environ.get("LLM_API_KEY") or dotenv().get("LLM_API_KEY")
    if not key:
        raise RuntimeError("LLM_API_KEY not set (.env)")
    return key


def base_url() -> str:
    return os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")
