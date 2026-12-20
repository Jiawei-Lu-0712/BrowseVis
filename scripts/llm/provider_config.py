"""Load LLM provider credentials from config/llm_providers.yaml."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROVIDERS_PATH = ROOT / "config" / "llm_providers.yaml"
EXAMPLE_PATH = ROOT / "config" / "llm_providers.example.yaml"


@lru_cache(maxsize=1)
def load_providers_config(path: str | None = None) -> dict:
    cfg_path = Path(path) if path else PROVIDERS_PATH
    if not cfg_path.exists():
        raise RuntimeError(
            f"Missing {cfg_path}. Copy {EXAMPLE_PATH.name} to {cfg_path.name} and set api_key values."
        )
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def resolve_api_key(provider_cfg: dict, providers: dict | None = None) -> str:
    if provider_cfg.get("api_key"):
        return str(provider_cfg["api_key"])
    env_name = provider_cfg.get("api_key_env")
    if env_name:
        val = os.environ.get(env_name)
        if val:
            return val
    provider_id = provider_cfg.get("_provider_id")
    if provider_id and providers:
        block = providers.get(provider_id, {})
        if block.get("api_key"):
            return str(block["api_key"])
    raise RuntimeError("No api_key configured (YAML or env)")


def get_provider_block(provider_id: str, path: str | None = None) -> dict:
    data = load_providers_config(path)
    block = data.get("providers", {}).get(provider_id)
    if not block:
        raise KeyError(f"Unknown provider_id: {provider_id}")
    out = dict(block)
    out["_provider_id"] = provider_id
    return out
