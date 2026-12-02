"""Load benchmark items for evaluation."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH = ROOT / "BrowseVis-Bench" / "test.json"
EVAL_CONFIG_PATH = ROOT / "config" / "eval.yaml"


@lru_cache(maxsize=1)
def _load_eval_yaml() -> dict:
    if not EVAL_CONFIG_PATH.exists():
        return {}
    return yaml.safe_load(EVAL_CONFIG_PATH.read_text(encoding="utf-8")) or {}


def default_bench_path() -> Path:
    """Resolve default bench JSON from config/eval.yaml."""
    cfg = _load_eval_yaml()
    rel = cfg.get("bench_path")
    if rel:
        path = Path(rel)
        if not path.is_absolute():
            path = ROOT / path
        return path
    return DEFAULT_BENCH


def load_bench(path: Path | None = None) -> list[dict]:
    bench_path = path or default_bench_path()
    return json.loads(bench_path.read_text(encoding="utf-8"))


def load_item(item_id: str, path: Path | None = None) -> dict:
    for row in load_bench(path):
        if row["id"] == item_id:
            return row
    raise KeyError(f"Item not found: {item_id}")


def snapshot_path(item: dict, bench_root: Path | None = None) -> Path:
    root = bench_root or (ROOT / "BrowseVis-Bench")
    rel = item["data_snapshot"]
    return (root / rel).resolve()


def wide_snapshot_path(item: dict, bench_root: Path | None = None) -> Path:
    """Path to archived wide-format snapshot (for gold_code L2/L3 reference)."""
    root = bench_root or (ROOT / "BrowseVis-Bench")
    rel = item["data_snapshot"]
    name = Path(rel).name
    wide = root / "snapshots_wide" / name
    if wide.exists():
        return wide.resolve()
    return snapshot_path(item, bench_root)
