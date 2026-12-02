"""L0 Pass@Execute for agent viz_code."""

from __future__ import annotations

from pathlib import Path

import yaml

from eval.agent_exec import run_agent_viz_code

CONFIG_PATH = Path(__file__).resolve().parent / "eval_config.yaml"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return {}


def score_execute(viz_code: str, data_table: list[dict], *, timeout_sec: float | None = None) -> dict:
    cfg = load_config()
    timeout = timeout_sec or float(cfg.get("execute_timeout_sec", 30))
    result, _ = run_agent_viz_code(viz_code, data_table, timeout_sec=timeout)
    return {
        "pass_execute": result.ok and result.chart_present,
        "ok": result.ok,
        "chart_present": result.chart_present,
        "reject_code": result.reject_code,
        "stderr": result.stderr,
        "score": 100.0 if result.ok and result.chart_present else 0.0,
    }
