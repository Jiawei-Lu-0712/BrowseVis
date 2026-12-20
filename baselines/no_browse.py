"""NoBrowse baseline — single LLM call, no tools."""

from __future__ import annotations

import json
from pathlib import Path

from baselines.prompt_builder import build_prompts
from scripts.eval_llm_lib import AgentOutput, parse_agent_output, write_llm_markdown_log
from scripts.llm.llm_clients import generate_with_retry, generate_text
import time
import traceback


def run_no_browse(
    item: dict,
    model: str,
    *,
    logs_dir: Path,
) -> AgentOutput:
    system, user = build_prompts(item)
    log_path = logs_dir / "call_0.md"
    t0 = time.time()
    try:
        raw = generate_with_retry(
            lambda: generate_text(model, system=system, user=user),
        )
        write_llm_markdown_log(
            log_path,
            title=f"NoBrowse {item['id']} {model}",
            model=model,
            system_prompt=system,
            user_prompt=user,
            raw_response=raw,
            latency_sec=time.time() - t0,
        )
    except Exception:
        write_llm_markdown_log(
            log_path,
            title=f"NoBrowse {item['id']} {model}",
            model=model,
            system_prompt=system,
            user_prompt=user,
            raw_response="",
            error=traceback.format_exc(),
            latency_sec=time.time() - t0,
        )
        raise
    return parse_agent_output(raw, item["id"])


def save_artifact(output: AgentOutput, out_dir: Path, *, baseline: str, model: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = output.to_dict()
    payload["baseline"] = baseline
    payload["model"] = model
    path = out_dir / "artifact.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
