"""SearchBrowse baseline — NoBrowse + provider-native web search tools."""

from __future__ import annotations

import time
import traceback
from pathlib import Path

from baselines.prompt_builder import build_search_prompts
from scripts.eval_llm_lib import AgentOutput, parse_agent_output, write_llm_markdown_log
from scripts.llm.llm_clients import generate_with_web_search


def run_search_browse(
    item: dict,
    model: str,
    *,
    logs_dir: Path,
) -> AgentOutput:
    system, user = build_search_prompts(item)
    log_path = logs_dir / "call_0.md"
    t0 = time.time()
    try:
        # Retries happen inside generate_with_web_search before fallback_no_search.
        raw, meta = generate_with_web_search(model, system=system, user=user)
        write_llm_markdown_log(
            log_path,
            title=f"SearchBrowse {item['id']} {model}",
            model=model,
            system_prompt=system,
            user_prompt=user,
            raw_response=raw,
            request_meta={
                **meta,
                "grounding_url_count": len(meta.get("grounding_urls") or []),
            },
            latency_sec=time.time() - t0,
        )
    except Exception:
        write_llm_markdown_log(
            log_path,
            title=f"SearchBrowse {item['id']} {model}",
            model=model,
            system_prompt=system,
            user_prompt=user,
            raw_response="",
            error=traceback.format_exc(),
            latency_sec=time.time() - t0,
        )
        raise
    out = parse_agent_output(raw, item["id"])
    out.extraction_log.setdefault("search_mode", meta.get("search_mode"))
    if meta.get("search_error"):
        out.extraction_log["search_error"] = meta["search_error"]
    if meta.get("search_attempts") is not None:
        out.extraction_log["search_attempts"] = meta["search_attempts"]

    grounding_urls = [u for u in (meta.get("grounding_urls") or []) if isinstance(u, str) and u]
    parsed_urls = out.extraction_log.get("source_urls") or out.extraction_log.get("sources") or []
    if not isinstance(parsed_urls, list):
        parsed_urls = []
    merged = list(
        dict.fromkeys(
            [u for u in parsed_urls if isinstance(u, str) and u]
            + grounding_urls
        )
    )
    if merged:
        out.extraction_log["source_urls"] = merged
    if grounding_urls:
        out.extraction_log["grounding_urls"] = grounding_urls
    return out
