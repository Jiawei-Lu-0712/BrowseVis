"""Shared LLM utilities for eval baselines and VLM scoring."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.llm.provider_config import get_provider_block, load_providers_config, resolve_api_key
from scripts.nlq_gen.llm1_lib import strip_markdown_fences

EVAL_CONFIG_PATH = ROOT / "config" / "eval.yaml"
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

@dataclass
class AgentOutput:
    item_id: str
    viz_code: str
    data_table: list[dict]
    extraction_log: dict = field(default_factory=dict)
    raw_response: str = ""

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "viz_code": self.viz_code,
            "data_table": self.data_table,
            "extraction_log": self.extraction_log,
        }


def load_eval_config(path: Path = EVAL_CONFIG_PATH) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def create_provider_client(provider_id: str) -> OpenAI:
    block = get_provider_block(provider_id)
    providers = load_providers_config().get("providers", {})
    api_key = resolve_api_key(block, providers)
    return OpenAI(
        api_key=api_key,
        base_url=block["base_url"],
        timeout=float(block.get("timeout_sec", 120)),
    )


def expand_newlines(text: str) -> str:
    if not text:
        return text
    return text.replace("\\n", "\n").replace("\\t", "\t")


def write_llm_markdown_log(
    path: Path,
    *,
    title: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    raw_response: str,
    extra_sections: list[tuple[str, str]] | None = None,
    request_meta: dict | None = None,
    error: str | None = None,
    latency_sec: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    parts = [
        f"# {title}",
        "",
        f"- model: {model}",
        f"- timestamp: {ts}",
    ]
    if latency_sec is not None:
        parts.append(f"- latency_sec: {latency_sec:.2f}")
    if request_meta:
        parts.extend(["", "## Request Meta", "", "```json", json.dumps(request_meta, indent=2), "```"])
    parts.extend(["", "## System Prompt", "", expand_newlines(system_prompt), ""])
    parts.extend(["", "## User Prompt", "", expand_newlines(user_prompt), ""])
    parts.extend(["", "## Raw Response", "", expand_newlines(raw_response), ""])
    if extra_sections:
        for heading, body in extra_sections:
            parts.extend(["", f"## {heading}", "", expand_newlines(body), ""])
    if error:
        parts.extend(["", "## Error", "", "```", expand_newlines(error), "```"])
    parts.append("")
    path.write_text("\n".join(parts), encoding="utf-8")


def parse_agent_output(raw: str, item_id: str) -> AgentOutput:
    cleaned = strip_markdown_fences(raw.strip())
    match = JSON_FENCE_RE.search(raw)
    if match:
        cleaned = match.group(1).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse agent JSON for {item_id}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Agent output must be a JSON object for {item_id}")

    viz_code = data.get("viz_code") or data.get("gold_code") or ""
    data_table = data.get("data_table") or []
    extraction_log = data.get("extraction_log") or {}

    if not viz_code:
        raise ValueError(f"Missing viz_code in agent output for {item_id}")
    if not isinstance(data_table, list):
        raise ValueError(f"data_table must be a list for {item_id}")

    return AgentOutput(
        item_id=item_id,
        viz_code=str(viz_code),
        data_table=data_table,
        extraction_log=extraction_log if isinstance(extraction_log, dict) else {},
        raw_response=raw,
    )
