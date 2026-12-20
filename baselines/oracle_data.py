"""Oracle-data baseline — inject gold table + NLQ, generate viz_code only."""

from __future__ import annotations

import json
import re
import time
import traceback
from pathlib import Path

import pandas as pd

from eval.bench_loader import wide_snapshot_path
from scripts.eval_llm_lib import AgentOutput, expand_newlines, write_llm_markdown_log
from scripts.llm.llm_clients import generate_with_retry, generate_text
from scripts.nlq_gen.llm1_lib import strip_markdown_fences

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
PYTHON_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _load_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def _row_to_json_safe(row: pd.Series) -> dict:
    rec: dict = {}
    for col, val in row.items():
        if pd.isna(val):
            rec[col] = None
        elif hasattr(val, "item"):
            rec[col] = val.item()
        else:
            rec[col] = val
    return rec


def load_gold_table(item: dict, *, trim_empty_columns: bool = False) -> list[dict]:
    """Load wide snapshot CSV as JSON-safe list-of-dicts."""
    path = wide_snapshot_path(item)
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
    if trim_empty_columns:
        df = df.dropna(axis=1, how="all")
    return [_row_to_json_safe(row) for _, row in df.iterrows()]


def build_oracle_prompts(item: dict, data_table: list[dict]) -> tuple[str, str]:
    system = _load_prompt("oracle_system_en.txt")
    template = _load_prompt("oracle_user_template_en.txt")
    user = template.format(
        item_id=item["id"],
        nlq=item["NLQ"],
        data_table_json=json.dumps(data_table, ensure_ascii=False, indent=2, allow_nan=False),
    )
    return system, user


VIZ_CODE_KEY_RE = re.compile(r'"viz_code"\s*:\s*"', re.IGNORECASE)


def _extract_quoted_json_string(text: str, start: int) -> str | None:
    """Extract JSON string content starting right after the opening quote."""
    parts: list[str] = []
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            if i + 1 >= len(text):
                break
            nxt = text[i + 1]
            if nxt == "n":
                parts.append("\n")
                i += 2
            elif nxt == "t":
                parts.append("\t")
                i += 2
            elif nxt == '"':
                parts.append('"')
                i += 2
            elif nxt == "\\":
                parts.append("\\")
                i += 2
            elif nxt in "\r\n":
                # Gemini often emits invalid JSON: backslash + real newline.
                i += 2
                if nxt == "\r" and i < len(text) and text[i] == "\n":
                    i += 1
                parts.append("\n")
            else:
                parts.append(nxt)
                i += 2
        elif ch == '"':
            rest = text[i + 1 :].lstrip()
            if not rest or rest[0] in "},":
                return "".join(parts)
            parts.append(ch)
            i += 1
        elif ch in "\r\n":
            # Literal newline inside JSON string (invalid but common in LLM output).
            parts.append("\n")
            i += 1
            if ch == "\r" and i < len(text) and text[i] == "\n":
                i += 1
        else:
            parts.append(ch)
            i += 1

    result = "".join(parts)
    if result.strip() and ("import " in result or "chart" in result):
        return result
    return None


def _extract_viz_code_from_key(raw: str) -> str | None:
    match = VIZ_CODE_KEY_RE.search(raw)
    if not match:
        return None
    return _extract_quoted_json_string(raw, match.end())


def _try_parse_oracle_json(raw: str) -> dict | None:
    cleaned = strip_markdown_fences(raw.strip())
    if not cleaned:
        return None

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Sometimes the payload is a single-line object with trailing junk.
    if cleaned.startswith("{"):
        depth = 0
        for idx, ch in enumerate(cleaned):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = cleaned[: idx + 1]
                    try:
                        data = json.loads(snippet)
                        if isinstance(data, dict):
                            return data
                    except json.JSONDecodeError:
                        break

    viz_code = _extract_viz_code_from_key(cleaned)
    if viz_code:
        return {"viz_code": viz_code}
    return None


def _extract_viz_code(raw: str, item_id: str) -> str:
    data = _try_parse_oracle_json(raw)
    if data is not None:
        viz_code = data.get("viz_code") or data.get("gold_code") or ""
        if str(viz_code).strip():
            return str(viz_code)

    py_match = PYTHON_FENCE_RE.search(raw)
    if py_match:
        code = py_match.group(1).strip()
        if code and ("chart" in code or "import " in code):
            return code

    # Last resort: grab python-looking block after viz_code key without strict JSON.
    loose = _extract_viz_code_from_key(raw)
    if loose and loose.strip():
        return loose

    cleaned = strip_markdown_fences(raw.strip())
    if ("import " in cleaned or "chart" in cleaned) and "viz_code" not in cleaned.lower():
        return cleaned

    raise ValueError(f"Could not extract viz_code from oracle response for {item_id}")


def parse_oracle_output(raw: str, item_id: str, gold_table: list[dict]) -> AgentOutput:
    viz_code = expand_newlines(_extract_viz_code(raw, item_id))
    return AgentOutput(
        item_id=item_id,
        viz_code=viz_code,
        data_table=gold_table,
        extraction_log={
            "oracle": True,
            "source": "gold_snapshot",
        },
        raw_response=raw,
    )


def run_oracle(
    item: dict,
    model: str,
    *,
    logs_dir: Path,
) -> AgentOutput:
    gold_table = load_gold_table(item)
    prompt_table = load_gold_table(item, trim_empty_columns=True)
    system, user = build_oracle_prompts(item, prompt_table)
    log_path = logs_dir / "call_0.md"
    t0 = time.time()
    raw = ""
    try:
        raw = generate_with_retry(
            lambda: generate_text(model, system=system, user=user),
        )
        output = parse_oracle_output(raw, item["id"], gold_table)
        parse_info = {
            "parsed_ok": True,
            "viz_code_chars": len(output.viz_code),
            "viz_code_lines": output.viz_code.count("\n") + 1,
            "data_table_rows": len(output.data_table),
            "uses_chart_var": "chart" in output.viz_code,
        }
        write_llm_markdown_log(
            log_path,
            title=f"Oracle {item['id']} {model}",
            model=model,
            system_prompt=system,
            user_prompt=user,
            raw_response=raw,
            extra_sections=[("Parse Result", json.dumps(parse_info, indent=2))],
            latency_sec=time.time() - t0,
        )
        return output
    except Exception:
        write_llm_markdown_log(
            log_path,
            title=f"Oracle {item['id']} {model}",
            model=model,
            system_prompt=system,
            user_prompt=user,
            raw_response=raw,
            error=traceback.format_exc(),
            latency_sec=time.time() - t0,
        )
        raise
