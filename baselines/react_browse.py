"""ReAct baseline — text-format multi-turn LLM with Playwright tools."""

from __future__ import annotations

import json
import re
import time
import traceback
from pathlib import Path

from baselines.prompt_builder import build_react_prompts
from baselines.tools.playwright_tools import PlaywrightToolRunner
from scripts.eval_llm_lib import AgentOutput, parse_agent_output, write_llm_markdown_log
from scripts.llm.llm_clients import generate_text, generate_with_retry
from scripts.nlq_gen.llm1_lib import strip_markdown_fences


ACTION_RE = re.compile(r"^Action:\s*(\w+)\[(.*)\]\s*$", re.MULTILINE | re.DOTALL)
FINAL_ANSWER_RE = re.compile(r"Final Answer:\s*(.+)", re.MULTILINE | re.DOTALL)
JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}")

FORCE_FINAL_INSTRUCTION = (
    "\n\nYou have exhausted all tool-use turns. You MUST now stop using tools and "
    "produce your final answer immediately. Respond with a single JSON object "
    "(optionally in a ```json fence) containing exactly these keys:\n"
    "  - viz_code: executable Python using Altair that assigns `chart` (use the injected wide-form `df`)\n"
    "  - data_table: WIDE table as a list of row objects (first key = entity column with original "
    "source name)\n"
    "  - source_urls: list of URLs where the data came from\n"
    "Base your answer on the data you have already collected in the observations above. "
    "Do NOT emit another Action. Output JSON only."
)


def _try_parse_agent_dict(raw: str, item_id: str) -> dict | None:
    """Parse agent JSON from raw text (fences / bare JSON)."""
    try:
        return parse_agent_output(raw, item_id).to_dict()
    except ValueError:
        pass
    cleaned = strip_markdown_fences(raw.strip())
    try:
        return parse_agent_output(cleaned, item_id).to_dict()
    except ValueError:
        pass
    match = JSON_OBJECT_RE.search(cleaned)
    if match:
        try:
            return parse_agent_output(match.group(0), item_id).to_dict()
        except ValueError:
            return None
    return None


def _parse_final_answer(text: str) -> dict | None:
    match = FINAL_ANSWER_RE.search(text)
    if not match:
        return None
    body = match.group(1).strip()
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return _try_parse_agent_dict(body, "react")


def _answer_from_history(history: list[tuple[str, str]], item_id: str) -> dict | None:
    """Scan tool history for submit_answer / JSON payloads with viz_code + data_table."""
    for action, observation in reversed(history):
        if action.lower().startswith("submit_answer"):
            parsed = _try_parse_agent_dict(observation, item_id)
            if parsed and parsed.get("viz_code"):
                return parsed
        parsed = _try_parse_agent_dict(observation, item_id)
        if parsed and parsed.get("viz_code") and "data_table" in parsed:
            return parsed
        # submit_answer tool returns {"status":"submitted", viz_code, data_table, ...}
        try:
            obj = json.loads(observation)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict) and obj.get("viz_code") and "data_table" in obj:
            return {
                "viz_code": obj.get("viz_code", ""),
                "data_table": obj.get("data_table", []),
                "source_urls": obj.get("source_urls") or [],
                "extraction_log": obj.get("extraction_log") or {},
            }
    return None


def _extract_forced_answer(
    raw: str,
    item_id: str,
    history: list[tuple[str, str]] | None = None,
) -> dict | None:
    """Parse a forced final response: Final Answer / fenced JSON / history fallback."""
    final = _parse_final_answer(raw)
    if final:
        return final
    parsed = _try_parse_agent_dict(raw, item_id)
    if parsed:
        return parsed
    if history:
        return _answer_from_history(history, item_id)
    return None


def _parse_action(text: str) -> tuple[str, str] | None:
    match = ACTION_RE.search(text.strip())
    if not match:
        return None
    return match.group(1), match.group(2)


def _format_history(history: list[tuple[str, str]]) -> str:
    if not history:
        return "(none yet)"
    lines: list[str] = []
    for action, observation in history:
        lines.append(f"Action: {action}")
        lines.append(f"Observation: {observation}")
    return "\n".join(lines)


def _payload_from_answer(answer: dict, runner: PlaywrightToolRunner) -> dict:
    return {
        "viz_code": answer.get("viz_code", ""),
        "data_table": answer.get("data_table", []),
        "extraction_log": {
            "source_urls": answer.get("source_urls")
            or answer.get("extraction_log", {}).get("source_urls")
            or runner.collected_urls,
        },
    }


def run_react_browse(
    item: dict,
    model: str,
    *,
    logs_dir: Path,
    max_turns: int | None = None,
) -> AgentOutput:
    if max_turns is None:
        from scripts.eval_llm_lib import load_eval_config

        max_turns = int((load_eval_config().get("react") or {}).get("max_turns", 8))

    runner = PlaywrightToolRunner(scratch_dir=logs_dir / "scratch")
    history: list[tuple[str, str]] = []
    try:
        for turn in range(max_turns):
            hist_text = _format_history(history)
            system, user = build_react_prompts(item, history=hist_text)

            if turn == max_turns - 1:
                user += (
                    "\n\nThis is your final turn. You MUST respond with Final Answer "
                    "containing viz_code, data_table, and source_urls as JSON."
                )

            t0 = time.time()
            try:
                raw = generate_with_retry(
                    lambda: generate_text(model, system=system, user=user, temperature=0.3),
                )
                write_llm_markdown_log(
                    logs_dir / f"call_{turn}.md",
                    title=f"ReAct {item['id']} {model} turn {turn}",
                    model=model,
                    system_prompt=system,
                    user_prompt=user,
                    raw_response=raw,
                    latency_sec=time.time() - t0,
                )
            except Exception:
                write_llm_markdown_log(
                    logs_dir / f"call_{turn}.md",
                    title=f"ReAct {item['id']} {model} turn {turn}",
                    model=model,
                    system_prompt=system,
                    user_prompt=user,
                    raw_response="",
                    error=traceback.format_exc(),
                    latency_sec=time.time() - t0,
                )
                raise

            final = _parse_final_answer(raw)
            if final:
                return parse_agent_output(
                    json.dumps(_payload_from_answer(final, runner)), item["id"]
                )

            parsed_action = _parse_action(raw)
            if parsed_action:
                tool_name, tool_arg = parsed_action
                obs = runner.dispatch_text(tool_name, tool_arg)
                history.append((f"{tool_name}[{tool_arg}]", obs))
                continue

            try:
                return parse_agent_output(raw, item["id"])
            except ValueError:
                history.append(("(unparsed response)", raw))
                continue

        # Turns exhausted without a Final Answer: one dedicated forced-final call.
        hist_text = _format_history(history)
        system, user = build_react_prompts(item, history=hist_text)
        user += FORCE_FINAL_INSTRUCTION

        t0 = time.time()
        raw = ""
        try:
            raw = generate_with_retry(
                lambda: generate_text(model, system=system, user=user, temperature=0.3),
            )
            write_llm_markdown_log(
                logs_dir / "call_final_forced.md",
                title=f"ReAct {item['id']} {model} forced final",
                model=model,
                system_prompt=system,
                user_prompt=user,
                raw_response=raw,
                latency_sec=time.time() - t0,
            )
        except Exception:
            write_llm_markdown_log(
                logs_dir / "call_final_forced.md",
                title=f"ReAct {item['id']} {model} forced final",
                model=model,
                system_prompt=system,
                user_prompt=user,
                raw_response="",
                error=traceback.format_exc(),
                latency_sec=time.time() - t0,
            )

        forced = _extract_forced_answer(raw, item["id"], history=history)
        if forced and forced.get("viz_code"):
            return parse_agent_output(
                json.dumps(_payload_from_answer(forced, runner)), item["id"]
            )

        # Still no valid final answer: emit empty viz_code so L0 fails -> total 0.
        # collected_tables is already capped (max_collected_table_rows).
        log: dict = {
            "source_urls": runner.collected_urls,
            "react_exhausted": True,
        }
        if runner.truncated_rows:
            log["truncated_rows"] = True
            log["row_cap"] = runner.row_cap
        return AgentOutput(
            item_id=item["id"],
            viz_code="",
            data_table=runner.collected_tables,
            extraction_log=log,
            raw_response=raw,
        )
    finally:
        runner.close()
