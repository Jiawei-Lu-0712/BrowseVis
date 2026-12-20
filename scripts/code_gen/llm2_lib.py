"""LLM-2 helpers — input assembly, prompts, validate, exec loop, logging."""

from __future__ import annotations

import ast
import json
import re
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from scripts.gold_code_runner import run_gold_code
from scripts.nlq_gen.llm1_lib import (
    atomic_write_json,
    call_llm,
    interaction_allows_auxiliary,
    load_batch_state,
    parse_llm_json,
    save_batch_state,
)

ROOT = Path(__file__).resolve().parents[2]
STAGE_DIR = Path(__file__).resolve().parent

_EUROSTAT_GEO_NAMES: dict[str, str] = {
    "AL": "Albania",
    "AT": "Austria",
    "BA": "Bosnia and Herzegovina",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "CH": "Switzerland",
    "CY": "Cyprus",
    "CZ": "Czech Republic",
    "DE": "Germany",
    "DK": "Denmark",
    "EE": "Estonia",
    "EL": "Greece",
    "ES": "Spain",
    "FI": "Finland",
    "FR": "France",
    "HR": "Croatia",
    "HU": "Hungary",
    "IE": "Ireland",
    "IS": "Iceland",
    "IT": "Italy",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "LV": "Latvia",
    "ME": "Montenegro",
    "MK": "North Macedonia",
    "MT": "Malta",
    "NL": "Netherlands",
    "NO": "Norway",
    "PL": "Poland",
    "PT": "Portugal",
    "RO": "Romania",
    "RS": "Serbia",
    "SE": "Sweden",
    "SI": "Slovenia",
    "SK": "Slovakia",
    "TR": "Türkiye",
    "UK": "United Kingdom",
    "XK": "Kosovo",
}
_EUROSTAT_COUNTRY_TO_GEO = {name: geo for geo, name in _EUROSTAT_GEO_NAMES.items()}
_EUROSTAT_VALUE_CLEAN_RE = re.compile(r"[^0-9.\-]+")


def is_eurostat_anchor(anchor_log: dict) -> bool:
    snap = anchor_log.get("snapshot") or {}
    if snap.get("fetch_method") in ("eurostat_tsv", "eurostat_export"):
        return True
    return anchor_log.get("registry_ref") == "eurostat_unemployment"


def _extract_geos_from_nlq(nlq: str) -> list[str]:
    nlq_lower = nlq.lower()
    matches: list[tuple[int, str]] = []
    for name, geo in _EUROSTAT_COUNTRY_TO_GEO.items():
        pos = nlq_lower.find(name.lower())
        if pos >= 0:
            matches.append((pos, geo))
    matches.sort(key=lambda x: x[0])
    found: list[str] = []
    for _, geo in matches:
        if geo not in found:
            found.append(geo)
    return found


def _parse_eurostat_value(raw: str) -> float | None:
    token = raw.strip().split()[0] if raw.strip() else ""
    if token in (":", "", "nan"):
        return None
    cleaned = _EUROSTAT_VALUE_CLEAN_RE.sub("", token)
    if not cleaned or cleaned in (".", "-"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_eurostat_tsv_file(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return pd.DataFrame(columns=["freq", "age", "unit", "sex", "geo", "year", "value"])
    header_parts = lines[0].split("\t")
    year_labels = [y.strip() for y in header_parts[1:] if y.strip()]
    rows: list[dict] = []
    for line in lines[1:]:
        cells = line.split("\t")
        if not cells:
            continue
        dim_parts = cells[0].split(",")
        if len(dim_parts) < 5:
            continue
        freq, age, unit, sex, geo = (p.strip() for p in dim_parts[:5])
        values = cells[1:]
        for idx, year_label in enumerate(year_labels):
            if idx >= len(values):
                break
            year_str = year_label.strip()
            if not year_str.isdigit():
                continue
            val = _parse_eurostat_value(values[idx])
            if val is None:
                continue
            rows.append(
                {
                    "freq": freq,
                    "age": age,
                    "unit": unit,
                    "sex": sex,
                    "geo": geo,
                    "year": int(year_str),
                    "value": val,
                }
            )
    return pd.DataFrame(rows)


def _filter_unemployment_series(
    df: pd.DataFrame,
    *,
    geos: list[str],
    year_start: int,
    year_end: int,
    freq: str = "A",
    age: str = "Y15-74",
    unit: str = "PC_ACT",
    sex: str = "T",
) -> pd.DataFrame:
    if df.empty:
        return df
    mask = (
        (df["freq"] == freq)
        & (df["age"] == age)
        & (df["unit"] == unit)
        & (df["sex"] == sex)
        & (df["geo"].isin(geos))
        & (df["year"] >= year_start)
        & (df["year"] <= year_end)
    )
    out = df.loc[mask, ["geo", "year", "value"]].copy()
    out["country"] = out["geo"].map(_EUROSTAT_GEO_NAMES).fillna(out["geo"])
    return out[["country", "year", "value"]].sort_values(["country", "year"]).reset_index(drop=True)


def _preprocess_eurostat_snapshot(
    raw_path: Path,
    out_path: Path,
    *,
    nlq: str,
    year_start: int,
    year_end: int,
) -> pd.DataFrame:
    long_df = _parse_eurostat_tsv_file(raw_path)
    geos = _extract_geos_from_nlq(nlq)
    if not geos:
        geos = sorted(long_df["geo"].dropna().unique().tolist())
    filtered = _filter_unemployment_series(
        long_df,
        geos=geos,
        year_start=year_start,
        year_end=year_end,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(out_path, index=False)
    return filtered


def preprocess_for_draft(
    raw_path: Path,
    draft_dir: Path,
    *,
    nlq: str,
    year_start: int,
    year_end: int,
) -> Path:
    out_path = draft_dir / "eurostat_long.csv"
    _preprocess_eurostat_snapshot(
        raw_path,
        out_path,
        nlq=nlq,
        year_start=year_start,
        year_end=year_end,
    )
    return out_path


CONFIG_PATH = ROOT / "config" / "llm2.yaml"
SCHEMA_PATH = ROOT / "config" / "llm2_schema.json"
SYSTEM_PROMPT_PATH = STAGE_DIR / "llm2_system_en.txt"
USER_TEMPLATE_PATH = STAGE_DIR / "llm2_user_template_en.txt"
REPAIR_TEMPLATE_PATH = STAGE_DIR / "llm2_repair_template_en.txt"

_BATCH_STATE_LOCK = threading.Lock()

FAILURE_EXEC = "exec_error"
FAILURE_STATIC = "static_error"
FAILURE_DATA = "data_mismatch"
FAILURE_SEMANTIC = "semantic_mismatch"


@dataclass
class ItemWork:
    slot_id: str
    draft_id: str
    draft_dir: Path
    item_id: str


@dataclass
class ItemResult:
    slot_id: str
    draft_id: str
    ok: bool
    error: str | None
    latency_sec: float
    llm_attempts: int = 0
    cached: bool = False
    progress_line: str = ""


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_schema(path: Path = SCHEMA_PATH) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_anchor_state(config: dict | None = None) -> dict:
    cfg = config or load_config()
    path = ROOT / cfg["batch"]["anchor_state_path"]
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def get_batch_slot_status(path: Path, slot_id: str) -> dict | None:
    with _BATCH_STATE_LOCK:
        state = load_batch_state(path)
        return state.get(slot_id)


def update_batch_state(path: Path, slot_id: str, entry: dict) -> None:
    with _BATCH_STATE_LOCK:
        state = load_batch_state(path)
        state[slot_id] = entry
        save_batch_state(path, state)


def resolve_draft_dir(slot_id: str, anchor_entry: dict) -> tuple[str, Path]:
    draft_id = anchor_entry.get("draft_id")
    if not draft_id:
        raise RuntimeError(f"No draft_id in anchor state for {slot_id}")
    draft_dir = ROOT / "item_trace" / draft_id
    if not (draft_dir / "draft.json").exists():
        raise RuntimeError(f"Missing draft.json in {draft_dir}")
    return draft_id, draft_dir


def load_eligible_items(
    config: dict | None = None,
    *,
    limit: int = 10,
    slot_ids: list[str] | None = None,
) -> list[ItemWork]:
    cfg = config or load_config()
    anchor_state = load_anchor_state(cfg)
    items: list[ItemWork] = []
    for slot_id, entry in sorted(anchor_state.items()):
        if entry.get("status") != "ok":
            continue
        if slot_ids and slot_id not in slot_ids:
            continue
        draft_id, draft_dir = resolve_draft_dir(slot_id, entry)
        for req in ("anchor_log.json", "field_mapping.json", "draft.json"):
            if not (draft_dir / req).exists():
                break
        else:
            snap_rel = json.loads(
                (draft_dir / "anchor_log.json").read_text(encoding="utf-8")
            ).get("snapshot", {}).get("path", "")
            if snap_rel and not (ROOT / snap_rel).exists():
                continue
            items.append(
                ItemWork(
                    slot_id=slot_id,
                    draft_id=draft_id,
                    draft_dir=draft_dir,
                    item_id=entry.get("item_id") or "",
                )
            )
    if slot_ids:
        order = {s: i for i, s in enumerate(slot_ids)}
        items = [i for i in items if i.slot_id in order]
        items.sort(key=lambda x: order[x.slot_id])
    return items[:limit]


def _snapshot_preview(snapshot_path: Path, max_rows: int = 8) -> str:
    df = pd.read_csv(snapshot_path, nrows=max_rows)
    cols = list(df.columns[:8])
    df = df[cols]
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = [str(row[c])[:40] for c in cols]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _load_slot_metadata(slot_id: str) -> dict:
    pool_path = ROOT / "data" / "slots_pool.json"
    if not pool_path.exists():
        return {}
    try:
        payload = json.loads(pool_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    for slot in payload.get("slots", []):
        if slot.get("slot_id") == slot_id:
            return slot
    return {}


def build_llm2_input(work: ItemWork) -> dict:
    draft = json.loads((work.draft_dir / "draft.json").read_text(encoding="utf-8"))
    anchor = json.loads((work.draft_dir / "anchor_log.json").read_text(encoding="utf-8"))
    field_mapping = json.loads(
        (work.draft_dir / "field_mapping.json").read_text(encoding="utf-8")
    )
    labels = anchor.get("labels", {})
    snapshot_rel = anchor.get("snapshot", {}).get("path", "")
    snapshot_path = ROOT / snapshot_rel
    item_id = anchor.get("item_id") or work.item_id
    chart_spec = dict(draft.get("chart_spec", {}))
    if labels.get("interaction") is not None:
        chart_spec["interaction"] = labels["interaction"]
    slot_metadata = _load_slot_metadata(work.slot_id)
    semantic_contract = (
        draft.get("semantic_contract")
        or slot_metadata.get("semantic_contract")
        or {}
    )
    field_mapping_use = field_mapping
    eurostat_preprocessed = False
    raw_snapshot_rel = snapshot_rel.replace("\\", "/")

    if is_eurostat_anchor(anchor):
        tf = chart_spec.get("time_filter") or {}
        preprocessed = preprocess_for_draft(
            snapshot_path,
            work.draft_dir,
            nlq=draft.get("NLQ", ""),
            year_start=int(tf.get("start", 2014)),
            year_end=int(tf.get("end", 2024)),
        )
        snapshot_rel = preprocessed.relative_to(ROOT).as_posix()
        snapshot_path = preprocessed
        field_mapping_use = {"country": "country", "year": "year", "value": "value"}
        eurostat_preprocessed = True

    constraints = {
        "library": "altair",
        "snapshot_read_only": True,
        "no_web_requests": True,
        "must_filter_time_range": True,
        "must_assign_gold_df": True,
    }
    if eurostat_preprocessed:
        constraints["eurostat_preprocessed"] = True
        constraints["snapshot_columns"] = ["country", "year", "value"]
        constraints["note"] = (
            "snapshot_path is a preprocessed long CSV (country, year, value). "
            "Use pd.read_csv(snapshot_path) directly; time_filter already applied."
        )

    payload = {
        "item_id": item_id,
        "slot_id": work.slot_id,
        "NLQ": draft.get("NLQ", ""),
        "category": labels.get("category"),
        "difficulty": labels.get("difficulty"),
        "chart_spec": chart_spec,
        "semantic_contract": semantic_contract,
        "composition_parts": slot_metadata.get("composition_parts") or [],
        "snapshot_path": snapshot_rel.replace("\\", "/"),
        "snapshot_preview": _snapshot_preview(snapshot_path),
        "field_mapping": field_mapping_use,
        "derived_logic": labels.get("derived_logic"),
        "code_constraints": constraints,
    }
    if eurostat_preprocessed:
        payload["raw_snapshot_path"] = raw_snapshot_rel
    return payload


def build_messages(input_json: dict) -> tuple[str, str]:
    system = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    template = USER_TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = json.dumps(input_json, indent=2, ensure_ascii=False)
    user = template.format(input_json=payload)
    return system, user


def build_repair_messages(
    *,
    failure_kind: str,
    error_summary: str,
    previous_gold_code: str,
    original_input_json: dict,
) -> tuple[str, str]:
    system = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    template = REPAIR_TEMPLATE_PATH.read_text(encoding="utf-8")
    user = template.format(
        failure_kind=failure_kind,
        error_summary=error_summary,
        previous_gold_code=previous_gold_code,
        original_input_json=json.dumps(original_input_json, indent=2, ensure_ascii=False),
    )
    return system, user


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20] + "\n... [truncated]"


def validate_llm2_output(output: dict, expected_item_id: str, schema: dict | None = None) -> tuple[bool, list[str]]:
    sch = schema or load_schema()
    errors: list[str] = []
    if output.get("item_id") != expected_item_id:
        errors.append(f"item_id mismatch: {output.get('item_id')} != {expected_item_id}")
    for key in sch.get("required_top_level", []):
        if key not in output:
            errors.append(f"missing top-level field: {key}")
    gold_code = output.get("gold_code")
    if not isinstance(gold_code, str) or not gold_code.strip():
        errors.append("gold_code must be a non-empty string")
    meta = output.get("code_metadata") or {}
    for key in sch.get("required_code_metadata", []):
        if key not in meta:
            errors.append(f"missing code_metadata.{key}")
    sc = output.get("self_check") or {}
    for key in sch.get("required_self_check", []):
        if key not in sc:
            errors.append(f"missing self_check.{key}")
    return len(errors) == 0, errors


def _call_attr(call: ast.Call) -> str:
    return call.func.attr if isinstance(call.func, ast.Attribute) else ""


def _first_string(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    for child in ast.iter_child_nodes(node):
        value = _first_string(child)
        if value is not None:
            return value
    return None


def _field_name(raw: str | None) -> str:
    value = str(raw or "").split(":", 1)[0].strip()
    aggregate = re.fullmatch(r"[A-Za-z_]+\((.+)\)", value)
    if aggregate:
        value = aggregate.group(1)
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _encoding_fields(tree: ast.AST) -> dict[str, set[str]]:
    encodings: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_attr(node) != "encode":
            continue
        for keyword in node.keywords:
            if keyword.arg is None:
                continue
            field = _first_string(keyword.value)
            encodings.setdefault(keyword.arg, set())
            if field:
                encodings[keyword.arg].add(_field_name(field))
    return encodings


def _has_keyword(tree: ast.AST, keyword_name: str) -> bool:
    return any(
        isinstance(node, ast.Call)
        and any(keyword.arg == keyword_name for keyword in node.keywords)
        for node in ast.walk(tree)
    )


def _subscript_field(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Subscript):
        return None
    key = node.slice
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return _field_name(key.value)
    return None


def _division_assignment_fields(tree: ast.AST) -> set[str]:
    """Find dataframe columns assigned from an expression containing division."""
    fields: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        if value is None or not any(
            isinstance(child, ast.BinOp) and isinstance(child.op, ast.Div)
            for child in ast.walk(value)
        ):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            field = _subscript_field(target)
            if field:
                fields.add(field)
    return fields


def _has_pre_normalized_stack(code: str, tree: ast.AST, encodings: dict[str, set[str]]) -> bool:
    """Accept a stacked chart whose encoded y values were normalized in pandas."""
    lower = code.lower()
    has_group_total = "groupby(" in lower and (
        ".sum(" in lower
        or "transform('sum')" in lower
        or 'transform("sum")' in lower
    )
    return has_group_total and bool(
        _division_assignment_fields(tree) & encodings.get("y", set())
    )


def _has_density_estimation(code: str, encodings: dict[str, set[str]]) -> bool:
    lower = code.lower()
    if "transform_density(" in lower or ".kde(" in lower or "gaussian_kde(" in lower:
        return True
    density_encoded = "density" in encodings.get("y", set())
    manual_kernel = "np.exp(" in lower and "np.std(" in lower and "density" in lower
    return density_encoded and manual_kernel


def _has_quantile_summary(code: str) -> bool:
    lower = code.lower()
    pandas_quantiles = ".quantile(" in lower and all(
        value in lower for value in ("0.25", "0.5", "0.75")
    )
    altair_quartiles = all(
        re.search(rf"[\"']{name}\s*\(", lower)
        for name in ("q1", "median", "q3")
    )
    return pandas_quantiles or altair_quartiles


def _visible_line_points(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        attr = _call_attr(node)
        if attr == "mark_line":
            for keyword in node.keywords:
                if keyword.arg == "point" and not (
                    isinstance(keyword.value, ast.Constant) and keyword.value.value is False
                ):
                    return True
        if attr == "mark_point":
            opacity = next((kw.value for kw in node.keywords if kw.arg == "opacity"), None)
            if not (isinstance(opacity, ast.Constant) and opacity.value == 0):
                return True
    return False


def _top_level_title_count(tree: ast.AST) -> int:
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _call_attr(node) == "properties"
        and any(keyword.arg == "title" for keyword in node.keywords)
    )


def _has_facet(tree: ast.AST, encodings: dict[str, set[str]]) -> bool:
    if any(channel in encodings for channel in ("facet", "row", "column")):
        return True
    return any(
        isinstance(node, ast.Call) and _call_attr(node) == "facet"
        for node in ast.walk(tree)
    )


def _interaction_errors(code: str, tree: ast.AST, interaction: str) -> list[str]:
    errors: list[str] = []
    lower = code.lower()
    encodings = _encoding_fields(tree)
    has_tooltip = "tooltip" in encodings or _has_keyword(tree, "tooltip")
    has_params = any(token in lower for token in ("add_params(", "selection_point(", "selection_interval(", ".interactive("))
    has_hover = all(token in lower for token in ("selection_point(", "mouseover", "add_params("))
    has_legend = "selection_point(" in lower and "add_params(" in lower and (
        "bind='legend'" in lower or 'bind="legend"' in lower
    )
    if interaction == "none":
        if has_tooltip:
            errors.append("gold_code has undeclared tooltip while interaction is none")
        if has_params:
            errors.append("gold_code has undeclared interactive parameters while interaction is none")
    elif interaction == "tooltip":
        if not has_tooltip:
            errors.append("gold_code missing tooltip for declared tooltip interaction")
        recognized_auxiliary = False
        for auxiliary, present in (
            ("hover_highlight", has_hover),
            ("legend_filter", has_legend),
        ):
            if present:
                recognized_auxiliary = True
                if not interaction_allows_auxiliary(interaction, auxiliary):
                    errors.append(
                        f"gold_code implements disallowed auxiliary interaction '{auxiliary}'"
                    )
        if has_params and not recognized_auxiliary:
            errors.append("gold_code has unsupported parameter interaction for tooltip")
    elif interaction == "hover_highlight":
        if not all(token in lower for token in ("selection_point(", "mouseover", "add_params(")):
            errors.append("gold_code missing hover_highlight selection/add_params implementation")
        if "alt.condition" not in lower:
            errors.append("gold_code missing conditional encoding for hover_highlight")
    elif interaction == "legend_filter":
        if not all(token in lower for token in ("selection_point(", "bind='legend'", "add_params(")) and not all(
            token in lower for token in ("selection_point(", 'bind="legend"', "add_params(")
        ):
            errors.append("gold_code missing legend-bound selection/add_params implementation")
        if "alt.condition" not in lower and "transform_filter(" not in lower:
            errors.append("gold_code missing legend selection condition/filter")
    else:
        errors.append(f"unsupported interaction '{interaction}'")
    return errors


def validate_gold_code_semantics(
    gold_code: str,
    input_json: dict,
    code_metadata: dict | None = None,
) -> list[str]:
    """Validate chart structure against the NLQ/chart_spec before execution."""
    try:
        tree = ast.parse(gold_code)
    except SyntaxError as exc:
        return [f"gold_code syntax error: {exc}"]

    errors: list[str] = []
    spec = input_json.get("chart_spec") or {}
    chart_type = str(spec.get("chart_type") or "")
    interaction = str(spec.get("interaction") or "none")
    encodings = _encoding_fields(tree)

    for channel in ("x", "y"):
        expected = _field_name(spec.get(f"{channel}_field"))
        if expected and expected not in encodings.get(channel, set()):
            errors.append(f"gold_code {channel} encoding does not use chart_spec.{channel}_field '{expected}'")

    color_field = _field_name(spec.get("color_field"))
    if color_field and color_field not in encodings.get("color", set()):
        errors.append(f"gold_code color encoding does not use chart_spec.color_field '{color_field}'")

    errors.extend(_interaction_errors(gold_code, tree, interaction))

    metadata = code_metadata or {}
    if metadata:
        if metadata.get("chart_type_implemented") != chart_type:
            errors.append("code_metadata.chart_type_implemented does not match chart_spec")
        if metadata.get("interaction_implemented", "none") != interaction:
            errors.append("code_metadata.interaction_implemented does not match chart_spec")

    has_points = _visible_line_points(tree)
    point_sentence = "Each plotted x–y coordinate with a dot."
    requests_points = point_sentence in str(input_json.get("NLQ") or "")
    if chart_type in {"line_chart", "multi_series_line_chart", "step_chart", "line_with_ci_band"}:
        if has_points and not requests_points:
            errors.append("gold_code adds point marks but the NLQ does not request them")
        if requests_points and not has_points:
            errors.append("NLQ requires point marks but gold_code does not implement them")

    if chart_type == "bubble_chart":
        size_field = _field_name(spec.get("size_field"))
        if not size_field:
            errors.append("bubble_chart chart_spec is missing size_field")
        elif size_field not in encodings.get("size", set()):
            errors.append("bubble_chart gold_code is missing the declared size encoding")

    if chart_type in {
        "faceted_bar_chart", "faceted_scatter", "faceted_histogram", "faceted_stacked_bar"
    }:
        if not _has_facet(tree, encodings):
            errors.append(f"{chart_type} gold_code is missing a facet encoding")

    if chart_type in {"normalized_stacked_bar", "normalized_stacked_area"}:
        has_normalize = any(
            isinstance(node, ast.Constant) and node.value == "normalize"
            for node in ast.walk(tree)
        )
        if not has_normalize and not _has_pre_normalized_stack(gold_code, tree, encodings):
            errors.append(f"{chart_type} gold_code must use stack='normalize'")

    if chart_type == "histogram":
        has_bin = any(
            keyword.arg == "bin"
            and not (
                isinstance(keyword.value, ast.Constant)
                and keyword.value.value in (False, None)
            )
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            for keyword in node.keywords
        )
        if not has_bin:
            errors.append("histogram gold_code is missing a binned quantitative encoding")

    if chart_type in {"violin_plot", "ridgeline"} and not _has_density_estimation(
        gold_code, encodings
    ):
        errors.append(f"{chart_type} gold_code is missing density estimation")

    nlq_lower = str(input_json.get("NLQ") or "").lower()
    if chart_type == "violin_plot" and any(term in nlq_lower for term in ("median", "quartile")):
        if not _has_quantile_summary(gold_code):
            errors.append("violin_plot must compute the 0.25, 0.5, and 0.75 quantiles")

    if _top_level_title_count(tree) > 1:
        errors.append("gold_code defines multiple top-level titles; keep only one")
    return errors


def validate_executed_chart_semantics(gold_df: pd.DataFrame | None, input_json: dict) -> list[str]:
    """Validate the dataframe actually used by the generated chart."""
    if gold_df is None or gold_df.empty:
        return ["gold_df is empty; the chart would be empty"]
    errors: list[str] = []
    spec = input_json.get("chart_spec") or {}
    contract = input_json.get("semantic_contract") or {}
    time_field = str(contract.get("time_field") or "year")
    tf = spec.get("time_filter") or {}
    if time_field in gold_df.columns and tf.get("start") is not None and tf.get("end") is not None:
        years = pd.to_numeric(gold_df[time_field], errors="coerce").dropna()
        if years.empty:
            errors.append(f"gold_df.{time_field} has no usable years")
        elif years.min() < tf["start"] or years.max() > tf["end"]:
            errors.append("gold_df contains years outside chart_spec.time_filter")

    entity_field = str(contract.get("entity_field") or "country")
    entity_values = contract.get("entity_values") or []
    if entity_values:
        if entity_field not in gold_df.columns:
            errors.append(f"gold_df is missing entity field '{entity_field}'")
        else:
            allowed = {str(value) for value in entity_values}
            actual = {str(value) for value in gold_df[entity_field].dropna().unique()}
            extra = sorted(actual - allowed)
            if extra:
                errors.append(f"gold_df contains undeclared entities: {extra}")

    chart_type = spec.get("chart_type")
    if chart_type == "bubble_chart":
        size_field = spec.get("size_field")
        if not size_field or size_field not in gold_df.columns:
            errors.append("bubble_chart gold_df is missing size_field")
        elif pd.to_numeric(gold_df[size_field], errors="coerce").notna().sum() == 0:
            errors.append("bubble_chart size_field has no numeric values")

    if chart_type in {
        "faceted_bar_chart", "faceted_scatter", "faceted_histogram", "faceted_stacked_bar"
    }:
        facet_field = spec.get("facet_field")
        if not facet_field or facet_field not in gold_df.columns:
            errors.append(f"{chart_type} gold_df is missing facet_field")
        elif gold_df[facet_field].nunique(dropna=True) < 2:
            errors.append(f"{chart_type} facet_field must have at least two values")

    if chart_type in {"normalized_stacked_bar", "normalized_stacked_area"}:
        part_field = spec.get("color_field")
        group_field = spec.get("x_field")
        if not part_field or part_field not in gold_df.columns:
            errors.append(f"{chart_type} gold_df is missing its stack-part field")
        elif not group_field or group_field not in gold_df.columns:
            errors.append(f"{chart_type} gold_df is missing its x group field")
        else:
            part_counts = gold_df.groupby(group_field, dropna=False)[part_field].nunique(dropna=True)
            if part_counts.empty or int(part_counts.min()) < 2:
                errors.append(f"{chart_type} requires at least two stack parts per bar")
    return errors


def _year_columns(columns: list[str]) -> list[str]:
    return [c for c in columns if re.fullmatch(r"\d{4}", str(c))]


def build_expected_gold_df(input_json: dict) -> pd.DataFrame:
    snapshot_path = ROOT / input_json["snapshot_path"]
    df = pd.read_csv(snapshot_path)
    mapping = input_json.get("field_mapping") or {}
    df = df.rename(columns={k: v for k, v in mapping.items() if k in df.columns})
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    year_cols = _year_columns(list(df.columns))
    if year_cols:
        if "value" in df.columns:
            df = df.drop(columns=["value"])
        id_vars = [c for c in df.columns if c not in year_cols]
        melt_value_name = "__bv_melt_value__"
        df = df.melt(id_vars=id_vars, var_name="year", value_name=melt_value_name)
        df = df.rename(columns={melt_value_name: "value"})
        df = df.loc[:, ~pd.Index(df.columns).duplicated()]
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
    elif "year" not in df.columns:
        for col in df.columns:
            if "year" in str(col).lower():
                df = df.rename(columns={col: "year"})
                break

    tf = (input_json.get("chart_spec") or {}).get("time_filter") or {}
    start, end = tf.get("start"), tf.get("end")
    if "year" in df.columns and start is not None and end is not None:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df = df[(df["year"] >= start) & (df["year"] <= end)]

    value_col = None
    for cand in ("value", input_json.get("chart_spec", {}).get("y_field")):
        if cand and cand in df.columns:
            value_col = cand
            break
    if value_col is None:
        numeric = df.select_dtypes(include="number").columns.tolist()
        if numeric:
            value_col = numeric[-1]

    if value_col and value_col != "value":
        df = df.rename(columns={value_col: "value"})

    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    if "value" in df.columns:
        val = df["value"]
        if isinstance(val, pd.DataFrame):
            val = val.iloc[:, 0]
        df["value"] = pd.to_numeric(val, errors="coerce")
        df = df.dropna(subset=["value"])

    keep = []
    entity = _entity_column(df)
    if entity:
        keep.append(entity)
    if "year" in df.columns:
        keep.append("year")
    if "value" in df.columns:
        keep.append("value")
    if keep:
        df = df[keep]

    return _standardize_entity_column(df).reset_index(drop=True)


def _normalize_gold_df(gold_df: pd.DataFrame, chart_spec: dict) -> pd.DataFrame:
    df = gold_df.copy()
    df.columns = [str(c) for c in df.columns]
    if "year" not in df.columns:
        x_field = chart_spec.get("x_field")
        if x_field and x_field in df.columns:
            df = df.rename(columns={x_field: "year"})
        else:
            for col in df.columns:
                if "year" in col.lower():
                    df = df.rename(columns={col: "year"})
                    break
    y_field = chart_spec.get("y_field")
    if "value" not in df.columns and y_field and y_field in df.columns:
        df = df.rename(columns={y_field: "value"})
    if "value" not in df.columns:
        numeric = [c for c in df.select_dtypes(include="number").columns if c != "year"]
        if numeric:
            df = df.rename(columns={numeric[0]: "value"})
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
    if "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"])
    return _standardize_entity_column(df).reset_index(drop=True)


def format_data_mismatch_summary(
    expected: pd.DataFrame,
    actual: pd.DataFrame,
    *,
    numeric_eps: float,
    row_coverage: float,
    time_filter: dict | None,
) -> str:
    lines = [
        "reject_code: GOLD_DATA_MISMATCH",
        f"expected_rows: {len(expected)}",
        f"actual_rows: {len(actual)}",
        f"required_row_coverage: {row_coverage}",
        f"numeric_eps: {numeric_eps}",
    ]
    if time_filter:
        lines.append(f"time_filter: {time_filter.get('start')}-{time_filter.get('end')}")
    lines.append(f"expected_columns: {list(expected.columns)}")
    lines.append(f"actual_columns: {list(actual.columns)}")

    if "year" in expected.columns and "year" in actual.columns and "value" in expected.columns and "value" in actual.columns:
        exp = expected[["year", "value"]].copy()
        act = actual[["year", "value"]].copy()
        merged = exp.merge(act, on="year", how="outer", suffixes=("_exp", "_act"), indicator=True)
        mism = merged[
            (merged["_merge"] != "both")
            | (
                ~np.isclose(
                    merged["value_exp"],
                    merged["value_act"],
                    rtol=0,
                    atol=numeric_eps,
                    equal_nan=True,
                )
            )
        ]
        lines.append(f"value_mismatches: {len(mism)}")
        sample = mism.head(5)
        if not sample.empty:
            lines.append("sample_diffs:")
            for _, row in sample.iterrows():
                lines.append(
                    f"  year={row.get('year')}: expected={row.get('value_exp')} actual={row.get('value_act')}"
                )
    return "\n".join(lines)


ENTITY_ALIASES = {
    "country_name": "country",
    "Country Name": "country",
    "entity": "country",
}


def _standardize_entity_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    entity = _entity_column(df)
    if entity and entity in ENTITY_ALIASES:
        df = df.rename(columns={entity: ENTITY_ALIASES[entity]})
    return df


def _entity_column(df: pd.DataFrame) -> str | None:
    for cand in ("country", "country_name", "entity", "Country Name"):
        if cand in df.columns:
            return cand
    for col in df.columns:
        if col not in ("year", "value") and df[col].dtype == object:
            return col
    return None


def check_gold_data_vs_snapshot(
    gold_df: pd.DataFrame,
    input_json: dict,
    config: dict,
) -> tuple[bool, str]:
    # The plotted dataframe may be a semantic subset of the snapshot after
    # removing aggregate entities or applying NLQ filters.  Fidelity therefore
    # means every plotted row/value must come from the snapshot; unused snapshot
    # rows do not make an otherwise faithful chart invalid.
    numeric_eps = 0.0
    row_coverage = 1.0

    expected = _standardize_entity_column(build_expected_gold_df(input_json))
    actual = _standardize_entity_column(
        _normalize_gold_df(gold_df, input_json.get("chart_spec") or {})
    )

    if expected.empty:
        return False, "snapshot comparison produced no expected rows"

    if actual.empty:
        summary = format_data_mismatch_summary(
            expected,
            actual,
            numeric_eps=numeric_eps,
            row_coverage=row_coverage,
            time_filter=(input_json.get("chart_spec") or {}).get("time_filter"),
        )
        return False, summary

    if "year" not in expected.columns or "value" not in expected.columns:
        summary = format_data_mismatch_summary(
            expected,
            actual,
            numeric_eps=numeric_eps,
            row_coverage=row_coverage,
            time_filter=(input_json.get("chart_spec") or {}).get("time_filter"),
        )
        summary += "\nexpected snapshot rows must contain comparable year and value columns"
        return False, summary

    if "year" not in actual.columns or "value" not in actual.columns:
        summary = format_data_mismatch_summary(
            expected,
            actual,
            numeric_eps=numeric_eps,
            row_coverage=row_coverage,
            time_filter=(input_json.get("chart_spec") or {}).get("time_filter"),
        )
        return False, summary

    exp_entity = _entity_column(expected)
    act_entity = _entity_column(actual)
    if exp_entity and not act_entity:
        summary = format_data_mismatch_summary(
            expected,
            actual,
            numeric_eps=numeric_eps,
            row_coverage=row_coverage,
            time_filter=(input_json.get("chart_spec") or {}).get("time_filter"),
        )
        summary += "\ngold_df is missing the snapshot entity key"
        return False, summary

    merge_keys = ["year"]
    if exp_entity and act_entity:
        merge_keys = [exp_entity, "year"]
        if act_entity != exp_entity:
            actual = actual.rename(columns={act_entity: exp_entity})

    exp = expected[merge_keys + ["value"]].copy()
    act = actual[merge_keys + ["value"]].copy()

    # Pair duplicate key/value rows deterministically.  Including the value in
    # the alignment keys preserves exact numeric fidelity while allowing the
    # chart to omit snapshot rows that are outside the requested semantic set.
    aligned_values = merge_keys + ["value"]
    exp = exp.sort_values(aligned_values, kind="stable").reset_index(drop=True)
    act = act.sort_values(aligned_values, kind="stable").reset_index(drop=True)
    exp["__occurrence"] = exp.groupby(aligned_values, dropna=False).cumcount()
    act["__occurrence"] = act.groupby(aligned_values, dropna=False).cumcount()
    aligned_keys = aligned_values + ["__occurrence"]
    merged = exp.merge(
        act,
        on=aligned_keys,
        how="outer",
        indicator=True,
    )

    matched_rows = int((merged["_merge"] == "both").sum())
    coverage = matched_rows / len(act) if len(act) else 0.0
    actual_is_snapshot_subset = coverage == row_coverage and not bool(
        (merged["_merge"] == "right_only").any()
    )
    if not actual_is_snapshot_subset:
        summary = format_data_mismatch_summary(
            expected,
            actual,
            numeric_eps=numeric_eps,
            row_coverage=row_coverage,
            time_filter=(input_json.get("chart_spec") or {}).get("time_filter"),
        )
        summary += f"\nactual_row_coverage: {coverage:.3f}"
        return False, summary

    return True, ""


def write_llm2_call_markdown(
    path: Path,
    *,
    draft_id: str,
    slot_id: str,
    attempt: int,
    model: str,
    system_prompt: str,
    user_prompt: str,
    raw_response: str,
    validation_errors: list[str],
    exec_ok: bool | None,
    exec_stderr: str,
    failure_kind: str | None,
    failure_context: str,
    parsed_gold_code: str | None,
    latency_sec: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    val_status = "passed" if not validation_errors else "failed"
    exec_status = "n/a" if exec_ok is None else ("passed" if exec_ok else "failed")
    parts = [
        f"# LLM-2 Call: {draft_id} (attempt {attempt})",
        "",
        f"- slot_id: {slot_id}",
        f"- model: {model}",
        f"- timestamp: {ts}",
        f"- latency_sec: {latency_sec:.2f}",
        f"- validation: {val_status}",
        f"- exec: {exec_status}",
        "",
        "## System Prompt",
        "",
        system_prompt,
        "",
        "## User Prompt",
        "",
        user_prompt,
        "",
        "## Raw Response",
        "",
        raw_response,
        "",
    ]
    if parsed_gold_code:
        parts.extend(["## Parsed gold_code", "", "```python", parsed_gold_code, "```", ""])
    if failure_kind or failure_context:
        parts.extend(
            [
                "## Failure Context",
                "",
                f"failure_kind: {failure_kind or 'n/a'}",
                "",
                failure_context,
                "",
            ]
        )
    if exec_stderr:
        parts.extend(["## Exec stderr", "", exec_stderr, ""])
    parts.extend(["## Validation", "", f"- errors: {validation_errors}", ""])
    path.write_text("\n".join(parts), encoding="utf-8")


def write_item_trace_llm2(
    trace_path: Path,
    *,
    work: ItemWork,
    config: dict,
    llm_attempts: int,
    passed: bool,
    reject_code: str | None,
    last_failure_kind: str | None,
) -> None:
    existing: dict = {}
    if trace_path.exists():
        existing = json.loads(trace_path.read_text(encoding="utf-8"))
    trace = {
        "item_id": work.item_id,
        "slot_id": work.slot_id,
        "status": "llm2_passed" if passed else "llm2_failed",
        "stages": existing.get("stages", {}),
    }
    trace["stages"]["llm2"] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": config["provider"]["model"],
        "llm_attempts": llm_attempts,
        "last_failure_kind": last_failure_kind,
        "passed": passed,
        "reject_code": reject_code,
    }
    atomic_write_json(trace_path, trace)


def _parse_llm_output(raw: str, item_id: str, parse_retries: int) -> tuple[dict | None, str, list[str]]:
    last_err = ""
    for attempt in range(parse_retries + 1):
        try:
            output = parse_llm_json(raw)
            ok, errors = validate_llm2_output(output, item_id)
            if ok:
                return output, raw, []
            return None, raw, errors
        except json.JSONDecodeError as exc:
            last_err = str(exc)
            if attempt >= parse_retries:
                return None, raw, [f"JSONDecodeError: {last_err}"]
    return None, raw, [f"JSONDecodeError: {last_err}"]


def process_one_item(
    work: ItemWork,
    config: dict,
    client: Any,
    *,
    force: bool,
    logs_root: Path,
    state_path: Path,
) -> ItemResult:
    t0 = time.perf_counter()
    progress_parts: list[str] = []

    cached = get_batch_slot_status(state_path, work.slot_id)
    if not force and cached and cached.get("status") == "ok":
        return ItemResult(
            work.slot_id,
            work.draft_id,
            True,
            "cached",
            0.0,
            llm_attempts=int(cached.get("llm_attempts", 0) or 0),
            cached=True,
            progress_line=f"{work.slot_id} → {work.draft_id} ... SKIP (cached)",
        )

    input_json = build_llm2_input(work)
    item_id = input_json["item_id"]
    snapshot_path = ROOT / input_json["snapshot_path"]
    max_llm_attempts = int(config.get("exec", {}).get("max_retries", 3))
    parse_retries = int(config.get("batch", {}).get("parse_retries", 2))
    stderr_max = int(config.get("exec", {}).get("stderr_max_chars", 4096))
    timeout_sec = float(config.get("exec", {}).get("timeout_sec", 30))
    forbidden = config.get("forbidden_imports", [])
    model = config["provider"]["model"]

    previous_code = ""
    last_failure_kind: str | None = None
    last_reject: str | None = None
    final_output: dict | None = None

    try:
        for attempt in range(max_llm_attempts):
            progress_parts.append(f"attempt {attempt}")
            if attempt == 0:
                system, user = build_messages(input_json)
                failure_kind = None
                failure_context = ""
            else:
                system, user = build_repair_messages(
                    failure_kind=last_failure_kind or FAILURE_EXEC,
                    error_summary=failure_context,
                    previous_gold_code=previous_code,
                    original_input_json=input_json,
                )

            raw = call_llm(client, config, system, user)
            output, raw_used, val_errors = _parse_llm_output(raw, item_id, parse_retries)
            log_path = logs_root / work.draft_id / f"attempt_{attempt}.md"

            if output is None:
                write_llm2_call_markdown(
                    log_path,
                    draft_id=work.draft_id,
                    slot_id=work.slot_id,
                    attempt=attempt,
                    model=model,
                    system_prompt=system,
                    user_prompt=user,
                    raw_response=raw_used,
                    validation_errors=val_errors,
                    exec_ok=None,
                    exec_stderr="",
                    failure_kind=failure_kind,
                    failure_context=failure_context,
                    parsed_gold_code=None,
                    latency_sec=time.perf_counter() - t0,
                )
                last_reject = (
                    "GOLD_PARSE_FAIL"
                    if any("JSONDecodeError" in e for e in val_errors)
                    else "GOLD_SCHEMA_FAIL"
                )
                progress_parts[-1] += " parse FAIL"
                latency = time.perf_counter() - t0
                write_item_trace_llm2(
                    work.draft_dir / "item_trace.json",
                    work=work,
                    config=config,
                    llm_attempts=attempt + 1,
                    passed=False,
                    reject_code=last_reject,
                    last_failure_kind=last_reject,
                )
                update_batch_state(
                    state_path,
                    work.slot_id,
                    {
                        "status": "failed",
                        "draft_id": work.draft_id,
                        "item_id": item_id,
                        "llm_attempts": attempt + 1,
                        "reject_code": last_reject,
                        "errors": val_errors,
                        "latency_sec": round(latency, 2),
                    },
                )
                line = f"{work.slot_id} → {work.draft_id} " + " → ".join(progress_parts) + " FAIL"
                return ItemResult(
                    work.slot_id,
                    work.draft_id,
                    False,
                    "; ".join(val_errors),
                    latency,
                    attempt + 1,
                    progress_line=line,
                )

            gold_code = output["gold_code"]
            previous_code = gold_code
            semantic_errors = validate_gold_code_semantics(
                gold_code,
                input_json,
                output.get("code_metadata") or {},
            )
            if semantic_errors:
                last_failure_kind = FAILURE_SEMANTIC
                failure_context = truncate_text("; ".join(semantic_errors), stderr_max)
                last_reject = "GOLD_SEMANTIC_MISMATCH"
                write_llm2_call_markdown(
                    log_path,
                    draft_id=work.draft_id,
                    slot_id=work.slot_id,
                    attempt=attempt,
                    model=model,
                    system_prompt=system,
                    user_prompt=user,
                    raw_response=raw_used,
                    validation_errors=semantic_errors,
                    exec_ok=None,
                    exec_stderr="",
                    failure_kind=last_failure_kind,
                    failure_context=failure_context,
                    parsed_gold_code=gold_code,
                    latency_sec=time.perf_counter() - t0,
                )
                progress_parts[-1] += " semantic FAIL"
                if attempt >= max_llm_attempts - 1:
                    break
                continue
            exec_result = run_gold_code(
                gold_code,
                snapshot_path,
                timeout_sec=timeout_sec,
                forbidden=forbidden,
            )

            if not exec_result.ok:
                last_failure_kind = (
                    FAILURE_STATIC if exec_result.reject_code == "GOLD_WEB_LEAK" else FAILURE_EXEC
                )
                failure_context = truncate_text(exec_result.stderr, stderr_max)
                last_reject = exec_result.reject_code or "GOLD_EXEC_FAIL"
                write_llm2_call_markdown(
                    log_path,
                    draft_id=work.draft_id,
                    slot_id=work.slot_id,
                    attempt=attempt,
                    model=model,
                    system_prompt=system,
                    user_prompt=user,
                    raw_response=raw_used,
                    validation_errors=[],
                    exec_ok=False,
                    exec_stderr=exec_result.stderr,
                    failure_kind=last_failure_kind,
                    failure_context=failure_context,
                    parsed_gold_code=gold_code,
                    latency_sec=time.perf_counter() - t0,
                )
                progress_parts[-1] += " exec FAIL"
                if attempt >= max_llm_attempts - 1:
                    break
                continue

            data_ok, mismatch_summary = check_gold_data_vs_snapshot(
                exec_result.gold_df, input_json, config
            )
            if not data_ok:
                last_failure_kind = FAILURE_DATA
                failure_context = truncate_text(mismatch_summary, stderr_max)
                last_reject = "GOLD_DATA_MISMATCH"
                write_llm2_call_markdown(
                    log_path,
                    draft_id=work.draft_id,
                    slot_id=work.slot_id,
                    attempt=attempt,
                    model=model,
                    system_prompt=system,
                    user_prompt=user,
                    raw_response=raw_used,
                    validation_errors=[],
                    exec_ok=True,
                    exec_stderr=exec_result.stderr,
                    failure_kind=last_failure_kind,
                    failure_context=failure_context,
                    parsed_gold_code=gold_code,
                    latency_sec=time.perf_counter() - t0,
                )
                progress_parts[-1] += " data FAIL"
                if attempt >= max_llm_attempts - 1:
                    break
                continue

            executed_semantic_errors = validate_executed_chart_semantics(
                exec_result.gold_df,
                input_json,
            )
            if executed_semantic_errors:
                last_failure_kind = FAILURE_SEMANTIC
                failure_context = truncate_text(
                    "; ".join(executed_semantic_errors), stderr_max
                )
                last_reject = "GOLD_SEMANTIC_MISMATCH"
                write_llm2_call_markdown(
                    log_path,
                    draft_id=work.draft_id,
                    slot_id=work.slot_id,
                    attempt=attempt,
                    model=model,
                    system_prompt=system,
                    user_prompt=user,
                    raw_response=raw_used,
                    validation_errors=executed_semantic_errors,
                    exec_ok=True,
                    exec_stderr=exec_result.stderr,
                    failure_kind=last_failure_kind,
                    failure_context=failure_context,
                    parsed_gold_code=gold_code,
                    latency_sec=time.perf_counter() - t0,
                )
                progress_parts[-1] += " semantic FAIL"
                if attempt >= max_llm_attempts - 1:
                    break
                continue

            write_llm2_call_markdown(
                log_path,
                draft_id=work.draft_id,
                slot_id=work.slot_id,
                attempt=attempt,
                model=model,
                system_prompt=system,
                user_prompt=user,
                raw_response=raw_used,
                validation_errors=[],
                exec_ok=True,
                exec_stderr=exec_result.stderr,
                failure_kind=None,
                failure_context="",
                parsed_gold_code=gold_code,
                latency_sec=time.perf_counter() - t0,
            )
            final_output = output
            progress_parts[-1] += " OK"
            latency = time.perf_counter() - t0
            atomic_write_json(work.draft_dir / "llm2_output.json", final_output)
            write_item_trace_llm2(
                work.draft_dir / "item_trace.json",
                work=work,
                config=config,
                llm_attempts=attempt + 1,
                passed=True,
                reject_code=None,
                last_failure_kind=None,
            )
            update_batch_state(
                state_path,
                work.slot_id,
                {
                    "status": "ok",
                    "draft_id": work.draft_id,
                    "item_id": item_id,
                    "llm_attempts": attempt + 1,
                    "reject_code": None,
                    "latency_sec": round(latency, 2),
                },
            )
            line = f"{work.slot_id} → {work.draft_id} " + " → ".join(progress_parts) + f" ({latency:.1f}s)"
            return ItemResult(work.slot_id, work.draft_id, True, None, latency, attempt + 1, progress_line=line)

        latency = time.perf_counter() - t0
        write_item_trace_llm2(
            work.draft_dir / "item_trace.json",
            work=work,
            config=config,
            llm_attempts=max_llm_attempts,
            passed=False,
            reject_code=last_reject,
            last_failure_kind=last_failure_kind,
        )
        update_batch_state(
            state_path,
            work.slot_id,
            {
                "status": "failed",
                "draft_id": work.draft_id,
                "item_id": item_id,
                "llm_attempts": max_llm_attempts,
                "reject_code": last_reject,
                "last_failure_kind": last_failure_kind,
                "error": failure_context[:500],
                "latency_sec": round(latency, 2),
            },
        )
        line = f"{work.slot_id} → {work.draft_id} " + " → ".join(progress_parts) + " FAIL"
        return ItemResult(
            work.slot_id,
            work.draft_id,
            False,
            failure_context or last_reject,
            latency,
            max_llm_attempts,
            progress_line=line,
        )

    except Exception:
        latency = time.perf_counter() - t0
        tb = traceback.format_exc()
        log_path = logs_root / work.draft_id / "attempt_error.md"
        write_llm2_call_markdown(
            log_path,
            draft_id=work.draft_id,
            slot_id=work.slot_id,
            attempt=-1,
            model=model,
            system_prompt="",
            user_prompt="",
            raw_response=tb,
            validation_errors=["exception during LLM-2 processing"],
            exec_ok=None,
            exec_stderr=tb,
            failure_kind="exception",
            failure_context=tb,
            parsed_gold_code=None,
            latency_sec=latency,
        )
        update_batch_state(
            state_path,
            work.slot_id,
            {
                "status": "failed",
                "draft_id": work.draft_id,
                "item_id": work.item_id,
                "error": tb.splitlines()[-1] if tb else "unknown",
            },
        )
        return ItemResult(work.slot_id, work.draft_id, False, tb, latency, progress_line=f"{work.slot_id} EXCEPTION")
