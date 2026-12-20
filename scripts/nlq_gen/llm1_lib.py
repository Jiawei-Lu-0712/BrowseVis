"""LLM-1 helpers — prompts, API calls, parse, validate, logging."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
STAGE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config" / "llm1.yaml"
CHART_TYPES_PATH = ROOT / "config" / "chart_types.yaml"
SYSTEM_PROMPT_PATH = STAGE_DIR / "llm1_system_en.txt"
USER_TEMPLATE_PATH = STAGE_DIR / "llm1_user_template_en.txt"

FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_DRAFT_ID_LOCK = threading.Lock()
_BATCH_STATE_LOCK = threading.Lock()

LINE_POINT_SENTENCE = "Each plotted x–y coordinate with a dot."
_INTERACTION_REQUEST_RE = re.compile(
    r"\b(?:tooltip|tooltips|hover|mouseover|brush|brushable|zoom|click(?:able)?\s+legend|"
    r"legend\s+(?:click|filter|toggle)|toggle\s+(?:a\s+)?series|select\s+a\s+range)\b",
    re.IGNORECASE,
)
_DIMENSION_ALIASES = {
    "continent": "continent",
    "continents": "continent",
    "region": "region",
    "regions": "region",
    "income group": "income_group",
    "income_group": "income_group",
    "income level": "income_group",
    "world region": "region",
}
_KNOWN_COUNTRY_NAMES = frozenset(
    {
        "Argentina", "Australia", "Austria", "Belgium", "Brazil", "Canada",
        "China", "France", "Germany", "India", "Indonesia", "Italy", "Japan",
        "Mexico", "Netherlands", "Poland", "Portugal", "Russia",
        "Russian Federation", "Saudi Arabia", "South Africa", "South Korea",
        "Korea, Rep.", "Spain", "Sweden", "Switzerland", "Turkey", "Turkiye",
        "Türkiye", "United Kingdom", "United States",
    }
)
_COUNTRY_ALIASES = {
    "russia": "russian federation",
    "south korea": "korea, rep.",
    "korea, south": "korea, rep.",
    "turkey": "turkiye",
    "türkiye": "turkiye",
}
_DERIVED_CHART_FIELDS = frozenset(
    {
        "count", "density", "cumulative_count", "cumulative_probability",
        "rank", "share", "percentage", "lower", "upper",
    }
)

INTERACTION_NONE = "none"
INTERACTION_ALIASES = {
    "none": INTERACTION_NONE,
    "no_interaction": INTERACTION_NONE,
    "null": INTERACTION_NONE,
    "tooltips": "tooltip",
    "hover": "hover_highlight",
    "hover_highlight": "hover_highlight",
    "highlight": "hover_highlight",
    "legend": "legend_filter",
    "legend_filter": "legend_filter",
    "legend_selection": "legend_filter",
}

INTERACTION_AUXILIARIES = {
    "tooltip": frozenset({"hover_highlight", "legend_filter"}),
    "hover_highlight": frozenset({"tooltip"}),
    "legend_filter": frozenset({"tooltip"}),
}
NLQ_KEYWORDS_BY_INTERACTION = {
    "tooltip": (
        "hover", "tooltip", "read exact", "read the exact", "on mouseover",
        "reveal", "show exact", "display exact",
    ),
    "hover_highlight": (
        "hover", "highlight", "mouseover", "emphasize", "follow individual",
    ),
    "legend_filter": (
        "legend", "click", "filter", "toggle", "select series", "show or hide",
        "filter countries in and out",
    ),
}


def interaction_allows_auxiliary(primary: str, auxiliary: str) -> bool:
    """Return whether the released dataset permits an auxiliary interaction."""
    return auxiliary in INTERACTION_AUXILIARIES.get(primary, frozenset())


def load_chart_types_config(path: Path = CHART_TYPES_PATH) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_interaction_config(path: Path = CHART_TYPES_PATH) -> dict:
    cfg = load_chart_types_config(path)
    return cfg.get("interactions") or {}


def normalize_interaction(raw: str | None) -> str:
    if raw is None or str(raw).strip() == "":
        return INTERACTION_NONE
    key = str(raw).strip().lower()
    return INTERACTION_ALIASES.get(key, key)


def interactions_for_chart_type(chart_type: str, path: Path = CHART_TYPES_PATH) -> list[str]:
    cfg = load_interaction_config(path)
    by_type = cfg.get("by_chart_type") or {}
    if chart_type in by_type:
        return list(by_type.get(chart_type) or [])
    return list(cfg.get("allowed") or ["tooltip"])


def validate_interaction_choice(
    interaction: str,
    chart_type: str,
    *,
    color_field: str | None = None,
    path: Path = CHART_TYPES_PATH,
) -> tuple[str, list[str]]:
    """Return normalized interaction and validation warnings."""
    normalized = normalize_interaction(interaction)
    warnings: list[str] = []
    cfg = load_interaction_config(path)
    allowed_global = set(cfg.get("allowed") or [])

    if normalized == INTERACTION_NONE:
        return normalized, warnings

    if normalized not in allowed_global:
        warnings.append(f"unknown interaction '{interaction}', fallback to none")
        return INTERACTION_NONE, warnings

    per_chart = interactions_for_chart_type(chart_type, path)
    if normalized not in per_chart:
        warnings.append(
            f"interaction '{normalized}' not allowed for chart_type '{chart_type}', fallback to none"
        )
        return INTERACTION_NONE, warnings

    if normalized == "legend_filter" and not color_field:
        warnings.append("legend_filter requires color_field, fallback to none")
        return INTERACTION_NONE, warnings

    return normalized, warnings


def nlq_mentions_interaction(nlq: str, interaction: str) -> bool:
    if interaction == INTERACTION_NONE:
        return True
    lower = nlq.lower()
    keywords = NLQ_KEYWORDS_BY_INTERACTION.get(interaction, ())
    return any(kw in lower for kw in keywords)


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_allowed_chart_types(path: Path = CHART_TYPES_PATH) -> list[str]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)["allowed"]


def strip_markdown_fences(text: str) -> str:
    t = text.strip()
    match = JSON_FENCE_RE.search(t)
    if match:
        return match.group(1).strip()
    if t.startswith("```"):
        t = FENCE_RE.sub("", t).strip()
    return t


def parse_llm_json(text: str) -> dict:
    cleaned = strip_markdown_fences(text)
    return json.loads(cleaned)


def slot_for_llm(slot: dict) -> dict:
    skip = {"mine_meta"}
    return {k: v for k, v in slot.items() if k not in skip}


def build_messages(slot: dict, config: dict) -> tuple[str, str]:
    system = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    template = USER_TEMPLATE_PATH.read_text(encoding="utf-8")
    slot_json = json.dumps(slot_for_llm(slot), indent=2, ensure_ascii=False)
    forbidden_json = json.dumps(config.get("forbidden_terms", []), indent=2)
    user = template.format(slot_json=slot_json, forbidden_terms_json=forbidden_json)
    return system, user


CHART_TYPE_ALIASES = {
    "line": "line_chart",
    "bar": "bar_chart",
    "scatter": "scatter_plot",
    "stacked_bar": "stacked_bar_chart",
    "pie": "pie_chart",
    "histogram": "histogram",
    "boxplot": "boxplot",
    "box_plot": "boxplot",
    "violin": "violin_plot",
    "violin_plot": "violin_plot",
    "ridgeline": "ridgeline",
    "heatmap": "heatmap",
    "bubble": "bubble_chart",
    "donut": "donut_chart",
    "waterfall": "waterfall_chart",
    "sorted_bar": "sorted_bar_chart",
    "diverging_bar": "diverging_bar_chart",
    "normalized_stacked_bar": "normalized_stacked_bar",
    "normalized_stacked_area": "normalized_stacked_area",
    "faceted_bar": "faceted_bar_chart",
    "faceted_histogram": "faceted_histogram",
    "faceted_stacked_bar": "faceted_stacked_bar",
    "scatter_with_regression": "scatter_with_regression",
    "bump": "bump_chart",
    "dual_axis": "layered_dual_axis",
    "layered_dual_axis": "layered_dual_axis",
    "bar_line_dual_axis": "bar_line_dual_axis",
    "line_with_ci_band": "line_with_ci_band",
}


def normalize_chart_spec(spec: dict, allowed_chart_types: list[str]) -> dict:
    if not spec:
        return spec
    ct = spec.get("chart_type")
    if isinstance(ct, str):
        alias = CHART_TYPE_ALIASES.get(ct.strip().lower())
        if alias:
            spec = {**spec, "chart_type": alias}
        elif ct in allowed_chart_types:
            spec = {**spec, "chart_type": ct}
    interaction, _warnings = validate_interaction_choice(
        spec.get("interaction", INTERACTION_NONE),
        spec.get("chart_type", ""),
        color_field=spec.get("color_field"),
    )
    spec = {**spec, "interaction": interaction}
    return spec


def _contains_forbidden(text: str, forbidden: list[str]) -> str | None:
    lower = text.lower()
    for term in forbidden:
        if term.lower() in lower:
            return term
    return None


def _validate_chart_time_filter(
    spec: dict,
    slot: dict,
    prefix: str,
    errors: list[str],
) -> None:
    tf = spec.get("time_filter")
    if not isinstance(tf, dict):
        errors.append(f"{prefix}: missing chart_spec.time_filter")
        return
    for key in ("start", "end"):
        if key not in tf:
            errors.append(f"{prefix}: time_filter missing '{key}'")
            return
    start, end = tf["start"], tf["end"]
    if type(start) is not int or type(end) is not int:
        errors.append(
            f"{prefix}: time_filter.start/end must be JSON integers, "
            f"got {type(start).__name__}/{type(end).__name__}"
        )
        return
    if start != slot.get("time_start") or end != slot.get("time_end"):
        errors.append(
            f"{prefix}: time_filter {start}-{end} != slot "
            f"{slot.get('time_start')}-{slot.get('time_end')}"
        )


def _normalize_field(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def _declared_semantic_fields(slot: dict) -> set[str]:
    contract = slot.get("semantic_contract") or {}
    values: list[object] = [
        contract.get("entity_field"),
        contract.get("time_field"),
        contract.get("facet_field"),
        contract.get("size_field"),
        slot.get("group_field"),
        slot.get("facet_field"),
        slot.get("size_field"),
    ]
    for key in ("measure_fields", "group_fields", "available_fields", "heatmap_dimensions"):
        raw = contract.get(key) or slot.get(key) or []
        if isinstance(raw, list):
            values.extend(raw)
    plan = slot.get("multi_source_plan") or {}
    values.extend(
        source.get("field")
        for source in plan.get("sources", [])
        if isinstance(source, dict) and source.get("field")
    )
    if slot.get("composition_parts"):
        values.extend(("composition_part", "part", "sector"))
    return {_normalize_field(value) for value in values if value}


def _validate_dimensions(spec: dict, nlq: str, slot: dict, prefix: str, errors: list[str]) -> None:
    declared = _declared_semantic_fields(slot)
    checked: set[str] = set()
    for key in ("x_field", "y_field", "color_field", "facet_field", "size_field"):
        field = _normalize_field(spec.get(key))
        if not field:
            continue
        for alias, canonical in _DIMENSION_ALIASES.items():
            alias_norm = _normalize_field(alias)
            if alias_norm in field and canonical not in declared and alias_norm not in declared:
                if canonical not in checked:
                    errors.append(f"{prefix}: undeclared dimension '{canonical}'")
                    checked.add(canonical)
    lower = nlq.lower()
    for alias, canonical in _DIMENSION_ALIASES.items():
        if re.search(
            rf"\b(?:by|across|per|colored by|faceted by)\s+(?:the\s+)?{re.escape(alias)}\b",
            lower,
        ):
            alias_norm = _normalize_field(alias)
            if canonical not in declared and alias_norm not in declared and canonical not in checked:
                errors.append(f"{prefix}: undeclared dimension '{canonical}'")
                checked.add(canonical)


def _validate_declared_fields(spec: dict, slot: dict, prefix: str, errors: list[str]) -> None:
    declared = _declared_semantic_fields(slot) | _DERIVED_CHART_FIELDS
    for key in ("x_field", "y_field", "color_field", "facet_field", "size_field"):
        raw = spec.get(key)
        if raw in (None, ""):
            continue
        field = _normalize_field(raw)
        if field not in declared:
            errors.append(f"{prefix}: undeclared field '{field}' in chart_spec.{key}")


def _validate_nlq_time_range(nlq: str, slot: dict, prefix: str, errors: list[str]) -> None:
    start = slot.get("time_start")
    end = slot.get("time_end")
    if type(start) is not int or type(end) is not int:
        return
    if start == end:
        if not re.search(rf"\b{start}\b", nlq):
            errors.append(f"{prefix}: NLQ must explicitly mention year {start}")
        return
    range_patterns = (
        rf"\bfrom\s+{start}\s+(?:to|through|until)\s+{end}\b",
        rf"\bbetween\s+{start}\s+and\s+{end}\b",
        rf"\b{start}\s*(?:-|–|—|to|through)\s*{end}\b",
    )
    if not any(re.search(pattern, nlq, re.IGNORECASE) for pattern in range_patterns):
        errors.append(f"{prefix}: NLQ must describe {start}-{end} as a continuous range")


def _validate_interaction(spec: dict, nlq: str, slot: dict, prefix: str, errors: list[str]) -> None:
    interaction = spec.get("interaction", INTERACTION_NONE)
    slot_interaction = slot.get("interaction")
    if slot_interaction is not None:
        expected, _ = validate_interaction_choice(
            slot_interaction,
            spec.get("chart_type", ""),
            color_field=spec.get("color_field"),
        )
        if interaction != expected:
            errors.append(f"{prefix}: interaction '{interaction}' != slot interaction '{expected}'")
    if interaction == INTERACTION_NONE:
        if _INTERACTION_REQUEST_RE.search(nlq):
            errors.append(f"{prefix}: NLQ requests interaction but interaction is 'none'")
    elif not nlq_mentions_interaction(nlq, interaction):
        errors.append(f"{prefix}: NLQ must explicitly state interaction '{interaction}'")


def _validate_entities(nlq: str, slot: dict, prefix: str, errors: list[str]) -> None:
    contract = slot.get("semantic_contract") or {}
    raw_allowed = contract.get("entity_values") or slot.get("entity_values") or []
    if not raw_allowed:
        entities = slot.get("entities") or []
        abstract = {"all countries", "g20 members", "top countries"}
        raw_allowed = [entity for entity in entities if str(entity).lower() not in abstract]
    if not raw_allowed:
        return
    def canonical(value: object) -> str:
        folded = str(value).casefold()
        return _COUNTRY_ALIASES.get(folded, folded)

    allowed = {canonical(value) for value in raw_allowed}
    lower = nlq.casefold()
    mentioned: set[str] = set()
    for country in sorted(_KNOWN_COUNTRY_NAMES, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(country.casefold())}(?!\w)", lower):
            country_canonical = canonical(country)
            mentioned.add(country_canonical)
            if country_canonical not in allowed:
                errors.append(f"{prefix}: undeclared entity '{country}'")
    scope = str(contract.get("entity_scope") or "").casefold()
    scope_stated = scope in {"g7", "g20", "brics"} and re.search(
        rf"(?<!\w){re.escape(scope)}(?!\w)", lower
    )
    if not scope_stated:
        missing = sorted(
            str(value)
            for value in raw_allowed
            if canonical(value) not in mentioned
            and not re.search(rf"(?<!\w){re.escape(str(value).casefold())}(?!\w)", lower)
        )
        if missing:
            errors.append(f"{prefix}: NLQ is missing declared entities: {missing}")


def _validate_chart_specific_spec(spec: dict, nlq: str, prefix: str, errors: list[str]) -> None:
    chart_type = spec.get("chart_type")
    if chart_type == "bubble_chart" and not spec.get("size_field"):
        errors.append(f"{prefix}: bubble_chart requires chart_spec.size_field")
    if chart_type in {
        "faceted_bar_chart", "faceted_scatter", "faceted_histogram", "faceted_stacked_bar"
    } and not spec.get("facet_field"):
        errors.append(f"{prefix}: {chart_type} requires chart_spec.facet_field")
    show_points = bool(spec.get("show_points", False))
    mentions_points = LINE_POINT_SENTENCE in nlq
    if show_points and not mentions_points:
        errors.append(f"{prefix}: show_points requires exact NLQ point sentence")
    if mentions_points and not show_points:
        errors.append(f"{prefix}: NLQ point sentence requires chart_spec.show_points=true")


def validate_llm1_output(
    output: dict,
    slot: dict,
    forbidden_terms: list[str],
    allowed_chart_types: list[str],
) -> tuple[bool, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if output.get("slot_id") != slot.get("slot_id"):
        errors.append(
            f"slot_id mismatch: {output.get('slot_id')} != {slot.get('slot_id')}"
        )

    candidates = output.get("candidates") or []
    reject = output.get("reject_suggestion")

    if reject:
        if candidates:
            errors.append("reject_suggestion set but candidates non-empty")
    elif len(candidates) != 3:
        errors.append(f"expected 3 candidates, got {len(candidates)}")

    for i, cand in enumerate(candidates):
        prefix = f"candidates[{i}]"
        nlq = cand.get("NLQ", "")
        if not nlq:
            errors.append(f"{prefix}: missing NLQ")
        hit = _contains_forbidden(nlq, forbidden_terms)
        if hit:
            errors.append(f"{prefix}: forbidden term '{hit}' in NLQ")
        nlq_lower = nlq.lower()
        if "http://" in nlq_lower or "https://" in nlq_lower or "www." in nlq_lower:
            errors.append(f"{prefix}: URL leak in NLQ")
        if "in the provided data" in nlq_lower:
            errors.append(f"{prefix}: forbidden placeholder 'in the provided data'")
        spec = normalize_chart_spec(cand.get("chart_spec") or {}, allowed_chart_types)
        cand["chart_spec"] = spec
        ct = spec.get("chart_type")
        if ct not in allowed_chart_types:
            errors.append(f"{prefix}: invalid chart_type '{ct}'")
        if ct != slot.get("chart_type"):
            errors.append(
                f"{prefix}: chart_type '{ct}' != slot '{slot.get('chart_type')}'"
            )
        _validate_chart_time_filter(spec, slot, prefix, errors)
        _validate_nlq_time_range(nlq, slot, prefix, errors)
        _validate_dimensions(spec, nlq, slot, prefix, errors)
        _validate_declared_fields(spec, slot, prefix, errors)
        _validate_interaction(spec, nlq, slot, prefix, errors)
        _validate_entities(nlq, slot, prefix, errors)
        _validate_chart_specific_spec(spec, nlq, prefix, errors)
        sc = cand.get("self_check")
        if sc is None:
            warnings.append(f"{prefix}: missing self_check")
        elif not isinstance(sc, dict):
            warnings.append(
                f"{prefix}: self_check must be object with boolean flags, "
                f"got {type(sc).__name__}"
            )
        else:
            for key in (
                "has_explicit_time_range",
                "requires_web_browsing",
                "visualization_necessary",
                "no_source_leak",
                "no_forbidden_terms",
                "interaction_stated_in_nlq",
            ):
                if key not in sc:
                    warnings.append(f"{prefix}: missing self_check.{key}")
                elif sc[key] is not True:
                    warnings.append(f"{prefix}: self_check.{key} is not true")

    rec = output.get("recommended_index")
    if not reject and rec not in (0, 1, 2):
        errors.append(f"recommended_index must be 0-2, got {rec}")

    return len(errors) == 0, errors, warnings


def create_client(config: dict) -> OpenAI:
    from scripts.llm.provider_config import get_provider_block, load_providers_config, resolve_api_key

    provider = config.get("provider", {})
    providers = load_providers_config().get("providers", {})
    api_key = None
    base_url = provider.get("base_url")
    timeout = float(provider.get("timeout_sec", 120))

    if provider.get("provider_id"):
        block = get_provider_block(str(provider["provider_id"]))
        api_key = resolve_api_key(block, providers)
        base_url = block.get("base_url", base_url)
        timeout = float(block.get("timeout_sec", timeout))
    elif provider.get("api_key"):
        api_key = str(provider["api_key"])
    else:
        env_key = provider.get("api_key_env")
        if env_key:
            api_key = os.environ.get(env_key)
        if not api_key:
            try:
                block = get_provider_block("deepseek")
                api_key = resolve_api_key(block, providers)
                if not base_url:
                    base_url = block.get("base_url")
            except RuntimeError:
                pass
    if not api_key:
        raise RuntimeError("Missing api_key in llm_providers.yaml or env")
    if not base_url:
        raise RuntimeError("Missing provider base_url")
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)


def call_llm(client: OpenAI, config: dict, system: str, user: str) -> str:
    provider = config["provider"]
    max_retries = int(provider["max_retries"])
    backoff = float(provider["retry_backoff_sec"])
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            kwargs: dict = {
                "model": provider["model"],
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            batch = config.get("batch", {})
            if batch.get("temperature") is not None and not batch.get("omit_temperature"):
                kwargs["temperature"] = float(batch["temperature"])
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content
            if not content:
                raise ValueError("Empty LLM response")
            return content
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff * (2**attempt))
            else:
                raise
    raise last_exc  # pragma: no cover


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def write_call_markdown(
    path: Path,
    draft_id: str,
    slot_id: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    raw_response: str,
    validation_errors: list[str],
    validation_warnings: list[str],
    latency_sec: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    status = "passed" if not validation_errors else "failed"
    parts = [
        f"# LLM-1 Call: {draft_id}",
        "",
        f"- slot_id: {slot_id}",
        f"- model: {model}",
        f"- timestamp: {ts}",
        f"- latency_sec: {latency_sec:.2f}",
        f"- validation: {status}",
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
        "## Validation",
        "",
        f"- errors: {validation_errors}",
        f"- warnings: {validation_warnings}",
        "",
    ]
    path.write_text("\n".join(parts), encoding="utf-8")


def next_draft_id(trace_root: Path | None = None) -> str:
    root = trace_root or ROOT / "item_trace"
    root.mkdir(parents=True, exist_ok=True)
    counter_path = root / "draft_counter.txt"
    with _DRAFT_ID_LOCK:
        n = 0
        if counter_path.exists():
            n = int(counter_path.read_text(encoding="utf-8").strip() or "0")
        n += 1
        counter_path.write_text(str(n), encoding="utf-8")
        return f"draft_{n:04d}"


def load_batch_state(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_batch_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, state)


def get_batch_slot_status(path: Path, slot_id: str) -> dict | None:
    with _BATCH_STATE_LOCK:
        state = load_batch_state(path)
        return state.get(slot_id)


def update_batch_state(path: Path, slot_id: str, entry: dict) -> None:
    with _BATCH_STATE_LOCK:
        state = load_batch_state(path)
        state[slot_id] = entry
        save_batch_state(path, state)
