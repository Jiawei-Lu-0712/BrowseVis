"""Entity/column alias alignment for L1 numeric and L2 data_mapping.


column_coverage / entity_match keep exact matching; L1 numeric_accuracy uses
agent table vs gold snapshot. L2 data_mapping uses chart-extracted tables only.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

NUMERIC_SCORING_MODE: str = "ratio"

_ENTITY_ALIAS_GROUPS: list[tuple[str, list[str]]] = [
    ("United States", ["United States", "US", "USA", "U.S.", "U.S.A.", "America"]),
    ("United Kingdom", ["United Kingdom", "UK", "U.K.", "Britain", "Great Britain"]),
    ("Korea, Rep.", ["Korea, Rep.", "South Korea", "Republic of Korea"]),
    ("Russian Federation", ["Russian Federation", "Russia"]),
    ("Iran, Islamic Rep.", ["Iran, Islamic Rep.", "Iran"]),
    ("Egypt, Arab Rep.", ["Egypt, Arab Rep.", "Egypt"]),
    ("Venezuela, RB", ["Venezuela, RB", "Venezuela"]),
    ("Turkiye", ["Turkiye", "Turkey", "Türkiye"]),
    ("Czechia", ["Czechia", "Czech Republic"]),
    ("Slovak Republic", ["Slovak Republic", "Slovakia"]),
    ("Hong Kong SAR, China", ["Hong Kong SAR, China", "Hong Kong"]),
    ("Macao SAR, China", ["Macao SAR, China", "Macao"]),
    ("Netherlands", ["Netherlands", "Holland"]),
    ("China", ["China", "PRC"]),
]

# ISO-ish codes → canonical Country Name (subset of COUNTRY_CODE_ALIASES).
_CODE_TO_CANONICAL: dict[str, str] = {
    "USA": "United States",
    "US": "United States",
    "CAN": "Canada",
    "BRA": "Brazil",
    "CHN": "China",
    "IND": "India",
    "DEU": "Germany",
    "JPN": "Japan",
    "GBR": "United Kingdom",
    "FRA": "France",
    "ITA": "Italy",
    "RUS": "Russian Federation",
    "ZAF": "South Africa",
    "TUR": "Turkiye",
}

_YEAR_RE = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_YEAR_COLUMN_RE = re.compile(r"^\d{4}$")

METADATA_COLUMNS = frozenset(
    {
        "Country Name",
        "Country Code",
        "Indicator Name",
        "Indicator Code",
        "country",
        "Country",
        "country_code",
        "indicator_name",
        "indicator_code",
        "indicator",
    }
)

_METADATA_COLUMN_KEYS = frozenset(str(name).strip().casefold() for name in METADATA_COLUMNS)
_UNNAMED_EXPORT_RE = re.compile(r"^unnamed:\s*\d+$", re.IGNORECASE)
_INDICATOR_NAME_DIMENSION_KEYS = frozenset(
    {"indicator name", "indicator_name", "indicator"}
)
_INDICATOR_CODE_DIMENSION_KEYS = frozenset(
    {"indicator code", "indicator_code"}
)
_INDICATOR_DIMENSION_KEYS = (
    _INDICATOR_NAME_DIMENSION_KEYS | _INDICATOR_CODE_DIMENSION_KEYS
)
_SEMANTIC_STOPWORDS = frozenset(
    {
        "a",
        "added",
        "and",
        "as",
        "at",
        "by",
        "for",
        "gdp",
        "including",
        "of",
        "percent",
        "percentage",
        "share",
        "the",
        "total",
        "value",
    }
)
_INDICATOR_CODE_TOKEN_ALIASES = {
    "agr": "agriculture",
    "ind": "industry",
    "srv": "services",
}


def _norm_key(name: str) -> str:
    return str(name).strip().casefold()


def is_metadata_column(name: str) -> bool:
    """Return whether *name* is non-data metadata or a CSV index artifact."""
    raw = str(name).strip()
    return _norm_key(raw) in _METADATA_COLUMN_KEYS or bool(
        _UNNAMED_EXPORT_RE.fullmatch(raw)
    )


def _is_indicator_dimension_column(name: str) -> bool:
    return _norm_key(name) in _INDICATOR_DIMENSION_KEYS


def _is_indicator_name_dimension_column(name: str) -> bool:
    return _norm_key(name) in _INDICATOR_NAME_DIMENSION_KEYS


def _is_indicator_code_dimension_column(name: str) -> bool:
    return _norm_key(name) in _INDICATOR_CODE_DIMENSION_KEYS


def _semantic_tokens(value: object) -> frozenset[str]:
    tokens = re.findall(r"[a-z0-9]+", str(value).casefold())
    return frozenset(token for token in tokens if token not in _SEMANTIC_STOPWORDS)


def _indicator_code_semantic_tokens(value: object) -> frozenset[str]:
    parts = re.findall(r"[a-z0-9]+", str(value).casefold())
    return frozenset(
        _INDICATOR_CODE_TOKEN_ALIASES[part]
        for part in parts
        if part in _INDICATOR_CODE_TOKEN_ALIASES
    )


def _series_component_match(left: str, right: str, *, allow_year_alias: bool) -> bool:
    if _norm_key(left) == _norm_key(right):
        return True
    if allow_year_alias:
        left_year = _year_token(left)
        right_year = _year_token(right)
        if left_year and left_year == right_year:
            return True
    left_tokens = _semantic_tokens(left)
    right_tokens = _semantic_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    left_code_tokens = _indicator_code_semantic_tokens(left)
    right_code_tokens = _indicator_code_semantic_tokens(right)
    if left_code_tokens and left_code_tokens <= right_tokens:
        return True
    if right_code_tokens and right_code_tokens <= left_tokens:
        return True
    return left_tokens <= right_tokens or right_tokens <= left_tokens


def _series_key_match(
    left: tuple[str, ...],
    right: tuple[str, ...],
    *,
    allow_year_alias: bool,
) -> bool:
    if len(left) != len(right):
        return False
    unmatched = list(right)
    for component in left:
        matches = [
            idx
            for idx, candidate in enumerate(unmatched)
            if _series_component_match(
                component, candidate, allow_year_alias=allow_year_alias
            )
        ]
        if len(matches) != 1:
            return False
        unmatched.pop(matches[0])
    return not unmatched


def _series_key_display(key: tuple[str, ...]) -> str:
    return " | ".join(key)


def _semantic_cell_records(
    df: pd.DataFrame,
    *,
    canonicalize_entities: bool,
) -> tuple[str, list[dict[str, Any]], list[str], list[str]] | None:
    if df is None or df.empty or df.shape[1] == 0:
        return None

    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    entity_col = _entity_column(work)
    if entity_col is None:
        return None

    dimensions: list[str] = []
    measures: list[str] = []
    for column in work.columns:
        name = str(column).strip()
        if name == entity_col:
            continue
        if _is_indicator_dimension_column(name) or _is_period_column(name):
            dimensions.append(name)
            continue
        if is_metadata_column(name):
            continue
        numeric = pd.to_numeric(work[column], errors="coerce")
        if numeric.notna().any() or _YEAR_COLUMN_RE.fullmatch(name):
            measures.append(name)
        elif work[column].notna().any():
            dimensions.append(name)

    if not measures:
        return None

    # Indicator Name / Indicator Code are transport metadata unless repeated
    # entity rows need them to identify distinct observations. Keeping them for
    # an entity-unique table would incorrectly turn unrelated per-row labels
    # into value-series coordinates.
    entity_values = work[entity_col].dropna().astype(str).str.strip()
    entity_values = entity_values[entity_values.ne("")]
    if not entity_values.duplicated().any():
        dimensions = [
            name for name in dimensions if not _is_indicator_dimension_column(name)
        ]

    # Gold chart frames often retain verbose Indicator Name metadata and add a
    # concise derived dimension such as ``sector``. When those columns are a
    # one-to-one relabeling, keep the derived dimension and discard the verbose
    # metadata dimension. Indicator Name remains available when it is the only
    # dimension.
    def dimensions_are_bijective(left: str, right: str) -> bool:
        pairs = work[[left, right]].dropna().drop_duplicates()
        if pairs.empty:
            return False
        return (
            pairs[left].nunique(dropna=True)
            == pairs[right].nunique(dropna=True)
            == len(pairs)
        )

    derived_dimensions = [
        name for name in dimensions if not _is_indicator_dimension_column(name)
    ]
    for indicator_dimension in list(dimensions):
        if not _is_indicator_dimension_column(indicator_dimension):
            continue
        if any(
            dimensions_are_bijective(indicator_dimension, derived_dimension)
            for derived_dimension in derived_dimensions
        ):
            dimensions.remove(indicator_dimension)

    # If the snapshot has both name and code, retain the human-readable name.
    indicator_names = [
        name for name in dimensions if _is_indicator_name_dimension_column(name)
    ]
    for indicator_code in list(dimensions):
        if not _is_indicator_code_dimension_column(indicator_code):
            continue
        if any(
            dimensions_are_bijective(indicator_code, indicator_name)
            for indicator_name in indicator_names
        ):
            dimensions.remove(indicator_code)

    axis_values: dict[str, list[str]] = {name: [] for name in dimensions}
    axis_values["__measure__"] = []
    cells: list[dict[str, Any]] = []
    for _, row in work.iterrows():
        for measure in measures:
            raw_entity = "" if pd.isna(row[entity_col]) else str(row[entity_col]).strip()
            cell: dict[str, Any] = {
                "__entity__": (
                    resolve_entity_key(raw_entity)
                    if canonicalize_entities
                    else raw_entity
                ),
                "__value__": row[measure],
            }
            for dimension in dimensions:
                raw = row[dimension]
                value = "" if pd.isna(raw) else str(raw).strip()
                cell[dimension] = value
                axis_values[dimension].append(value)
            cell["__measure__"] = measure
            axis_values["__measure__"].append(measure)
            cells.append(cell)

    active_axes = [
        axis
        for axis, values in axis_values.items()
        if len({_norm_key(value) for value in values if value}) > 1
    ]
    if not active_axes:
        # Do not erase the only semantic coordinate. In particular, a
        # single-year wide table must retain "2022" so it cannot align with
        # an otherwise identical "2020" table. Prefer an explicit period
        # dimension in long form, then a year-like wide measure header.
        active_axes = [
            dimension
            for dimension in dimensions
            if _is_period_column(dimension)
            and any(value for value in axis_values[dimension])
        ]
        if not active_axes and any(
            _year_token(value) for value in axis_values["__measure__"]
        ):
            active_axes = ["__measure__"]
        if not active_axes:
            active_axes = [
                dimension
                for dimension in dimensions
                if _is_indicator_dimension_column(dimension)
                and any(value for value in axis_values[dimension])
            ]
        if not active_axes:
            active_axes = ["__measure__"]
    for cell in cells:
        components = tuple(
            sorted(
                (cell[axis] for axis in active_axes if cell[axis]),
                key=_norm_key,
            )
        )
        cell["__series_key__"] = components or ("__value__",)
    return entity_col, cells, dimensions, measures


def semantic_series_keys(df: pd.DataFrame) -> list[tuple[str, ...]]:
    """Return value-series coordinates independent of long/wide orientation.

    Transport metadata is omitted. Varying categorical dimensions (for example
    ``year`` or ``Indicator Name``) and varying numeric headers both become
    semantic series coordinates. Constant axes are suppressed so a one-year
    long table can align with a sector-wide table.
    """
    payload = _semantic_cell_records(df, canonicalize_entities=False)
    if payload is None:
        return []
    _, cells, _, _ = payload
    keys = {cell["__series_key__"] for cell in cells}
    return sorted(keys, key=lambda key: tuple(_norm_key(part) for part in key))


def resolve_series_key_map(
    agent_keys: list[tuple[str, ...]],
    gold_keys: list[tuple[str, ...]],
    *,
    allow_year_alias: bool,
    item: dict | None = None,
) -> dict[tuple[str, ...], tuple[str, ...]]:
    """Build an unambiguous one-to-one semantic series mapping."""
    mapping: dict[tuple[str, ...], tuple[str, ...]] = {}
    remaining_gold = list(gold_keys)
    reverse_fields = _field_mapping_reverse(item)

    def mapped_agent_key(key: tuple[str, ...]) -> tuple[str, ...]:
        mapped = [
            reverse_fields.get(part, reverse_fields.get(_norm_key(part), part))
            for part in key
        ]
        return tuple(sorted(mapped, key=_norm_key))

    for agent_key in agent_keys:
        comparable_agent_key = mapped_agent_key(agent_key)
        exact = [
            gold_key
            for gold_key in remaining_gold
            if tuple(map(_norm_key, comparable_agent_key))
            == tuple(map(_norm_key, gold_key))
        ]
        if len(exact) == 1:
            mapping[agent_key] = exact[0]
            remaining_gold.remove(exact[0])

    for agent_key in agent_keys:
        if agent_key in mapping:
            continue
        comparable_agent_key = mapped_agent_key(agent_key)
        candidates = [
            gold_key
            for gold_key in remaining_gold
            if _series_key_match(
                comparable_agent_key, gold_key, allow_year_alias=allow_year_alias
            )
        ]
        if len(candidates) == 1:
            mapping[agent_key] = candidates[0]
            remaining_gold.remove(candidates[0])

    return mapping


def semantic_series_labels(keys: list[tuple[str, ...]]) -> list[str]:
    """Return stable human-readable labels for score diagnostics."""
    return [_series_key_display(key) for key in keys]


def _build_entity_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, aliases in _ENTITY_ALIAS_GROUPS:
        for alias in aliases:
            lookup[_norm_key(alias)] = canonical
        lookup[_norm_key(canonical)] = canonical
    for code, canonical in _CODE_TO_CANONICAL.items():
        lookup[_norm_key(code)] = canonical
    return lookup


_ENTITY_LOOKUP = _build_entity_lookup()


def resolve_entity_key(name: str) -> str:
    """Return canonical entity string; unknown names keep stripped original."""
    raw = str(name).strip()
    if not raw:
        return raw
    return _ENTITY_LOOKUP.get(_norm_key(raw), raw)


def _year_token(col: str) -> str | None:
    m = _YEAR_RE.search(str(col).strip())
    return m.group(1) if m else None


def _field_mapping_reverse(item: dict | None) -> dict[str, str]:
    """Map agent/new names → gold/source names from item.field_mapping."""
    if not item:
        return {}
    fm = item.get("field_mapping") or {}
    if not isinstance(fm, dict):
        return {}
    rev: dict[str, str] = {}
    for src, dst in fm.items():
        if isinstance(src, str) and isinstance(dst, str):
            # field_mapping is usually source → agent rename; reverse for agent→gold
            rev[str(dst).strip()] = str(src).strip()
            rev[_norm_key(dst)] = str(src).strip()
    return rev


def _entity_column(df: pd.DataFrame) -> str | None:
    cols = [str(c).strip() for c in df.columns]
    for preferred in ("Country Name", "country", "Country"):
        if preferred in cols:
            return preferred
    for c in cols:
        if not str(c).isdigit() and not is_metadata_column(c):
            return c
    return cols[0] if cols else None


def _is_period_column(name: str) -> bool:
    cs = str(name).strip()
    # Wide-format year headers (e.g. "2010") are measures, not a period dimension.
    if cs.isdigit() and len(cs) == 4:
        return False
    nk = _norm_key(cs)
    return nk in {"year", "time", "period", "date"}


def build_aligned_frames(
    agent_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    item: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict] | None:
    """Build canonical entity-by-series frames for long or wide input tables."""

    def canonical_frame(
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[tuple[str, ...], str], dict] | None:
        payload = _semantic_cell_records(df, canonicalize_entities=True)
        if payload is None:
            return None
        entity_col, cells, dimensions, measures = payload
        series_keys = sorted(
            {cell["__series_key__"] for cell in cells},
            key=lambda key: tuple(_norm_key(part) for part in key),
        )
        series_codes = {key: f"series_{idx}" for idx, key in enumerate(series_keys)}
        entity_order = list(dict.fromkeys(cell["__entity__"] for cell in cells))
        frame = pd.DataFrame(
            float("nan"),
            index=entity_order,
            columns=[series_codes[key] for key in series_keys],
            dtype=object,
        )
        occupied: set[tuple[str, str]] = set()
        for cell in cells:
            entity = cell["__entity__"]
            series_code = series_codes[cell["__series_key__"]]
            coordinate = (entity, series_code)
            if coordinate in occupied:
                return None
            occupied.add(coordinate)
            frame.at[entity, series_code] = cell["__value__"]
        return frame, series_codes, {
            "entity_col": entity_col,
            "dimensions": dimensions,
            "measures": measures,
            "series_keys": series_keys,
        }

    agent_payload = canonical_frame(agent_df)
    gold_payload = canonical_frame(gold_df)
    if agent_payload is None or gold_payload is None:
        return None

    agent_frame, agent_codes, agent_detail = agent_payload
    gold_frame, gold_codes, gold_detail = gold_payload
    agent_keys = list(agent_codes)
    gold_keys = list(gold_codes)
    series_map = resolve_series_key_map(
        agent_keys,
        gold_keys,
        allow_year_alias=True,
        item=item,
    )

    # Preserve a conservative numeric-only fallback for a single renamed value
    # series. With multiple unknown series, positional pairing can silently
    # grant credit to unrelated columns that happen to sort in the same order.
    unmapped_agent = [key for key in agent_keys if key not in series_map]
    mapped_gold = set(series_map.values())
    unmapped_gold = [key for key in gold_keys if key not in mapped_gold]
    has_unmatched_year = any(
        _year_token(component)
        for key in [*unmapped_agent, *unmapped_gold]
        for component in key
    )
    if (
        len(unmapped_agent) == 1
        and len(unmapped_gold) == 1
        and not has_unmatched_year
    ):
        for agent_key, gold_key in zip(
            sorted(unmapped_agent, key=lambda key: tuple(map(_norm_key, key))),
            sorted(unmapped_gold, key=lambda key: tuple(map(_norm_key, key))),
        ):
            series_map[agent_key] = gold_key

    if not series_map:
        return None

    agent_columns = [agent_codes[key] for key in series_map]
    rename = {
        agent_codes[agent_key]: gold_codes[gold_key]
        for agent_key, gold_key in series_map.items()
    }
    agent_aligned = agent_frame[agent_columns].rename(columns=rename)

    detail = {
        "column_map": {
            _series_key_display(agent_key): _series_key_display(gold_key)
            for agent_key, gold_key in series_map.items()
        },
        "agent_entity_col": agent_detail["entity_col"],
        "gold_entity_col": gold_detail["entity_col"],
        "mapped_gold_cols": [
            _series_key_display(gold_key) for gold_key in series_map.values()
        ],
        "gold_series_by_code": {
            code: _series_key_display(key) for key, code in gold_codes.items()
        },
        "unmapped_gold_cols": [
            _series_key_display(key)
            for key in gold_keys
            if key not in set(series_map.values())
        ],
        "agent_dimensions": agent_detail["dimensions"],
        "gold_dimensions": gold_detail["dimensions"],
        "long_format": bool(
            agent_detail["dimensions"] or gold_detail["dimensions"]
        ),
    }
    return agent_aligned, gold_frame, detail


def align_tables_for_numeric(
    agent_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    *,
    item: dict | None,
    eps: float,
) -> tuple[int, int, dict]:
    """
    Alias-align then score cells by relative error.

    Returns (matches, comparisons, detail). comparisons==0 ⇒ matches=0.
    """
    aligned = build_aligned_frames(agent_df, gold_df, item=item)
    if aligned is None:
        return 0, 0, {"reason": "alignment_failed"}

    agent_idx, gold_idx, align_detail = aligned
    matches = 0
    comparisons = 0
    mismatches = 0
    first_mismatch: dict[str, Any] | None = None
    entity_aliases_applied = 0

    shared_entities = [e for e in gold_idx.index if e in agent_idx.index]
    unmapped_gold = [str(e) for e in gold_idx.index if e not in agent_idx.index]
    unmapped_agent = [str(e) for e in agent_idx.index if e not in gold_idx.index]

    for col in gold_idx.columns:
        column_label = align_detail.get("gold_series_by_code", {}).get(col, str(col))
        for entity in gold_idx.index:
            g_raw = gold_idx.loc[entity, col]
            if isinstance(g_raw, pd.Series):
                return 0, 0, {
                    "reason": f"duplicate entity rows for {entity}",
                    **align_detail,
                }
            g_val = pd.to_numeric(g_raw, errors="coerce")
            if pd.isna(g_val):
                continue
            comparisons += 1
            if col not in agent_idx.columns:
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "entity": str(entity),
                        "col": column_label,
                        "reason": "missing_column",
                    }
                continue
            if entity not in agent_idx.index:
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "entity": str(entity),
                        "col": column_label,
                        "reason": "missing_entity",
                    }
                continue
            a_raw = agent_idx.loc[entity, col]
            if isinstance(a_raw, pd.Series):
                return 0, 0, {
                    "reason": f"duplicate entity rows for {entity}",
                    **align_detail,
                }
            a_val = pd.to_numeric(a_raw, errors="coerce")
            if pd.isna(a_val):
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "entity": str(entity),
                        "col": column_label,
                        "reason": "agent_nan",
                    }
                continue
            denom = abs(float(g_val)) if abs(float(g_val)) > 1e-9 else 1e-9
            rel_err = abs(float(a_val) - float(g_val)) / denom
            if rel_err <= eps:
                matches += 1
            else:
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "entity": str(entity),
                        "col": column_label,
                        "rel_err": rel_err,
                        "agent": float(a_val),
                        "gold": float(g_val),
                    }

    ratio = (matches / comparisons) if comparisons else 0.0
    detail = {
        **align_detail,
        "comparisons": comparisons,
        "matches": matches,
        "mismatches": mismatches,
        "ratio": ratio,
        "eps": eps,
        "first_mismatch": first_mismatch,
        "shared_entities": [str(e) for e in shared_entities],
        "unmapped_gold_entities": unmapped_gold,
        "unmapped_agent_entities": unmapped_agent,
        "entity_aliases_applied": entity_aliases_applied,
        "scoring_mode": NUMERIC_SCORING_MODE,
    }
    return matches, comparisons, detail


def score_from_alignment(
    matches: int,
    comparisons: int,
    *,
    mode: str | None = None,
    scale: float = 100.0,
) -> float:
    """Apply binary or ratio scoring. scale=100 for L1, scale=1 for L2 raw."""
    m = mode or NUMERIC_SCORING_MODE
    if comparisons <= 0:
        return 0.0
    if m == "ratio":
        return round(scale * matches / comparisons, 4)
    # binary
    return scale if matches == comparisons else 0.0
