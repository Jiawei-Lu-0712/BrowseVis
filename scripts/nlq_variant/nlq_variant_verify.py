"""Consistency verifier for NLQ conversational variants."""

from __future__ import annotations

import re
from typing import Any

NUM_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
TIME_PATTERN = re.compile(r"\d{2}:\d{2}")

DEFAULT_JACCARD_MAX = 0.85

# Canonical country name -> acceptable aliases (case-insensitive).
COUNTRY_ALIASES: dict[str, list[str]] = {
    "United States": ["United States", "US", "USA", "U.S.", "U.S.A.", "America", "the States"],
    "USA": ["USA", "US", "U.S.", "United States", "America", "the States"],
    "United Kingdom": ["United Kingdom", "UK", "U.K.", "Britain", "Great Britain"],
    "Korea, Rep.": ["Korea, Rep.", "South Korea", "Korea", "Republic of Korea"],
    "Russian Federation": ["Russian Federation", "Russia"],
    "Iran, Islamic Rep.": ["Iran, Islamic Rep.", "Iran"],
    "Egypt, Arab Rep.": ["Egypt, Arab Rep.", "Egypt"],
    "Venezuela, RB": ["Venezuela, RB", "Venezuela"],
    "Turkiye": ["Turkiye", "Turkey"],
    "Czechia": ["Czechia", "Czech Republic"],
    "Slovak Republic": ["Slovak Republic", "Slovakia"],
    "Hong Kong SAR, China": ["Hong Kong SAR, China", "Hong Kong"],
    "Macao SAR, China": ["Macao SAR, China", "Macao"],
    "China": ["China", "PRC"],
    "India": ["India"],
    "Brazil": ["Brazil"],
    "Germany": ["Germany"],
    "France": ["France"],
    "Italy": ["Italy"],
    "Canada": ["Canada"],
    "Japan": ["Japan"],
    "Australia": ["Australia"],
    "Mexico": ["Mexico"],
    "Indonesia": ["Indonesia"],
    "South Africa": ["South Africa"],
    "Argentina": ["Argentina"],
    "Saudi Arabia": ["Saudi Arabia"],
    "Spain": ["Spain"],
    "Netherlands": ["Netherlands", "Holland"],
}

COUNTRY_CODE_ALIASES: dict[str, list[str]] = {
    "USA": ["USA", "US", "U.S.", "United States", "America", "the States"],
    "CAN": ["CAN", "Canada"],
    "BRA": ["Brazil", "BRA"],
    "CHN": ["CHN", "China", "PRC"],
    "IND": ["IND", "India"],
    "DEU": ["DEU", "Germany"],
    "JPN": ["JPN", "Japan"],
    "GBR": ["GBR", "UK", "U.K.", "United Kingdom", "Britain"],
    "FRA": ["FRA", "France"],
    "ITA": ["ITA", "Italy"],
    "RUS": ["RUS", "Russia", "Russian Federation"],
    "ZAF": ["ZAF", "South Africa"],
}


# chart_type -> keywords that should appear in conversational NLQ.
CHART_TYPE_KEYWORDS: dict[str, list[str]] = {
    "line_chart": ["line", "trend", "over time", "time series", "timeline"],
    "bump_chart": ["bump", "rank", "ranking", "line", "trend"],
    "line_with_ci_band": ["line", "confidence", "band", "interval", "trend"],
    "bar_line_dual_axis": ["line", "bar", "dual", "axis", "combo"],
    "layered_dual_axis": ["line", "bar", "dual", "axis", "layered", "combo"],
    "bar_chart": ["bar", "column", "chart"],
    "sorted_bar_chart": ["bar", "column", "sorted", "rank", "chart"],
    "horizontal_bar_chart": ["bar", "horizontal", "column", "chart"],
    "diverging_bar_chart": ["bar", "diverging", "column", "chart"],
    "faceted_bar_chart": ["bar", "facet", "column", "chart"],
    "stacked_bar_chart": ["stacked", "stack", "bar", "composition"],
    "normalized_stacked_bar": ["stacked", "stack", "normalized", "bar", "composition", "100%"],
    "faceted_stacked_bar": ["stacked", "stack", "facet", "bar", "composition"],
    "normalized_stacked_area": ["stacked", "stack", "area", "composition", "normalized"],
    "scatter_plot": ["scatter", "points", "relationship", "plot"],
    "scatter_with_regression": ["scatter", "regression", "trend line", "relationship", "correlation"],
    "bubble_chart": ["bubble", "scatter", "size", "relationship"],
    "violin_plot": ["violin", "distribution", "spread"],
    "boxplot": ["box", "boxplot", "distribution", "spread", "whisker"],
    "ridgeline": ["ridge", "ridgeline", "distribution", "density"],
    "histogram": ["histogram", "distribution", "frequency", "bins"],
    "faceted_histogram": ["histogram", "facet", "distribution", "frequency"],
    "heatmap": ["heatmap", "heat map", "matrix", "grid"],
    "waterfall_chart": ["waterfall", "bridge", "cumulative"],
    "pie_chart": ["pie", "slice", "share", "proportion"],
    "donut_chart": ["donut", "pie", "ring", "share", "proportion"],
}


ENTITY_GROUP_MARKERS = ("G7", "G20", "BRICS", "OECD", "EU")


def parse_countries_from_gold(code: str) -> list[str]:
    patterns = [
        r"target_countries\s*=\s*\[([^\]]+)\]",
        r"countries\s*=\s*\[([^\]]+)\]",
        r"brics\s*=\s*\[([^\]]+)\]",
        r"\.isin\(\[([^\]]+)\]\)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, code, flags=re.DOTALL):
            # A negated isin list contains entities intentionally excluded from
            # the chart, so it must not become a list of required countries.
            if pattern.startswith(r"\.isin"):
                line_start = code.rfind("\n", 0, match.start()) + 1
                if "~" in code[line_start:match.start()]:
                    continue
            block = match.group(1)
            names = re.findall(r"""['"]([^'"]+)['"]""", block)
            if len(names) < 2:
                continue
            if any(name.startswith("NV.") for name in names):
                continue
            if any(
                kw in name
                for name in names
                for kw in ("Agriculture", "Industry", "Services", "forestry", "construction")
            ):
                continue
            return names
    return []


def _is_country_like(name: str) -> bool:
    if not name or len(name) < 2:
        return False
    if re.match(r"^[A-Z]{2,3}\.[A-Z]", name):
        return False
    if name.startswith(("NV.", "SL.", "SP.", "NY.", "EN.")):
        return False
    if "." in name and name == name.upper() and len(name) > 6:
        return False
    if any(
        kw in name
        for kw in ("Agriculture", "Industry", "Services", "forestry", "construction", "employment")
    ):
        return False
    return True


def parse_entities_from_gold(code: str) -> list[str]:
    """Extract country/entity names from gold code (extended patterns)."""
    names = [n for n in parse_countries_from_gold(code) if _is_country_like(n)]
    if names:
        return names

    patterns = [
        r"country_name['\"]?\]\.isin\(\[([^\]]+)\]",
        r"['\"]Country Name['\"]\]\.isin\(\[([^\]]+)\]",
        r"g7\s*=\s*\[([^\]]+)\]",
        r"g20\s*=\s*\[([^\]]+)\]",
        r"brics\s*=\s*\[([^\]]+)\]",
        r"oecd\s*=\s*\[([^\]]+)\]",
        r"selected_countries\s*=\s*\[([^\]]+)\]",
        r"target_countries\s*=\s*\[([^\]]+)\]",
        r"countries\s*=\s*\[([^\]]+)\]",
    ]
    for pattern in patterns:
        for block in re.findall(pattern, code, flags=re.IGNORECASE | re.DOTALL):
            found = re.findall(r"""['"]([^'"]+)['"]""", block)
            found = [n for n in found if _is_country_like(n)]
            if len(found) >= 1:
                return found
    return []


def normalize_for_number_extract(text: str) -> str:
    """Avoid treating range suffixes (e.g. -2023 in 2015-2023) as standalone numbers."""
    text = re.sub(
        r"\b((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2})\b",
        r"\1 \2",
        text,
    )
    text = re.sub(r"\b(\d+)\s*[-–]\s*(\d+)\s*%", r"\1 \2", text)
    return text


def extract_numbers(text: str) -> set[str]:
    normalized = normalize_for_number_extract(text)
    nums = set(NUM_PATTERN.findall(normalized))
    # Axis scale bounds (0-100%) are descriptive, not query parameters.
    if re.search(r"\b0\s*[-–]\s*100\s*%", text):
        nums.discard("0")
        nums.discard("100")
    return nums


def extract_years(text: str) -> set[str]:
    return set(YEAR_PATTERN.findall(text))


def tokenize(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-zA-Z0-9]+", text.lower()) if tok}


def token_jaccard(a: str, b: str) -> float:
    ta, tb = tokenize(a), tokenize(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _alias_patterns(aliases: list[str]) -> list[re.Pattern[str]]:
    patterns: list[re.Pattern[str]] = []
    for alias in aliases:
        alias = alias.strip()
        if not alias:
            continue
        if len(alias) <= 3 and alias.replace(".", "").isalpha():
            patterns.append(re.compile(rf"\b{re.escape(alias)}\b", re.IGNORECASE))
        else:
            patterns.append(re.compile(re.escape(alias), re.IGNORECASE))
    return patterns


def country_mentioned(text: str, country: str) -> bool:
    if country in COUNTRY_CODE_ALIASES:
        aliases = COUNTRY_CODE_ALIASES[country]
    else:
        aliases = COUNTRY_ALIASES.get(country, [country])
        if country not in aliases:
            aliases = [country, *aliases]
    for pat in _alias_patterns(aliases):
        if pat.search(text):
            return True
    return False


def entity_group_covers_countries(base_nlq: str, variant: str, countries: list[str]) -> bool:
    """Accept a preserved group label or an exact-list-to-group rewrite."""
    for group in ("G7", "G20", "BRICS"):
        if not re.search(rf"\b{group}\b", variant, re.IGNORECASE):
            continue
        # When both NLQs name the same group, exclusions such as "G7 except the
        # United States" are already preserved by the number/entity checks.
        if re.search(rf"\b{group}\b", base_nlq, re.IGNORECASE):
            return True
        # A conversational variant may replace an explicit full roster with
        # the standard group name (for example, five named BRICS countries).
        min_sizes = {"G7": 7, "G20": 19, "BRICS": 5}
        if len(countries) >= min_sizes.get(group, 1):
            return True
    return False


def chart_type_mentioned(text: str, chart_type: str) -> bool:
    keywords = CHART_TYPE_KEYWORDS.get(chart_type, [])
    if not keywords:
        return True
    lower = text.lower()
    return any(kw.lower() in lower for kw in keywords)


def extract_indicator_hint(item: dict[str, Any]) -> str | None:
    code = item.get("gold_code") or ""
    for pattern in (
        r'indicator\s*=\s*["\']([^"\']+)["\']',
        r'indicator_name\s*==\s*["\']([^"\']+)["\']',
        r'\[["\']([^"\']+)["\']\]\s*==\s*indicator',
    ):
        match = re.search(pattern, code)
        if match:
            return match.group(1)
    return None


def build_params(item: dict[str, Any]) -> dict[str, Any]:
    base_nlq = item.get("NLQ") or ""
    gold_code = item.get("gold_code") or ""
    countries = parse_entities_from_gold(gold_code)
    years = sorted(extract_years(base_nlq))
    return {
        "chart_type": item.get("chart_type"),
        "countries": countries,
        "years": years,
        "numbers": sorted(extract_numbers(base_nlq)),
        "indicator": extract_indicator_hint(item),
        "entity_groups": [g for g in ENTITY_GROUP_MARKERS if g.lower() in base_nlq.lower()],
    }


def verify(
    item: dict[str, Any],
    base_nlq: str,
    variant: str,
    *,
    jaccard_max: float = DEFAULT_JACCARD_MAX,
) -> tuple[bool, str]:
    if not variant or not variant.strip():
        return False, "empty variant"

    # 1. Numbers from base must be preserved.
    orig_nums = extract_numbers(base_nlq)
    var_nums = extract_numbers(variant)
    missing_nums = orig_nums - var_nums
    if missing_nums:
        return False, f"Missing original numbers: {sorted(missing_nums)}"

    # 2. Dates and times must be preserved.
    for d in DATE_PATTERN.findall(base_nlq):
        if d not in variant:
            return False, f"Missing date: {d}"
    for t in TIME_PATTERN.findall(base_nlq):
        if t not in variant:
            return False, f"Missing time: {t}"

    # 3. Countries from gold (or extended entity lists).
    countries = parse_entities_from_gold(item.get("gold_code") or "")
    if countries and not entity_group_covers_countries(base_nlq, variant, countries):
        for country in countries:
            if not country_mentioned(variant, country):
                return False, f"Missing country: {country}"

    # 4. Entity group markers present in base NLQ.
    for group in ENTITY_GROUP_MARKERS:
        if re.search(rf"\b{group}\b", base_nlq, re.IGNORECASE):
            if not re.search(rf"\b{group}\b", variant, re.IGNORECASE):
                return False, f"Missing entity group: {group}"

    # 5. Chart type semantics.
    chart_type = item.get("chart_type") or ""
    if chart_type and not chart_type_mentioned(variant, chart_type):
        return False, f"Missing chart-type keywords for {chart_type}"

    # 6. Must differ enough from base.
    jac = token_jaccard(base_nlq, variant)
    if jac >= jaccard_max:
        return False, f"Too similar to base NLQ (jaccard={jac:.3f})"

    return True, ""
