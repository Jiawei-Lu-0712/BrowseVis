"""Build agent-visible prompts with forbidden-field filtering."""

from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def _load_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def public_item_view(item: dict) -> dict:
    return {
        "id": item["id"],
        "NLQ": item["NLQ"],
    }


def build_prompts(item: dict) -> tuple[str, str]:
    system = _load_prompt("system_en.txt")
    template = _load_prompt("user_template_en.txt")
    public = public_item_view(item)
    user = template.format(
        item_id=public["id"],
        nlq=public["NLQ"],
    )
    return system, user


def build_search_prompts(item: dict) -> tuple[str, str]:
    """SearchBrowse-only system prompt (no_browse keeps build_prompts)."""
    system = _load_prompt("search_system_en.txt")
    template = _load_prompt("user_template_en.txt")
    public = public_item_view(item)
    user = template.format(
        item_id=public["id"],
        nlq=public["NLQ"],
    )
    return system, user


def build_react_prompts(item: dict, history: str = "(none yet)") -> tuple[str, str]:
    system = _load_prompt("react_system_en.txt")
    template = _load_prompt("react_user_template_en.txt")
    public = public_item_view(item)
    user = template.format(
        item_id=public["id"],
        nlq=public["NLQ"],
        history=history,
    )
    return system, user
