"""Unified LLM client routing for eval backbones."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import yaml
from google import genai
from google.genai import types
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.llm.provider_config import get_provider_block, load_providers_config, resolve_api_key

GENAI_CONFIG_PATH = ROOT / "config" / "genai.yaml"

GEMINI_BACKBONES = frozenset({"gemini-3.5-flash"})


def load_genai_config(path: Path = GENAI_CONFIG_PATH) -> dict[str, Any]:
    if not path.exists():
        raise RuntimeError(f"Missing {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not data.get("base_url") or not data.get("api_key"):
        raise RuntimeError(f"Missing base_url or api_key in {path}")
    return data


def is_gemini_model(model: str) -> bool:
    return model.startswith("gemini") or model in GEMINI_BACKBONES


def create_genai_client() -> genai.Client:
    block = load_genai_config()
    return genai.Client(
        api_key=str(block["api_key"]),
        http_options={
            "base_url": str(block["base_url"]),
            "timeout": int(float(block.get("timeout_sec", 120)) * 1000),
        },
    )


def create_openai_client(provider_id: str = "openai_proxy") -> OpenAI:
    block = get_provider_block(provider_id)
    providers = load_providers_config().get("providers", {})
    api_key = resolve_api_key(block, providers)
    return OpenAI(
        api_key=api_key,
        base_url=block["base_url"],
        timeout=float(block.get("timeout_sec", 120)),
    )


def generate_text(
    model: str,
    *,
    system: str,
    user: str,
    temperature: float | None = 0.3,
) -> str:
    if is_gemini_model(model):
        client = create_genai_client()
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature if temperature is not None else 0.3,
        )
        resp = client.models.generate_content(
            model=model,
            contents=user,
            config=config,
        )
        return resp.text or ""

    client = create_openai_client()
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    resp = client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content
    if not content:
        raise ValueError("Empty LLM response")
    return content


def _extract_grounding_urls(resp: Any) -> list[str]:
    """Pull citation URIs from Gemini grounding_metadata (best-effort)."""
    urls: list[str] = []
    try:
        candidates = getattr(resp, "candidates", None) or []
        if not candidates:
            return urls
        meta = getattr(candidates[0], "grounding_metadata", None)
        if meta is None:
            return urls
        chunks = getattr(meta, "grounding_chunks", None) or []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            uri = getattr(web, "uri", None) if web is not None else None
            if isinstance(uri, str) and uri.strip():
                urls.append(uri.strip())
        # Some SDK shapes expose grounding_supports with grounding_chunk_indices only;
        # URIs live on chunks. Also accept dict-like payloads.
        if not urls and isinstance(meta, dict):
            for chunk in meta.get("grounding_chunks") or []:
                if not isinstance(chunk, dict):
                    continue
                web = chunk.get("web") or {}
                uri = web.get("uri") if isinstance(web, dict) else None
                if isinstance(uri, str) and uri.strip():
                    urls.append(uri.strip())
    except Exception:
        return list(dict.fromkeys(urls))
    return list(dict.fromkeys(urls))


def _gemini_web_search_once(
    model: str,
    *,
    system: str,
    user: str,
    temperature: float = 0.3,
) -> tuple[str, dict]:
    client = create_genai_client()
    grounding_tool = types.Tool(google_search=types.GoogleSearch())
    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=[grounding_tool],
        temperature=temperature,
    )
    resp = client.models.generate_content(
        model=model,
        contents=user,
        config=config,
    )
    meta: dict[str, Any] = {
        "search_mode": "google_search",
        "model": model,
        "grounding_urls": _extract_grounding_urls(resp),
    }
    return resp.text or "", meta


def _openai_web_search_once(
    model: str,
    *,
    system: str,
    user: str,
) -> tuple[str, dict]:
    combined = f"{system}\n\n{user}" if system else user
    client = create_openai_client()
    payload = client.post(
        "/responses",
        body={
            "model": model,
            "tools": [{"type": "web_search"}],
            "tool_choice": "required",
            "input": combined,
        },
        cast_to=dict[str, Any],
    )
    meta: dict[str, Any] = {"search_mode": "web_search", "model": model}
    texts: list[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            text = obj.get("text")
            if isinstance(text, str) and text:
                texts.append(text)
            if obj.get("role") == "assistant" and isinstance(obj.get("content"), str):
                texts.append(obj["content"])
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(payload)
    return "\n".join(dict.fromkeys(texts)), meta


def generate_with_web_search(
    model: str,
    *,
    system: str,
    user: str,
    max_search_retries: int = 3,
    backoff_sec: float = 2.0,
) -> tuple[str, dict]:
    """Provider-native web search with retries before falling back to no-search."""
    meta: dict[str, Any] = {
        "search_mode": "unknown",
        "model": model,
        "search_attempts": 0,
    }
    last_exc: Exception | None = None
    attempts = max(1, int(max_search_retries))

    for attempt in range(attempts):
        meta["search_attempts"] = attempt + 1
        try:
            if is_gemini_model(model):
                text, once_meta = _gemini_web_search_once(
                    model, system=system, user=user, temperature=0.3
                )
            else:
                text, once_meta = _openai_web_search_once(model, system=system, user=user)
            meta.update(once_meta)
            return text, meta
        except Exception as exc:
            last_exc = exc
            meta["search_error"] = str(exc)
            if attempt < attempts - 1:
                time.sleep(backoff_sec * (2**attempt))

    meta["search_mode"] = "fallback_no_search"
    if last_exc is not None:
        meta["search_error"] = str(last_exc)
    return generate_text(model, system=system, user=user), meta


def generate_with_retry(
    fn,
    *,
    max_retries: int = 3,
    backoff_sec: float = 2.0,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff_sec * (2**attempt))
    raise last_exc  # type: ignore[misc]
