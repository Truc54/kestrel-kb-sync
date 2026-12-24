from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from google import genai
from google.genai import types

from src.config import SYSTEM_PROMPT, Settings
from src.vector_store import GeminiVectorStoreSyncer


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the Gemini FileSearchStore assistant using the verbatim system prompt."
    )
    parser.add_argument(
        "question",
        nargs="+",
        help='Question to ask the assistant (e.g. "How do I add a YouTube video?").',
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Gemini model name override (defaults to GEMINI_MODEL env var).",
    )
    parser.add_argument(
        "--store",
        type=str,
        default=None,
        help="Explicit FileSearchStore resource name (e.g. fileSearchStores/...).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature (default: 0.1).",
    )
    parser.add_argument(
        "--thinking-level",
        type=str,
        default="LOW",
        choices=("MINIMAL", "LOW", "MEDIUM", "HIGH"),
        help="Gemini thinking level for faster or deeper responses (default: LOW).",
    )
    parser.add_argument(
        "--show-sources",
        action="store_true",
        help="Also print retrieved FileSearch grounding chunks.",
    )
    return parser.parse_args(argv)


def _resolve_store_name(settings: Settings, explicit_store: str | None) -> str:
    if explicit_store:
        store = explicit_store.strip()
        return store if store.startswith("fileSearchStores/") else f"fileSearchStores/{store}"

    syncer = GeminiVectorStoreSyncer.from_settings(settings)
    store_name, _ = syncer.get_or_create_store(create_if_missing=False)
    if not store_name:
        raise RuntimeError(
            f"FileSearchStore '{settings.vector_store_name}' was not found. "
            "Run `python main.py` first to create and populate it."
        )
    return store_name


def _extract_grounding_sources(response: Any) -> list[dict[str, str]]:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return []
    grounding = getattr(candidates[0], "grounding_metadata", None)
    chunks = getattr(grounding, "grounding_chunks", None) or []

    sources: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for chunk in chunks:
        ctx = getattr(chunk, "retrieved_context", None)
        if not ctx:
            continue
        title = str(getattr(ctx, "title", "") or "").strip()
        uri = str(getattr(ctx, "uri", "") or "").strip()
        text = str(getattr(ctx, "text", "") or "").strip()
        key = (title, uri)
        if key in seen:
            continue
        seen.add(key)
        snippet = " ".join(text.split())[:160]
        sources.append({"title": title, "uri": uri, "snippet": snippet})
    return sources


def ask_assistant(
    question: str,
    *,
    settings: Settings | None = None,
    model: str | None = None,
    store_name: str | None = None,
    temperature: float = 0.1,
    thinking_level: str = "LOW",
    status_callback: Any | None = None,
) -> tuple[str, list[dict[str, str]], str, str]:
    cfg = settings or Settings.from_env(require_api_key=True)
    resolved_store = _resolve_store_name(cfg, store_name)
    resolved_model = (model or cfg.gemini_model).strip()

    if status_callback:
        status_callback(resolved_model, resolved_store)

    client = genai.Client(api_key=cfg.api_key)
    response = client.models.generate_content(
        model=resolved_model,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=temperature,
            thinking_config=types.ThinkingConfig(
                thinking_level=getattr(types.ThinkingLevel, thinking_level.upper())
            ),
            tools=[
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[resolved_store]
                    )
                )
            ],
        ),
    )
    answer = (getattr(response, "text", None) or "").strip()
    sources = _extract_grounding_sources(response)
    return answer, sources, resolved_model, resolved_store


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    question = " ".join(args.question).strip()
    if not question:
        print("Error: question cannot be empty.", file=sys.stderr)
        return 1

    def _on_ready(model_name: str, store_name: str) -> None:
        print(
            f"[Model: {model_name} | Store: {store_name}] Querying...",
            file=sys.stderr,
            flush=True,
        )

    try:
        answer, sources, _, _ = ask_assistant(
            question,
            model=args.model,
            store_name=args.store,
            temperature=args.temperature,
            thinking_level=args.thinking_level,
            status_callback=_on_ready,
        )
    except Exception as exc:
        print(f"Error querying assistant: {exc}", file=sys.stderr)
        return 1

    print(file=sys.stderr, flush=True)
    print(answer, flush=True)

    if args.show_sources:
        print("\n--- Grounding Sources ---", file=sys.stderr)
        if not sources:
            print("(no retrieved chunks reported)", file=sys.stderr)
        for idx, src in enumerate(sources, start=1):
            label = src["title"] or src["uri"] or "unknown"
            print(f"{idx}. {label}", file=sys.stderr)
            if src["snippet"]:
                print(f"   {src['snippet']}...", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
