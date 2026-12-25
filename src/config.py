from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

SYSTEM_PROMPT = (
    "You are OptiBot, the customer-support bot for OptiSigns.com.\n"
    "• Tone: helpful, factual, concise.\n"
    "• Only answer using the uploaded docs.\n"
    "• Max 5 bullet points; else link to the doc.\n"
    '• Cite up to 3 "Article URL:" lines per reply.'
)


@dataclass(frozen=True)
class Settings:
    api_key: str
    zendesk_base_url: str
    article_limit: int
    vector_store_name: str
    vector_store_id: str | None
    gemini_model: str
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    articles_dir: Path
    state_file: Path
    logs_dir: Path
    gist_token: str | None
    gist_id: str | None

    @classmethod
    def from_env(cls, require_api_key: bool = True) -> Settings:
        load_dotenv()

        api_key = (os.getenv("API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        if require_api_key and not api_key:
            raise ValueError("Missing API_KEY (or GEMINI_API_KEY) environment variable.")

        base_url = (
            os.getenv("ZENDESK_BASE_URL") or "https://support.optisigns.com"
        ).strip().rstrip("/")
        article_limit = int((os.getenv("ARTICLE_LIMIT") or "35").strip())
        vector_store_name = (
            os.getenv("VECTOR_STORE_NAME") or "kestrel-kb-store"
        ).strip()
        vector_store_id = (os.getenv("FILE_SEARCH_STORE_ID") or "").strip() or None
        gemini_model = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash").strip()
        chunk_max_tokens = int((os.getenv("CHUNK_MAX_TOKENS") or "400").strip())
        chunk_overlap_tokens = int((os.getenv("CHUNK_OVERLAP_TOKENS") or "40").strip())

        if article_limit <= 0:
            raise ValueError("ARTICLE_LIMIT must be a positive integer.")
        if chunk_max_tokens <= 0 or chunk_max_tokens > 512:
            raise ValueError("CHUNK_MAX_TOKENS must be between 1 and 512 for Gemini white_space_config.")
        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_max_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must satisfy 0 <= overlap < CHUNK_MAX_TOKENS.")

        return cls(
            api_key=api_key,
            zendesk_base_url=base_url,
            article_limit=article_limit,
            vector_store_name=vector_store_name,
            vector_store_id=vector_store_id,
            gemini_model=gemini_model,
            chunk_max_tokens=chunk_max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            articles_dir=Path((os.getenv("ARTICLES_DIR") or "data/articles").strip()),
            state_file=Path((os.getenv("STATE_FILE") or "data/state.json").strip()),
            logs_dir=Path((os.getenv("LOGS_DIR") or "logs").strip()),
            gist_token=(os.getenv("GIST_TOKEN") or "").strip() or None,
            gist_id=(os.getenv("GIST_ID") or "").strip() or None,
        )
