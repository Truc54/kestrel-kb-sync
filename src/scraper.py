from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.markdown_cleaner import NormalizedArticle, normalize_article, save_articles

logger = logging.getLogger(__name__)

PRIORITY_QUERIES = ("youtube",)
PRIORITY_MAX_PER_QUERY = 5


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "kestrel-kb-sync/1.0",
            "Accept": "application/json",
        }
    )
    return session


def _is_usable_article(raw: dict[str, Any]) -> bool:
    if raw.get("draft"):
        return False
    body = raw.get("body")
    return isinstance(body, str) and bool(body.strip())


def _fetch_priority_articles(
    session: requests.Session,
    base_url: str,
    locale: str,
    timeout: int,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for query in PRIORITY_QUERIES:
        url = f"{base_url}/api/v2/help_center/articles/search.json"
        params = {"query": query, "locale": locale, "per_page": PRIORITY_MAX_PER_QUERY * 2}
        response = session.get(url, params=params, timeout=timeout)
        response.raise_for_status()

        added_for_query = 0
        for item in response.json().get("results", []):
            article_id = int(item["id"])
            if article_id in seen_ids or not _is_usable_article(item):
                continue
            seen_ids.add(article_id)
            collected.append(item)
            added_for_query += 1
            if added_for_query >= PRIORITY_MAX_PER_QUERY:
                break

    return collected


def fetch_articles(
    base_url: str,
    limit: int = 35,
    locale: str = "en-us",
    timeout: int = 15,
) -> list[dict[str, Any]]:
    base_url = base_url.rstrip("/")
    session = _build_session()
    articles: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for item in _fetch_priority_articles(session, base_url, locale, timeout):
        article_id = int(item["id"])
        seen_ids.add(article_id)
        articles.append(item)
        if len(articles) >= limit:
            return articles

    next_url: str | None = (
        f"{base_url}/api/v2/help_center/{locale}/articles.json"
        f"?per_page=100&sort_by=position&sort_order=asc"
    )
    while next_url and len(articles) < limit:
        response = session.get(next_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()

        for item in payload.get("articles", []):
            article_id = int(item["id"])
            if article_id in seen_ids or not _is_usable_article(item):
                continue
            seen_ids.add(article_id)
            articles.append(item)
            if len(articles) >= limit:
                break

        next_url = payload.get("next_page")

    logger.info("Fetched %d articles from %s", len(articles), base_url)
    return articles


def scrape_and_save(
    base_url: str,
    output_dir: Path,
    limit: int = 35,
) -> tuple[list[NormalizedArticle], list[Path]]:
    raw_articles = fetch_articles(base_url=base_url, limit=limit)
    normalized = [normalize_article(raw) for raw in raw_articles]
    paths = save_articles(normalized, output_dir=output_dir)
    logger.info("Saved %d normalized markdown files to %s", len(paths), output_dir)
    return normalized, paths
