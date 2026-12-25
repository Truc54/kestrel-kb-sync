from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from typing import Any

from src.artifact_logger import record_run_artifacts
from src.config import Settings
from src.scraper import scrape_and_save
from src.vector_store import (
    ArticleSyncRecord,
    GeminiVectorStoreSyncer,
    SyncSummary,
    estimate_chunk_count,
)

logger = logging.getLogger("kestrel_kb_sync")


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] %(message)s",
        stream=sys.stdout,
        force=True,
    )
    if not verbose:
        for noisy in (
            "httpx",
            "httpx2",
            "httpcore",
            "httpcore2",
            "urllib3",
            "google_genai",
            "google.genai",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape knowledge base articles and delta-sync them to Gemini FileSearchStore."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of articles to fetch (defaults to ARTICLE_LIMIT env var).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute delta sync counts without uploading or deleting remote documents.",
    )
    parser.add_argument(
        "--force-resync",
        action="store_true",
        help="Re-upload all articles even when remote content hashes match.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def _build_offline_dry_run_summary(
    settings: Settings,
    articles: list[Any],
) -> SyncSummary:
    records: list[ArticleSyncRecord] = []
    total_chunks = 0
    for article in articles:
        chunks = estimate_chunk_count(
            article.markdown,
            max_tokens=settings.chunk_max_tokens,
            overlap=settings.chunk_overlap_tokens,
        )
        total_chunks += chunks
        records.append(
            ArticleSyncRecord(
                article_id=article.article_id,
                slug=article.slug,
                url=article.url,
                content_hash=article.content_hash,
                action="added",
                estimated_chunks=chunks,
                document_name=None,
            )
        )

    logger.info(
        "[DRY RUN] No API_KEY set: skipped remote store inspection; %d files (%d chunks) would be uploaded.",
        len(records),
        total_chunks,
    )
    logger.info(
        "[DRY RUN] Delta Sync Summary — added: %d, updated: 0, skipped: 0",
        len(records),
    )
    return SyncSummary(
        store_name="",
        store_display_name=settings.vector_store_name,
        total_articles=len(records),
        added=len(records),
        updated=0,
        skipped=0,
        files_embedded=len(records),
        chunks_embedded=total_chunks,
        total_estimated_chunks=total_chunks,
        chunk_max_tokens=settings.chunk_max_tokens,
        chunk_overlap_tokens=settings.chunk_overlap_tokens,
        dry_run=True,
        records=records,
    )


def run_pipeline(
    *,
    limit: int | None = None,
    dry_run: bool = False,
    force_resync: bool = False,
) -> SyncSummary:
    started_at = datetime.now(timezone.utc)
    start_monotonic = time.monotonic()

    settings = Settings.from_env(require_api_key=not dry_run)
    article_limit = limit if limit is not None else settings.article_limit
    if article_limit <= 0:
        raise ValueError("--limit must be a positive integer.")

    articles, file_paths = scrape_and_save(
        base_url=settings.zendesk_base_url,
        output_dir=settings.articles_dir,
        limit=article_limit,
    )
    logger.info(
        "Scraped %d articles from Zendesk -> %s/",
        len(articles),
        settings.articles_dir.as_posix(),
    )

    if dry_run and not settings.api_key:
        summary = _build_offline_dry_run_summary(settings, articles)
    else:
        syncer = GeminiVectorStoreSyncer.from_settings(settings)
        summary = syncer.sync(
            list(zip(articles, file_paths)),
            dry_run=dry_run,
            force_resync=force_resync,
        )

    duration_seconds = time.monotonic() - start_monotonic
    record_run_artifacts(
        settings=settings,
        summary=summary,
        scraped_count=len(articles),
        started_at=started_at,
        duration_seconds=duration_seconds,
    )

    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _configure_logging(verbose=args.verbose)
    try:
        run_pipeline(
            limit=args.limit,
            dry_run=args.dry_run,
            force_resync=args.force_resync,
        )
        return 0
    except Exception as exc:
        logger.exception("Sync pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
