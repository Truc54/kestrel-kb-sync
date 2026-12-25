from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import Settings
from src.vector_store import SyncSummary

logger = logging.getLogger(__name__)

GIST_API_BASE = "https://api.github.com/gists"
GIST_LOG_FILENAME = "kestrel-daily-sync-logs.md"
GIST_JSON_FILENAME = "last_run.json"
MAX_HISTORY_ROWS = 30

LOG_TABLE_HEADER = (
    "# Kestrel KB Sync — Daily Job Run Logs\n\n"
    "Automated daily knowledge-base delta sync status (newest run first).\n\n"
    "| Run Time (UTC) | Status | Scraped | Added | Updated | Skipped "
    "| Embedded Files | Embedded Chunks | Corpus Chunks | Duration | Store |\n"
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
)


@dataclass(frozen=True)
class ArtifactResult:
    last_run_path: Path
    state_path: Path | None
    gist_url: str | None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _build_gist_session(gist_token: str) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "PATCH"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.headers.update(
        {
            "Authorization": f"Bearer {gist_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "kestrel-kb-sync/1.0",
        }
    )
    return session


def build_last_run_payload(
    *,
    settings: Settings,
    summary: SyncSummary,
    scraped_count: int,
    started_at: datetime,
    duration_seconds: float,
) -> dict[str, Any]:
    return {
        "status": "ok",
        "run_at": started_at.isoformat(),
        "duration_seconds": round(duration_seconds, 2),
        "scraped_articles": scraped_count,
        "articles_dir": str(settings.articles_dir.as_posix()),
        "summary": summary.to_dict(),
    }


def save_local_snapshots(
    *,
    settings: Settings,
    summary: SyncSummary,
    scraped_count: int,
    started_at: datetime,
    duration_seconds: float,
) -> tuple[Path, Path | None, dict[str, Any]]:
    run_timestamp = started_at.isoformat()
    last_run_path = settings.logs_dir / "last_run.json"
    last_run_payload = build_last_run_payload(
        settings=settings,
        summary=summary,
        scraped_count=scraped_count,
        started_at=started_at,
        duration_seconds=duration_seconds,
    )
    _write_json(last_run_path, last_run_payload)

    state_path: Path | None = None
    if not summary.dry_run:
        state_path = settings.state_file
        state_payload = {
            "updated_at": run_timestamp,
            "store_name": summary.store_name,
            "store_display_name": summary.store_display_name,
            "chunk_max_tokens": summary.chunk_max_tokens,
            "chunk_overlap_tokens": summary.chunk_overlap_tokens,
            "articles": {
                str(record.article_id): {
                    "slug": record.slug,
                    "url": record.url,
                    "content_hash": record.content_hash,
                    "document_name": record.document_name,
                    "estimated_chunks": record.estimated_chunks,
                    "last_action": record.action,
                    "synced_at": run_timestamp,
                }
                for record in summary.records
            },
        }
        _write_json(state_path, state_payload)

    return last_run_path, state_path, last_run_payload


def format_run_table_row(payload: dict[str, Any]) -> str:
    raw_run_at = str(payload.get("run_at", ""))
    try:
        parsed_dt = datetime.fromisoformat(raw_run_at.replace("Z", "+00:00"))
        run_time_label = parsed_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        run_time_label = raw_run_at or "unknown"

    status = str(payload.get("status", "ok")).upper()
    scraped = int(payload.get("scraped_articles", 0))
    duration = float(payload.get("duration_seconds", 0.0))
    summary = payload.get("summary") or {}

    added = int(summary.get("added", 0))
    updated = int(summary.get("updated", 0))
    skipped = int(summary.get("skipped", 0))
    files_embedded = int(summary.get("files_embedded", 0))
    chunks_embedded = int(summary.get("chunks_embedded", 0))
    corpus_chunks = int(summary.get("total_estimated_chunks", 0))
    store_label = str(summary.get("store_display_name") or summary.get("store_name") or "-")

    return (
        f"| {run_time_label} | {status} | {scraped} | {added} | {updated} | {skipped} "
        f"| {files_embedded} | {chunks_embedded} | {corpus_chunks} | {duration:.1f}s | `{store_label}` |"
    )


def _extract_existing_table_rows(markdown: str | None) -> list[str]:
    if not markdown:
        return []
    rows: list[str] = []
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        if line.startswith("| Run Time (UTC)") or line.startswith("| :---"):
            continue
        rows.append(line)
    return rows


def prepend_log_row(
    existing_markdown: str | None,
    new_row: str,
    max_rows: int = MAX_HISTORY_ROWS,
) -> str:
    existing_rows = _extract_existing_table_rows(existing_markdown)
    combined_rows = [new_row, *existing_rows][:max_rows]
    return f"{LOG_TABLE_HEADER}\n" + "\n".join(combined_rows) + "\n"


def publish_run_to_gist(
    *,
    gist_token: str,
    gist_id: str,
    last_run_payload: dict[str, Any],
    session: requests.Session | None = None,
    timeout: int = 15,
) -> str:
    http = session or _build_gist_session(gist_token)
    url = f"{GIST_API_BASE}/{gist_id}"

    existing_md: str | None = None
    get_response = http.get(url, timeout=timeout)
    get_response.raise_for_status()
    gist_files = (get_response.json() or {}).get("files") or {}
    if GIST_LOG_FILENAME in gist_files:
        existing_md = (gist_files[GIST_LOG_FILENAME] or {}).get("content")

    updated_md = prepend_log_row(existing_md, format_run_table_row(last_run_payload))
    patch_body = {
        "files": {
            GIST_LOG_FILENAME: {"content": updated_md},
            GIST_JSON_FILENAME: {"content": json.dumps(last_run_payload, indent=2) + "\n"},
        }
    }
    patch_response = http.patch(url, json=patch_body, timeout=timeout)
    patch_response.raise_for_status()
    return str((patch_response.json() or {}).get("html_url") or f"https://gist.github.com/{gist_id}")


def record_run_artifacts(
    *,
    settings: Settings,
    summary: SyncSummary,
    scraped_count: int,
    started_at: datetime,
    duration_seconds: float,
) -> ArtifactResult:
    last_run_path, state_path, last_run_payload = save_local_snapshots(
        settings=settings,
        summary=summary,
        scraped_count=scraped_count,
        started_at=started_at,
        duration_seconds=duration_seconds,
    )
    logger.info("Saved run summary -> %s", last_run_path.as_posix())
    if state_path is not None:
        logger.info("Saved local state mirror -> %s", state_path.as_posix())

    gist_url: str | None = None
    if summary.dry_run:
        logger.debug("Dry run: skipped GitHub Gist artifact publish.")
    elif settings.gist_token and settings.gist_id:
        try:
            gist_url = publish_run_to_gist(
                gist_token=settings.gist_token,
                gist_id=settings.gist_id,
                last_run_payload=last_run_payload,
            )
            logger.info("Published public run log -> %s", gist_url)
        except requests.RequestException as exc:
            logger.warning("Failed to publish run log to GitHub Gist: %s", exc)
    else:
        logger.debug("GIST_TOKEN/GIST_ID not configured; skipped GitHub Gist publish.")

    return ArtifactResult(
        last_run_path=last_run_path,
        state_path=state_path,
        gist_url=gist_url,
    )
