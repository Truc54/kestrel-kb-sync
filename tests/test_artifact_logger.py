from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.artifact_logger import (
    GIST_JSON_FILENAME,
    GIST_LOG_FILENAME,
    format_run_table_row,
    prepend_log_row,
    publish_run_to_gist,
    record_run_artifacts,
)
from src.config import Settings
from src.vector_store import ArticleSyncRecord, SyncSummary


def _make_settings(
    tmp_path: Path,
    *,
    gist_token: str | None = None,
    gist_id: str | None = None,
) -> Settings:
    return Settings(
        api_key="dummy-key",
        zendesk_base_url="https://support.optisigns.com",
        article_limit=35,
        vector_store_name="kestrel-kb-store",
        vector_store_id=None,
        gemini_model="gemini-3.5-flash",
        chunk_max_tokens=400,
        chunk_overlap_tokens=40,
        articles_dir=tmp_path / "data" / "articles",
        state_file=tmp_path / "data" / "state.json",
        logs_dir=tmp_path / "logs",
        gist_token=gist_token,
        gist_id=gist_id,
    )


def _make_summary(*, dry_run: bool = False) -> SyncSummary:
    return SyncSummary(
        store_name="fileSearchStores/store-1",
        store_display_name="kestrel-kb-store",
        total_articles=35,
        added=1,
        updated=2,
        skipped=32,
        files_embedded=3,
        chunks_embedded=14,
        total_estimated_chunks=171,
        chunk_max_tokens=400,
        chunk_overlap_tokens=40,
        dry_run=dry_run,
        records=[
            ArticleSyncRecord(
                article_id=101,
                slug="youtube-guide",
                url="https://support.optisigns.com/hc/en-us/articles/101-youtube-guide",
                content_hash="abc123",
                action="added",
                estimated_chunks=4,
                document_name="fileSearchStores/store-1/documents/d1",
            )
        ],
    )


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeSession:
    def __init__(self, existing_md: str | None = None) -> None:
        self.existing_md = existing_md
        self.calls: list[tuple[str, str, Any]] = []

    def get(self, url: str, timeout: int = 15) -> _FakeResponse:
        self.calls.append(("GET", url, None))
        files = {GIST_LOG_FILENAME: {"content": self.existing_md}} if self.existing_md else {}
        return _FakeResponse({"files": files})

    def patch(self, url: str, json: dict[str, Any], timeout: int = 15) -> _FakeResponse:
        self.calls.append(("PATCH", url, json))
        return _FakeResponse({"html_url": "https://gist.github.com/user/gist123"})


def test_prepend_log_row_keeps_newest_first_and_trims_history() -> None:
    row1 = "| 2026-12-23 00:00:00 UTC | OK | 35 | 35 | 0 | 0 | 35 | 171 | 171 | 120.0s | `kestrel-kb-store` |"
    row2 = "| 2026-12-24 00:00:00 UTC | OK | 35 | 0 | 1 | 34 | 1 | 4 | 171 | 9.5s | `kestrel-kb-store` |"
    row3 = "| 2026-12-25 00:00:00 UTC | OK | 35 | 0 | 0 | 35 | 0 | 0 | 171 | 5.2s | `kestrel-kb-store` |"

    md1 = prepend_log_row(None, row1, max_rows=2)
    md2 = prepend_log_row(md1, row2, max_rows=2)
    md3 = prepend_log_row(md2, row3, max_rows=2)

    assert row3 in md3
    assert row2 in md3
    assert row1 not in md3
    assert md3.index(row3) < md3.index(row2)


def test_publish_run_to_gist_updates_markdown_and_json() -> None:
    payload = {
        "status": "ok",
        "run_at": "2026-12-24T00:00:05+00:00",
        "duration_seconds": 8.42,
        "scraped_articles": 35,
        "summary": {
            "store_display_name": "kestrel-kb-store",
            "added": 0,
            "updated": 1,
            "skipped": 34,
            "files_embedded": 1,
            "chunks_embedded": 4,
            "total_estimated_chunks": 171,
        },
    }
    row = format_run_table_row(payload)
    assert "| 2026-12-24 00:00:05 UTC | OK | 35 | 0 | 1 | 34 | 1 | 4 | 171 | 8.4s | `kestrel-kb-store` |" == row

    fake_session = _FakeSession(
        existing_md=prepend_log_row(
            None,
            "| 2026-12-23 00:00:00 UTC | OK | 35 | 35 | 0 | 0 | 35 | 171 | 171 | 90.0s | `kestrel-kb-store` |",
        )
    )
    gist_url = publish_run_to_gist(
        gist_token="dummy-gist-token",
        gist_id="gist123",
        last_run_payload=payload,
        session=fake_session,  # type: ignore[arg-type]
    )

    assert gist_url == "https://gist.github.com/user/gist123"
    assert [c[0] for c in fake_session.calls] == ["GET", "PATCH"]
    patch_files = fake_session.calls[1][2]["files"]
    assert GIST_LOG_FILENAME in patch_files
    assert GIST_JSON_FILENAME in patch_files
    assert row in patch_files[GIST_LOG_FILENAME]["content"]
    assert "2026-12-23 00:00:00 UTC" in patch_files[GIST_LOG_FILENAME]["content"]
    assert json.loads(patch_files[GIST_JSON_FILENAME]["content"])["scraped_articles"] == 35


def test_record_run_artifacts_skips_gist_when_unconfigured_or_dry_run(tmp_path: Path) -> None:
    started_at = datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc)

    # Normal run without GIST_TOKEN/GIST_ID writes both local files and skips Gist.
    settings = _make_settings(tmp_path)
    result = record_run_artifacts(
        settings=settings,
        summary=_make_summary(dry_run=False),
        scraped_count=35,
        started_at=started_at,
        duration_seconds=6.5,
    )
    assert result.last_run_path.exists()
    assert result.state_path is not None and result.state_path.exists()
    assert result.gist_url is None

    # Dry run does not write state.json and does not publish to Gist even if configured.
    dry_settings = _make_settings(
        tmp_path / "dry",
        gist_token="dummy-gist-token",
        gist_id="gist123",
    )
    dry_result = record_run_artifacts(
        settings=dry_settings,
        summary=_make_summary(dry_run=True),
        scraped_count=35,
        started_at=started_at,
        duration_seconds=2.0,
    )
    assert dry_result.last_run_path.exists()
    assert dry_result.state_path is None
    assert dry_result.gist_url is None
