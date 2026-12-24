from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

from google import genai
from google.genai import errors, types

from src.config import Settings
from src.markdown_cleaner import NormalizedArticle

logger = logging.getLogger(__name__)

HASH_PREFIX_LENGTH = 16
DISPLAY_NAME_MAX_SLUG_LENGTH = 80
METADATA_MAX_STRING_LENGTH = 200
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_OPERATION_TIMEOUT_SECONDS = 180.0
DEFAULT_INITIAL_POLL_INTERVAL = 1.0
DEFAULT_MAX_POLL_INTERVAL = 5.0

T = TypeVar("T")


@dataclass(frozen=True)
class RemoteDocument:
    name: str
    display_name: str
    article_id: int
    slug: str
    hash_prefix: str
    sha256: str | None = None
    state: str | None = None


@dataclass(frozen=True)
class ArticleSyncRecord:
    article_id: int
    slug: str
    url: str
    content_hash: str
    action: str
    estimated_chunks: int
    document_name: str | None = None


@dataclass(frozen=True)
class SyncSummary:
    store_name: str
    store_display_name: str
    total_articles: int
    added: int
    updated: int
    skipped: int
    files_embedded: int
    chunks_embedded: int
    total_estimated_chunks: int
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    dry_run: bool
    records: list[ArticleSyncRecord]

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_name": self.store_name,
            "store_display_name": self.store_display_name,
            "total_articles": self.total_articles,
            "added": self.added,
            "updated": self.updated,
            "skipped": self.skipped,
            "files_embedded": self.files_embedded,
            "chunks_embedded": self.chunks_embedded,
            "total_estimated_chunks": self.total_estimated_chunks,
            "chunk_max_tokens": self.chunk_max_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "dry_run": self.dry_run,
            "records": [asdict(record) for record in self.records],
        }


def estimate_chunk_count(
    markdown_text: str,
    max_tokens: int = 400,
    overlap: int = 40,
) -> int:
    """Estimate chunk count under whitespace tokenization with fixed overlap."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")
    if overlap < 0 or overlap >= max_tokens:
        raise ValueError("overlap must satisfy 0 <= overlap < max_tokens.")

    token_count = len(markdown_text.split())
    if token_count == 0:
        return 0
    if token_count <= max_tokens:
        return 1

    step = max_tokens - overlap
    return 1 + math.ceil((token_count - max_tokens) / step)


def build_document_display_name(article: NormalizedArticle) -> str:
    short_slug = article.slug[:DISPLAY_NAME_MAX_SLUG_LENGTH]
    hash_prefix = article.content_hash[:HASH_PREFIX_LENGTH]
    return f"{article.article_id}|{short_slug}|{hash_prefix}"


def build_custom_metadata(article: NormalizedArticle) -> list[types.CustomMetadata]:
    entries = [
        ("article_id", str(article.article_id)),
        ("slug", article.slug[:METADATA_MAX_STRING_LENGTH]),
        ("sha256", article.content_hash),
        ("updated_at", article.updated_at),
        ("article_url", article.url[:METADATA_MAX_STRING_LENGTH]),
    ]
    return [
        types.CustomMetadata(key=key, string_value=value)
        for key, value in entries
        if value
    ]


def _extract_metadata_map(raw_metadata: Any) -> dict[str, str]:
    metadata: dict[str, str] = {}
    if not raw_metadata:
        return metadata

    for item in raw_metadata:
        if isinstance(item, dict):
            key = item.get("key")
            value = item.get("string_value")
        else:
            key = getattr(item, "key", None)
            value = getattr(item, "string_value", None)
        if key and value is not None:
            metadata[str(key)] = str(value)
    return metadata


def _normalize_state(raw_state: Any) -> str | None:
    if raw_state is None:
        return None
    value = getattr(raw_state, "value", raw_state)
    return str(value)


def parse_remote_document(doc: Any) -> RemoteDocument | None:
    """Parse identity metadata from a Gemini FileSearchStore Document."""
    doc_name = str(getattr(doc, "name", "") or "").strip()
    if not doc_name:
        return None

    display_name = str(getattr(doc, "display_name", "") or "").strip()
    metadata = _extract_metadata_map(getattr(doc, "custom_metadata", None))
    state = _normalize_state(getattr(doc, "state", None))

    parsed_id: int | None = None
    parsed_slug = ""
    parsed_hash_prefix = ""

    parts = display_name.split("|")
    if len(parts) >= 3 and parts[0].strip().isdigit():
        parsed_id = int(parts[0].strip())
        parsed_slug = "|".join(parts[1:-1]).strip()
        parsed_hash_prefix = parts[-1].strip().lower()

    meta_id = metadata.get("article_id", "").strip()
    if meta_id.isdigit():
        parsed_id = int(meta_id)

    meta_slug = metadata.get("slug", "").strip()
    if meta_slug:
        parsed_slug = meta_slug

    sha256 = metadata.get("sha256", "").strip().lower() or None
    if sha256:
        parsed_hash_prefix = sha256[:HASH_PREFIX_LENGTH]

    if parsed_id is None or not parsed_hash_prefix:
        return None

    return RemoteDocument(
        name=doc_name,
        display_name=display_name,
        article_id=parsed_id,
        slug=parsed_slug,
        hash_prefix=parsed_hash_prefix,
        sha256=sha256,
        state=state,
    )


def hash_matches(article: NormalizedArticle, remote_doc: RemoteDocument) -> bool:
    if remote_doc.state and remote_doc.state.endswith("STATE_FAILED"):
        return False
    if remote_doc.sha256:
        return remote_doc.sha256.lower() == article.content_hash.lower()
    return remote_doc.hash_prefix.lower() == article.content_hash[:HASH_PREFIX_LENGTH].lower()


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, errors.APIError):
        return getattr(exc, "code", None) in RETRYABLE_STATUS_CODES
    return isinstance(exc, (ConnectionError, TimeoutError))


class GeminiVectorStoreSyncer:
    def __init__(
        self,
        client: Any,
        *,
        store_display_name: str,
        store_id: str | None = None,
        chunk_max_tokens: int = 400,
        chunk_overlap_tokens: int = 40,
        operation_timeout_seconds: float = DEFAULT_OPERATION_TIMEOUT_SECONDS,
        initial_poll_interval: float = DEFAULT_INITIAL_POLL_INTERVAL,
        max_poll_interval: float = DEFAULT_MAX_POLL_INTERVAL,
        max_retries: int = 4,
        retry_base_delay: float = 1.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.store_display_name = store_display_name
        self.store_id = store_id
        self.chunk_max_tokens = chunk_max_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.operation_timeout_seconds = operation_timeout_seconds
        self.initial_poll_interval = initial_poll_interval
        self.max_poll_interval = max_poll_interval
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._sleep = sleep_fn

    @classmethod
    def from_settings(cls, settings: Settings) -> GeminiVectorStoreSyncer:
        client = genai.Client(api_key=settings.api_key)
        return cls(
            client=client,
            store_display_name=settings.vector_store_name,
            store_id=settings.vector_store_id,
            chunk_max_tokens=settings.chunk_max_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )

    def _call_with_retry(self, action_name: str, fn: Callable[[], T]) -> T:
        for attempt in range(self.max_retries):
            try:
                return fn()
            except Exception as exc:
                is_last_attempt = attempt >= self.max_retries - 1
                if is_last_attempt or not _is_retryable_error(exc):
                    raise
                delay = self.retry_base_delay * (2**attempt)
                logger.warning(
                    "Transient error during %s (%s); retrying in %.1fs...",
                    action_name,
                    exc,
                    delay,
                )
                self._sleep(delay)
        raise RuntimeError(f"Unreachable retry state during {action_name}")

    def get_or_create_store(self, *, create_if_missing: bool = True) -> tuple[str, str]:
        if self.store_id:
            normalized_id = (
                self.store_id
                if self.store_id.startswith("fileSearchStores/")
                else f"fileSearchStores/{self.store_id}"
            )
            store = self._call_with_retry(
                "get file search store",
                lambda: self.client.file_search_stores.get(name=normalized_id),
            )
            return str(store.name), str(store.display_name or self.store_display_name)

        stores = self._call_with_retry(
            "list file search stores",
            lambda: list(self.client.file_search_stores.list()),
        )
        for store in stores:
            if (getattr(store, "display_name", None) or "").strip() == self.store_display_name:
                return str(store.name), str(store.display_name)

        if not create_if_missing:
            return "", self.store_display_name

        created = self._call_with_retry(
            "create file search store",
            lambda: self.client.file_search_stores.create(
                config={"display_name": self.store_display_name}
            ),
        )
        logger.info(
            "Created Gemini FileSearchStore: %s (%s)",
            created.name,
            created.display_name or self.store_display_name,
        )
        return str(created.name), str(created.display_name or self.store_display_name)

    def list_remote_documents(self, store_name: str) -> dict[int, list[RemoteDocument]]:
        raw_docs = self._call_with_retry(
            "list remote documents",
            lambda: list(self.client.file_search_stores.documents.list(parent=store_name)),
        )
        by_article_id: dict[int, list[RemoteDocument]] = {}
        for doc in raw_docs:
            parsed = parse_remote_document(doc)
            if parsed is None:
                logger.debug(
                    "Ignoring unmanaged remote document: %s",
                    getattr(doc, "name", "<unknown>"),
                )
                continue
            by_article_id.setdefault(parsed.article_id, []).append(parsed)
        return by_article_id

    def delete_document(self, document_name: str) -> None:
        self._call_with_retry(
            f"delete document {document_name}",
            lambda: self.client.file_search_stores.documents.delete(
                name=document_name,
                config={"force": True},
            ),
        )

    def _wait_for_operation(self, operation: Any, *, label: str) -> Any:
        deadline = time.monotonic() + self.operation_timeout_seconds
        poll_interval = self.initial_poll_interval

        while not getattr(operation, "done", False):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for Gemini indexing operation for '{label}'."
                )
            self._sleep(poll_interval)
            current_op = operation
            operation = self._call_with_retry(
                f"poll indexing operation for {label}",
                lambda: self.client.operations.get(current_op),
            )
            poll_interval = min(poll_interval * 1.5, self.max_poll_interval)

        op_error = getattr(operation, "error", None)
        if op_error:
            raise RuntimeError(f"Gemini indexing failed for '{label}': {op_error}")
        return operation

    def upload_article(
        self,
        store_name: str,
        article: NormalizedArticle,
        file_path: Path,
    ) -> str | None:
        config = types.UploadToFileSearchStoreConfig(
            display_name=build_document_display_name(article),
            mime_type="text/markdown",
            chunking_config=types.ChunkingConfig(
                white_space_config=types.WhiteSpaceConfig(
                    max_tokens_per_chunk=self.chunk_max_tokens,
                    max_overlap_tokens=self.chunk_overlap_tokens,
                )
            ),
            custom_metadata=build_custom_metadata(article),
        )
        operation = self._call_with_retry(
            f"upload {article.slug}",
            lambda: self.client.file_search_stores.upload_to_file_search_store(
                file_search_store_name=store_name,
                file=str(file_path),
                config=config,
            ),
        )
        completed = self._wait_for_operation(operation, label=article.slug)
        response = getattr(completed, "response", None)
        return getattr(response, "document_name", None) if response else None

    def sync(
        self,
        items: Sequence[tuple[NormalizedArticle, Path]],
        *,
        dry_run: bool = False,
        force_resync: bool = False,
    ) -> SyncSummary:
        store_name, store_display_name = self.get_or_create_store(
            create_if_missing=not dry_run
        )
        if store_name:
            logger.info(
                "Connected to Gemini FileSearchStore: %s (%s)",
                store_name,
                store_display_name,
            )
            remote_by_id = self.list_remote_documents(store_name)
        else:
            logger.info(
                "Dry run: store '%s' does not exist yet; all articles would be added.",
                store_display_name,
            )
            remote_by_id = {}

        added = 0
        updated = 0
        skipped = 0
        files_embedded = 0
        chunks_embedded = 0
        total_estimated_chunks = 0
        records: list[ArticleSyncRecord] = []

        for article, file_path in items:
            estimated_chunks = estimate_chunk_count(
                article.markdown,
                max_tokens=self.chunk_max_tokens,
                overlap=self.chunk_overlap_tokens,
            )
            total_estimated_chunks += estimated_chunks
            existing_docs = remote_by_id.get(article.article_id, [])

            if not existing_docs:
                doc_name: str | None = None
                if not dry_run:
                    doc_name = self.upload_article(store_name, article, file_path)
                added += 1
                files_embedded += 1
                chunks_embedded += estimated_chunks
                records.append(
                    ArticleSyncRecord(
                        article_id=article.article_id,
                        slug=article.slug,
                        url=article.url,
                        content_hash=article.content_hash,
                        action="added",
                        estimated_chunks=estimated_chunks,
                        document_name=doc_name,
                    )
                )
                logger.info(
                    "  [ADD] %s (%d chunks)",
                    article.slug,
                    estimated_chunks,
                )
                continue

            matching_docs = (
                []
                if force_resync
                else [doc for doc in existing_docs if hash_matches(article, doc)]
            )

            if matching_docs:
                keeper = matching_docs[0]
                stale_duplicates = [
                    doc for doc in existing_docs if doc.name != keeper.name
                ]
                if stale_duplicates and not dry_run:
                    for stale_doc in stale_duplicates:
                        self.delete_document(stale_doc.name)
                skipped += 1
                records.append(
                    ArticleSyncRecord(
                        article_id=article.article_id,
                        slug=article.slug,
                        url=article.url,
                        content_hash=article.content_hash,
                        action="skipped",
                        estimated_chunks=estimated_chunks,
                        document_name=keeper.name,
                    )
                )
                logger.debug("  [SKIP] %s (unchanged)", article.slug)
                continue

            doc_name = None
            if not dry_run:
                for old_doc in existing_docs:
                    self.delete_document(old_doc.name)
                doc_name = self.upload_article(store_name, article, file_path)
            updated += 1
            files_embedded += 1
            chunks_embedded += estimated_chunks
            records.append(
                ArticleSyncRecord(
                    article_id=article.article_id,
                    slug=article.slug,
                    url=article.url,
                    content_hash=article.content_hash,
                    action="updated",
                    estimated_chunks=estimated_chunks,
                    document_name=doc_name,
                )
            )
            logger.info(
                "  [UPDATE] %s (%d chunks)",
                article.slug,
                estimated_chunks,
            )

        if dry_run:
            logger.info(
                "[DRY RUN] Would embed %d files (%d chunks) [strategy: %d max whitespace tokens, %d overlap; corpus total: %d chunks]",
                files_embedded,
                chunks_embedded,
                self.chunk_max_tokens,
                self.chunk_overlap_tokens,
                total_estimated_chunks,
            )
            logger.info(
                "[DRY RUN] Delta Sync Summary — added: %d, updated: %d, skipped: %d",
                added,
                updated,
                skipped,
            )
        else:
            logger.info(
                "Embedded %d files (%d chunks) [strategy: %d max whitespace tokens, %d overlap; corpus total: %d chunks]",
                files_embedded,
                chunks_embedded,
                self.chunk_max_tokens,
                self.chunk_overlap_tokens,
                total_estimated_chunks,
            )
            logger.info(
                "Delta Sync Summary — added: %d, updated: %d, skipped: %d",
                added,
                updated,
                skipped,
            )

        return SyncSummary(
            store_name=store_name,
            store_display_name=store_display_name,
            total_articles=len(items),
            added=added,
            updated=updated,
            skipped=skipped,
            files_embedded=files_embedded,
            chunks_embedded=chunks_embedded,
            total_estimated_chunks=total_estimated_chunks,
            chunk_max_tokens=self.chunk_max_tokens,
            chunk_overlap_tokens=self.chunk_overlap_tokens,
            dry_run=dry_run,
            records=records,
        )
