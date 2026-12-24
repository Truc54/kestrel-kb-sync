from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.markdown_cleaner import NormalizedArticle, compute_content_hash
from src.vector_store import (
    GeminiVectorStoreSyncer,
    build_custom_metadata,
    build_document_display_name,
    estimate_chunk_count,
    parse_remote_document,
)


def _make_article(
    article_id: int,
    slug: str,
    body_text: str,
    updated_at: str = "2026-10-01T00:00:00Z",
) -> NormalizedArticle:
    url = f"https://support.optisigns.com/hc/en-us/articles/{article_id}-{slug}"
    markdown = f"# {slug}\n\nArticle URL: {url}\n\n---\n\n{body_text}\n"
    return NormalizedArticle(
        article_id=article_id,
        title=slug,
        slug=slug,
        url=url,
        updated_at=updated_at,
        markdown=markdown,
        content_hash=compute_content_hash(markdown),
    )


def _write_article_file(tmp_path: Path, article: NormalizedArticle) -> Path:
    file_path = tmp_path / f"{article.slug}.md"
    file_path.write_text(article.markdown, encoding="utf-8")
    return file_path


@dataclass
class _FakeStore:
    name: str
    display_name: str


class _FakeDocumentsAPI:
    def __init__(self, initial_docs: list[Any], call_log: list[tuple[str, Any]]) -> None:
        self.docs: dict[str, Any] = {doc.name: doc for doc in initial_docs}
        self.call_log = call_log

    def list(self, *, parent: str, config: Any = None) -> list[Any]:
        self.call_log.append(("documents.list", parent))
        return list(self.docs.values())

    def delete(self, *, name: str, config: Any = None) -> None:
        self.call_log.append(("documents.delete", {"name": name, "config": config}))
        self.docs.pop(name, None)


class _FakeFileSearchStoresAPI:
    def __init__(
        self,
        *,
        stores: list[_FakeStore] | None = None,
        initial_docs: list[Any] | None = None,
    ) -> None:
        self.call_log: list[tuple[str, Any]] = []
        self.stores: list[_FakeStore] = list(stores or [])
        self.documents = _FakeDocumentsAPI(list(initial_docs or []), self.call_log)
        self._upload_seq = 0

    def list(self, *, config: Any = None) -> list[_FakeStore]:
        self.call_log.append(("stores.list", None))
        return list(self.stores)

    def get(self, *, name: str) -> _FakeStore:
        self.call_log.append(("stores.get", name))
        for store in self.stores:
            if store.name == name:
                return store
        raise KeyError(f"Store not found: {name}")

    def create(self, *, config: dict[str, Any]) -> _FakeStore:
        self.call_log.append(("stores.create", config))
        store = _FakeStore(
            name="fileSearchStores/test-store-1",
            display_name=config["display_name"],
        )
        self.stores.append(store)
        return store

    def upload_to_file_search_store(
        self,
        *,
        file_search_store_name: str,
        file: str,
        config: Any,
    ) -> Any:
        self._upload_seq += 1
        doc_name = f"{file_search_store_name}/documents/doc-{self._upload_seq}"
        self.call_log.append(
            (
                "stores.upload",
                {
                    "store": file_search_store_name,
                    "file": file,
                    "config": config,
                    "doc_name": doc_name,
                },
            )
        )
        self.documents.docs[doc_name] = SimpleNamespace(
            name=doc_name,
            display_name=config.display_name,
            custom_metadata=config.custom_metadata,
            state="STATE_ACTIVE",
        )
        # First poll returns pending; operations.get completes it.
        return SimpleNamespace(
            name=f"operations/op-{self._upload_seq}",
            done=False,
            error=None,
            response=SimpleNamespace(document_name=doc_name),
        )


class _FakeOperationsAPI:
    def __init__(self, call_log: list[tuple[str, Any]]) -> None:
        self.call_log = call_log

    def get(self, operation: Any) -> Any:
        self.call_log.append(("operations.get", operation.name))
        return SimpleNamespace(
            name=operation.name,
            done=True,
            error=None,
            response=operation.response,
        )


class _FakeGenAIClient:
    def __init__(
        self,
        *,
        stores: list[_FakeStore] | None = None,
        initial_docs: list[Any] | None = None,
    ) -> None:
        self.file_search_stores = _FakeFileSearchStoresAPI(
            stores=stores,
            initial_docs=initial_docs,
        )
        self.operations = _FakeOperationsAPI(self.file_search_stores.call_log)

    @property
    def call_log(self) -> list[tuple[str, Any]]:
        return self.file_search_stores.call_log


def _make_remote_doc(
    article: NormalizedArticle,
    *,
    doc_name: str,
    state: str = "STATE_ACTIVE",
    include_metadata: bool = True,
) -> Any:
    return SimpleNamespace(
        name=doc_name,
        display_name=build_document_display_name(article),
        custom_metadata=build_custom_metadata(article) if include_metadata else None,
        state=state,
    )


def test_estimate_chunk_count_boundaries_and_validation() -> None:
    assert estimate_chunk_count("") == 0
    assert estimate_chunk_count("   \n\t  ") == 0
    assert estimate_chunk_count("word") == 1
    assert estimate_chunk_count(" ".join(["w"] * 400), max_tokens=400, overlap=40) == 1
    assert estimate_chunk_count(" ".join(["w"] * 401), max_tokens=400, overlap=40) == 2
    assert estimate_chunk_count(" ".join(["w"] * 760), max_tokens=400, overlap=40) == 2
    assert estimate_chunk_count(" ".join(["w"] * 761), max_tokens=400, overlap=40) == 3

    with pytest.raises(ValueError):
        estimate_chunk_count("hello", max_tokens=0, overlap=0)
    with pytest.raises(ValueError):
        estimate_chunk_count("hello", max_tokens=100, overlap=-1)
    with pytest.raises(ValueError):
        estimate_chunk_count("hello", max_tokens=100, overlap=100)


def test_parse_remote_document_from_display_name_metadata_and_unmanaged() -> None:
    article = _make_article(1001, "youtube-guide", "Watch video steps.")

    from_display = parse_remote_document(
        _make_remote_doc(article, doc_name="stores/s/documents/d1", include_metadata=False)
    )
    assert from_display is not None
    assert from_display.article_id == 1001
    assert from_display.slug == "youtube-guide"
    assert from_display.hash_prefix == article.content_hash[:16]
    assert from_display.sha256 is None

    from_meta = parse_remote_document(
        _make_remote_doc(article, doc_name="stores/s/documents/d2", include_metadata=True)
    )
    assert from_meta is not None
    assert from_meta.sha256 == article.content_hash

    unmanaged = SimpleNamespace(
        name="stores/s/documents/random",
        display_name="manual-upload.pdf",
        custom_metadata=None,
        state="STATE_ACTIVE",
    )
    assert parse_remote_document(unmanaged) is None


def test_initial_sync_creates_store_and_adds_all_articles(tmp_path: Path) -> None:
    articles = [
        _make_article(1, "alpha", " ".join(["alpha"] * 100)),
        _make_article(2, "beta", " ".join(["beta"] * 450)),
        _make_article(3, "gamma", " ".join(["gamma"] * 800)),
    ]
    items = [(art, _write_article_file(tmp_path, art)) for art in articles]

    client = _FakeGenAIClient()
    syncer = GeminiVectorStoreSyncer(
        client,
        store_display_name="kestrel-kb-store",
        sleep_fn=lambda _: None,
    )

    summary = syncer.sync(items)

    assert summary.store_name == "fileSearchStores/test-store-1"
    assert summary.added == 3
    assert summary.updated == 0
    assert summary.skipped == 0
    assert summary.files_embedded == 3
    assert summary.chunks_embedded == sum(estimate_chunk_count(a.markdown) for a in articles)

    uploads = [payload for action, payload in client.call_log if action == "stores.upload"]
    deletes = [payload for action, payload in client.call_log if action == "documents.delete"]
    assert len(uploads) == 3
    assert len(deletes) == 0
    assert uploads[0]["config"].mime_type == "text/markdown"
    assert uploads[0]["config"].chunking_config.white_space_config.max_tokens_per_chunk == 400
    assert uploads[0]["config"].chunking_config.white_space_config.max_overlap_tokens == 40


def test_unchanged_sync_skips_all_without_upload_or_delete(tmp_path: Path) -> None:
    articles = [
        _make_article(1, "alpha", "Alpha content"),
        _make_article(2, "beta", "Beta content"),
        _make_article(3, "gamma", "Gamma content"),
    ]
    items = [(art, _write_article_file(tmp_path, art)) for art in articles]
    existing_docs = [
        _make_remote_doc(art, doc_name=f"fileSearchStores/s1/documents/d{art.article_id}")
        for art in articles
    ]

    client = _FakeGenAIClient(
        stores=[_FakeStore(name="fileSearchStores/s1", display_name="kestrel-kb-store")],
        initial_docs=existing_docs,
    )
    syncer = GeminiVectorStoreSyncer(
        client,
        store_display_name="kestrel-kb-store",
        sleep_fn=lambda _: None,
    )

    summary = syncer.sync(items)

    assert summary.added == 0
    assert summary.updated == 0
    assert summary.skipped == 3
    assert summary.files_embedded == 0
    assert summary.chunks_embedded == 0
    assert not any(action in {"stores.upload", "documents.delete"} for action, _ in client.call_log)


def test_mixed_delta_sync_deletes_old_before_reupload(tmp_path: Path) -> None:
    art_unchanged = _make_article(1, "unchanged", "Same text")
    art_old_version = _make_article(2, "edited", "Old version text")
    art_new_version = _make_article(2, "edited", "Brand new updated text")
    art_brand_new = _make_article(3, "brand-new", "Fresh article text")

    items = [
        (art_unchanged, _write_article_file(tmp_path, art_unchanged)),
        (art_new_version, _write_article_file(tmp_path, art_new_version)),
        (art_brand_new, _write_article_file(tmp_path, art_brand_new)),
    ]

    old_doc_name = "fileSearchStores/s1/documents/d2-old"
    existing_docs = [
        _make_remote_doc(art_unchanged, doc_name="fileSearchStores/s1/documents/d1"),
        _make_remote_doc(art_old_version, doc_name=old_doc_name),
    ]

    client = _FakeGenAIClient(
        stores=[_FakeStore(name="fileSearchStores/s1", display_name="kestrel-kb-store")],
        initial_docs=existing_docs,
    )
    syncer = GeminiVectorStoreSyncer(
        client,
        store_display_name="kestrel-kb-store",
        sleep_fn=lambda _: None,
    )

    summary = syncer.sync(items)

    assert summary.added == 1
    assert summary.updated == 1
    assert summary.skipped == 1
    assert summary.files_embedded == 2

    mutations = [
        (action, payload)
        for action, payload in client.call_log
        if action in {"documents.delete", "stores.upload"}
    ]
    assert len(mutations) == 3
    assert mutations[0][0] == "documents.delete"
    assert mutations[0][1]["name"] == old_doc_name
    assert mutations[0][1]["config"] == {"force": True}
    assert mutations[1][0] == "stores.upload"
    assert "edited.md" in mutations[1][1]["file"]
    assert mutations[2][0] == "stores.upload"
    assert "brand-new.md" in mutations[2][1]["file"]


def test_dry_run_and_failed_state_reupload(tmp_path: Path) -> None:
    art_failed = _make_article(10, "broken-doc", "Retry me")
    items = [(art_failed, _write_article_file(tmp_path, art_failed))]

    # Dry run on missing store must not create store or upload.
    empty_client = _FakeGenAIClient()
    dry_syncer = GeminiVectorStoreSyncer(
        empty_client,
        store_display_name="kestrel-kb-store",
        sleep_fn=lambda _: None,
    )
    dry_summary = dry_syncer.sync(items, dry_run=True)
    assert dry_summary.dry_run is True
    assert dry_summary.added == 1
    assert not any(
        action in {"stores.create", "stores.upload", "documents.delete"}
        for action, _ in empty_client.call_log
    )

    # Remote doc in STATE_FAILED with same hash must still be replaced.
    failed_doc = _make_remote_doc(
        art_failed,
        doc_name="fileSearchStores/s1/documents/d10-failed",
        state="STATE_FAILED",
    )
    client = _FakeGenAIClient(
        stores=[_FakeStore(name="fileSearchStores/s1", display_name="kestrel-kb-store")],
        initial_docs=[failed_doc],
    )
    syncer = GeminiVectorStoreSyncer(
        client,
        store_display_name="kestrel-kb-store",
        sleep_fn=lambda _: None,
    )
    summary = syncer.sync(items)
    assert summary.updated == 1
    assert summary.skipped == 0
