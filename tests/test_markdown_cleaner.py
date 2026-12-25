from __future__ import annotations

from pathlib import Path

from src.markdown_cleaner import (
    compute_content_hash,
    extract_slug,
    html_to_markdown,
    normalize_article,
    save_articles,
)


def test_strips_navigation_scripts_styles_and_ads() -> None:
    html = """
    <header><div class="navbar">Top Nav</div></header>
    <nav><a href="/home">Home</a></nav>
    <div class="breadcrumbs">Support &gt; Apps</div>
    <script>alert("xss");</script>
    <style>.hidden { display: none; }</style>
    <div class="promo-banner">Buy now!</div>
    <div class="widget ad">Multi-class ad</div>
    <div id="sidebar-ad">Sponsored</div>
    <article>
        <h1>How to Use YouTube</h1>
        <p>Follow these steps to add a video.</p>
    </article>
    <aside role="complementary">Related sidebar</aside>
    <footer>Copyright 2026</footer>
    """

    md = html_to_markdown(html)

    assert "# How to Use YouTube" in md
    assert "Follow these steps to add a video." in md
    for forbidden in (
        "Top Nav",
        "Home",
        "Support > Apps",
        "alert(",
        ".hidden",
        "Buy now!",
        "Multi-class ad",
        "Sponsored",
        "Related sidebar",
        "Copyright 2026",
    ):
        assert forbidden not in md


def test_converts_headings_to_atx_style() -> None:
    html = """
    <h1>Main Title</h1>
    <h2>Setup Steps</h2>
    <h3>Optional Settings</h3>
    <p>Details here.</p>
    """

    md = html_to_markdown(html)

    assert "# Main Title" in md
    assert "## Setup Steps" in md
    assert "### Optional Settings" in md


def test_preserves_fenced_code_blocks_with_and_without_language() -> None:
    html = """
    <p>Example payload:</p>
    <pre><code class="language-json">{"channel": "signage", "mute": true}</code></pre>
    <pre><code>echo "hello world"</code></pre>
    """

    md = html_to_markdown(html)

    assert '```json\n{"channel": "signage", "mute": true}\n```' in md
    assert '```\necho "hello world"\n```' in md


def test_preserves_relative_links_and_unwraps_broken_anchors() -> None:
    html = """
    <p>Read the <a href="/hc/en-us/articles/123-test">Setup Guide</a> for details.</p>
    <p>Also visit <a href="https://example.com/docs">External Docs</a>.</p>
    <p>Ignore <a href="javascript:void(0)">click here</a> and <a href="#">top</a>.</p>
    """

    md = html_to_markdown(html)

    assert "[Setup Guide](/hc/en-us/articles/123-test)" in md
    assert "[External Docs](https://example.com/docs)" in md
    assert "javascript:" not in md
    assert "click here" in md
    assert "[top](#)" not in md


def test_converts_video_iframes_and_strips_tracking_iframes_and_data_images() -> None:
    html = """
    <p>Watch the tutorial:</p>
    <iframe src="//www.youtube.com/embed/abc123"></iframe>
    <iframe src="https://tracker.example.com/pixel"></iframe>
    <img src="data:image/png;base64,AAAA" alt="inline" />
    <img src="https://cdn.example.com/step1.png" alt="Step 1" />
    """

    md = html_to_markdown(html)

    assert "[Embedded Video](https://www.youtube.com/embed/abc123)" in md
    assert "tracker.example.com" not in md
    assert "data:image/png" not in md
    assert "![Step 1](https://cdn.example.com/step1.png)" in md


def test_normalize_article_header_and_deterministic_hash() -> None:
    raw = {
        "id": 360051014713,
        "title": "How to Use YouTube with OptiSigns",
        "html_url": "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
        "updated_at": "2026-10-01T00:00:00Z",
        "body": "<h2>Steps</h2><p>Go to <a href=\"/hc/en-us/articles/999-apps\">Apps</a>.</p>",
    }

    first = normalize_article(raw)
    second = normalize_article(raw)

    assert first.slug == "how-to-use-youtube-with-optisigns"
    assert first.markdown.startswith(
        "# How to Use YouTube with OptiSigns\n\n"
        "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns\n\n"
        "---\n\n"
    )
    assert "[Apps](/hc/en-us/articles/999-apps)" in first.markdown
    assert first.content_hash == second.content_hash
    assert first.content_hash == compute_content_hash(first.markdown)

    edited_raw = {**raw, "body": "<h2>Steps</h2><p>Updated instructions.</p>"}
    edited = normalize_article(edited_raw)
    assert edited.content_hash != first.content_hash


def test_extract_slug_fallbacks_and_save_articles_handles_collisions(tmp_path: Path) -> None:
    assert (
        extract_slug(
            "https://support.optisigns.com/hc/en-us/articles/42-Quick-Start",
            "Quick Start",
            42,
        )
        == "quick-start"
    )
    assert extract_slug("", "Custom Title!", 7) == "custom-title"
    assert extract_slug("", "   ", 99) == "article-99"

    article_a = normalize_article(
        {
            "id": 101,
            "title": "Duplicate Name",
            "html_url": "https://support.optisigns.com/hc/en-us/articles/101-Duplicate-Name",
            "updated_at": "2026-10-01T00:00:00Z",
            "body": "<p>First version</p>",
        }
    )
    article_b = normalize_article(
        {
            "id": 202,
            "title": "Duplicate Name",
            "html_url": "https://support.optisigns.com/hc/en-us/articles/202-Duplicate-Name",
            "updated_at": "2026-10-02T00:00:00Z",
            "body": "<p>Second version</p>",
        }
    )

    written = save_articles([article_a, article_b], output_dir=tmp_path)

    assert [path.name for path in written] == [
        "duplicate-name.md",
        "duplicate-name-202.md",
    ]
    assert written[0].read_text(encoding="utf-8") == article_a.markdown
    assert written[1].read_text(encoding="utf-8") == article_b.markdown
