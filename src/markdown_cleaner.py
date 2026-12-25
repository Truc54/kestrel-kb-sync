from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag
from markdownify import MarkdownConverter

NOISE_TAGS = (
    "script",
    "style",
    "nav",
    "footer",
    "header",
    "aside",
    "form",
    "noscript",
    "svg",
)

NOISE_CLASS_PATTERN = re.compile(
    r"(^|[\s\-_])(nav|navbar|breadcrumb|breadcrumbs|ad|ads|advert|advertisement|banner|promo|sidebar|share|social)($|[\s\-_])",
    re.IGNORECASE,
)

VIDEO_HOSTS = ("youtube.com", "youtu.be", "vimeo.com", "loom.com", "wistia.com")


@dataclass(frozen=True)
class NormalizedArticle:
    article_id: int
    title: str
    slug: str
    url: str
    updated_at: str
    markdown: str
    content_hash: str


class ArticleMarkdownConverter(MarkdownConverter):
    def convert_pre(self, el: Tag, text: str, parent_tags: set[str] | None = None) -> str:
        code_tag = el.find("code")
        language = ""
        if code_tag and code_tag.get("class"):
            for cls_name in code_tag.get("class", []):
                if cls_name.startswith("language-"):
                    candidate = cls_name.removeprefix("language-")
                    if candidate.lower() != "auto":
                        language = candidate
                    break

        raw_code = code_tag.get_text() if code_tag else el.get_text()
        raw_code = raw_code.strip("\n")
        if not raw_code:
            return ""
        return f"\n\n```{language}\n{raw_code}\n```\n\n"


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return cleaned or "article"


def extract_slug(html_url: str, title: str, article_id: int) -> str:
    path_segment = urlparse(html_url).path.rstrip("/").rsplit("/", 1)[-1]
    match = re.match(r"^\d+-(.+)$", path_segment)
    if match:
        candidate = slugify(match.group(1))
        if candidate:
            return candidate
    if title.strip():
        return slugify(title)
    return f"article-{article_id}"


def _is_noise_element(tag: Tag) -> bool:
    if not isinstance(tag, Tag) or tag.attrs is None:
        return False
    classes = " ".join(tag.get("class") or [])
    tag_id = str(tag.get("id") or "")
    role = str(tag.get("role") or "").lower()
    if role in {"navigation", "banner", "complementary"}:
        return True
    return bool(NOISE_CLASS_PATTERN.search(classes) or NOISE_CLASS_PATTERN.search(tag_id))


def _clean_soup(soup: BeautifulSoup) -> BeautifulSoup:
    for tag in soup.find_all(NOISE_TAGS):
        tag.decompose()

    for tag in list(soup.find_all(True)):
        if tag.parent is None:
            continue
        if _is_noise_element(tag):
            tag.decompose()

    for iframe in list(soup.find_all("iframe")):
        src = (iframe.get("src") or "").strip()
        if src.startswith("//"):
            src = f"https:{src}"
        if any(host in src.lower() for host in VIDEO_HOSTS):
            link = soup.new_tag("a", href=src)
            link.string = "Embedded Video"
            paragraph = soup.new_tag("p")
            paragraph.append(link)
            iframe.replace_with(paragraph)
        else:
            iframe.decompose()

    for anchor in list(soup.find_all("a")):
        href = (anchor.get("href") or "").strip()
        if not href or href == "#" or href.lower().startswith("javascript:"):
            anchor.unwrap()
        else:
            anchor["href"] = href

    for img in list(soup.find_all("img")):
        src = (img.get("src") or "").strip()
        if not src or src.startswith("data:"):
            img.decompose()

    return soup


def html_to_markdown(html: str) -> str:
    if not html or not html.strip():
        return ""

    soup = _clean_soup(BeautifulSoup(html, "html.parser"))
    converter = ArticleMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        strong_em_symbol="*",
    )
    markdown = converter.convert_soup(soup)
    markdown = markdown.replace("\xa0", " ").replace("\u200b", "")
    lines = [line.rstrip() for line in markdown.splitlines()]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def compute_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_article(raw: dict[str, Any]) -> NormalizedArticle:
    article_id = int(raw["id"])
    title = (raw.get("title") or f"Article {article_id}").strip()
    url = (raw.get("html_url") or "").strip()
    updated_at = (raw.get("updated_at") or "").strip()
    slug = extract_slug(url, title, article_id)
    body_md = html_to_markdown(raw.get("body") or "")

    full_markdown = f"# {title}\n\nArticle URL: {url}\n\n---\n\n{body_md}\n"
    return NormalizedArticle(
        article_id=article_id,
        title=title,
        slug=slug,
        url=url,
        updated_at=updated_at,
        markdown=full_markdown,
        content_hash=compute_content_hash(full_markdown),
    )


def save_articles(articles: list[NormalizedArticle], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    used_slugs: set[str] = set()
    written_paths: list[Path] = []

    for article in articles:
        filename_stem = article.slug
        if filename_stem in used_slugs:
            filename_stem = f"{article.slug}-{article.article_id}"
        used_slugs.add(filename_stem)

        file_path = output_dir / f"{filename_stem}.md"
        file_path.write_text(article.markdown, encoding="utf-8")
        written_paths.append(file_path)

    return written_paths
