from __future__ import annotations

import time
from dataclasses import dataclass, field

import wikipediaapi


@dataclass
class WikipediaArticle:
    """A fetched Wikipedia article with sections preserved."""
    title: str
    url: str
    summary: str
    full_text: str
    sections: dict[str, str] = field(default_factory=dict)


def build_doc_id(tmdb_id: int, title: str) -> str:
    """Stable, human-readable document ID."""
    return f"movie:{tmdb_id}"


class WikipediaFetcher:
    """Fetches Wikipedia articles by title with graceful missing-page handling.

    Uses wikipedia-api (not the 'wikipedia' package) — it exposes sections
    properly, which the chunker needs for structure-aware splitting.
    Rate-limit: 200ms sleep between requests to be a polite API citizen.
    Returns None (not raises) for missing pages — ingestion skips them.
    """

    def __init__(self, language: str = "en", user_agent: str = "graphrag-compare/0.1") -> None:
        self._wiki = wikipediaapi.Wikipedia(
            language=language,
            extract_format=wikipediaapi.ExtractFormat.WIKI,
            user_agent=user_agent,
        )
        self._rate_limit_secs = 0.2

    def fetch(self, title: str) -> WikipediaArticle | None:
        """Fetch a Wikipedia article by title. Returns None if not found."""
        page = self._wiki.page(title)
        if not page.exists():
            return None

        sections: dict[str, str] = {}
        for section in page.sections:
            if section.text.strip():
                sections[section.title] = section.text.strip()

        time.sleep(self._rate_limit_secs)

        return WikipediaArticle(
            title=page.title,
            url=page.fullurl,
            summary=page.summary,
            full_text=page.text,
            sections=sections,
        )

    def fetch_with_fallbacks(self, title: str, fallbacks: list[str]) -> WikipediaArticle | None:
        """Try the primary title, then fallbacks if not found."""
        for candidate in [title] + fallbacks:
            result = self.fetch(candidate)
            if result is not None:
                return result
        return None
