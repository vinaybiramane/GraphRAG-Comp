import pytest
from unittest.mock import MagicMock, patch

from graphrag_compare.ingestion.wikipedia import WikipediaFetcher, WikipediaArticle


def test_article_has_required_fields():
    article = WikipediaArticle(
        title="Inception",
        url="https://en.wikipedia.org/wiki/Inception",
        summary="Inception is a 2010 film.",
        full_text="Inception is a 2010 film directed by Christopher Nolan.",
        sections={"Plot": "Dom Cobb is a thief..."},
    )
    assert article.title == "Inception"
    assert len(article.full_text) > 0


def test_fetcher_returns_none_for_missing_article():
    fetcher = WikipediaFetcher(language="en")
    with patch.object(fetcher._wiki, "page") as mock_page:
        mock_page.return_value.exists.return_value = False
        result = fetcher.fetch("This Movie Does Not Exist 99999")
    assert result is None


def test_fetcher_returns_article_for_known_page():
    fetcher = WikipediaFetcher(language="en")
    mock_page = MagicMock()
    mock_page.exists.return_value = True
    mock_page.title = "Inception"
    mock_page.summary = "2010 film."
    mock_page.fullurl = "https://en.wikipedia.org/wiki/Inception"
    mock_page.text = "Inception is a 2010 film directed by Christopher Nolan."
    mock_page.sections = []
    with patch.object(fetcher._wiki, "page", return_value=mock_page):
        result = fetcher.fetch("Inception")
    assert result is not None
    assert result.title == "Inception"
    assert "Nolan" in result.full_text


def test_build_doc_id():
    from graphrag_compare.ingestion.wikipedia import build_doc_id
    assert build_doc_id(1726, "Iron Man") == "movie:1726"
