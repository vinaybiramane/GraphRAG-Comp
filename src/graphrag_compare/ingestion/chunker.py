from __future__ import annotations

from graphrag_compare.core.models import Chunk
from graphrag_compare.ingestion.wikipedia import WikipediaArticle


def _split_text(text: str, max_chars: int) -> list[str]:
    """Split text into chunks of at most max_chars, breaking at sentence boundaries.

    Falls back to word boundaries if no sentence breaks exist.
    """
    if len(text) <= max_chars:
        return [text]

    # Try splitting by sentence (period followed by space)
    sentences = text.replace(".\n", ". ").split(". ")

    # If we only have one "sentence" (no periods), split by words instead
    if len(sentences) == 1:
        words = text.split()
        chunks: list[str] = []
        current_chunk: list[str] = []
        current_len = 0

        for word in words:
            word_len = len(word) + 1  # +1 for space
            if current_len + word_len > max_chars and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_len = word_len
            else:
                current_chunk.append(word)
                current_len += word_len

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return [c for c in chunks if c.strip()]

    # Split by sentences when they exist
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence) + 2
        if current_len + sentence_len > max_chars and current:
            chunks.append(". ".join(current) + ".")
            current = [sentence]
            current_len = sentence_len
        else:
            current.append(sentence)
            current_len += sentence_len

    if current:
        chunks.append(". ".join(current))

    return [c for c in chunks if c.strip()]


def chunk_article(
    doc_id: str,
    article: WikipediaArticle,
    max_chars: int = 1000,
) -> list[Chunk]:
    """Split a WikipediaArticle into Chunks using section boundaries.

    Each section becomes one or more chunks. Chunks never cross section
    boundaries — this preserves semantic coherence (a 'Plot' chunk never
    bleeds into 'Cast' information).
    """
    chunks: list[Chunk] = []
    ordinal = 0

    if article.sections:
        sections_to_chunk = list(article.sections.items())
    else:
        sections_to_chunk = [("Full", article.full_text)]

    for section_name, section_text in sections_to_chunk:
        if not section_text.strip():
            continue

        section_pos = article.full_text.find(section_text[:50])
        if section_pos == -1:
            section_pos = 0

        sub_chunks = _split_text(section_text.strip(), max_chars)

        running_pos = section_pos
        for sub in sub_chunks:
            char_start = running_pos
            char_end = char_start + len(sub)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{ordinal}",
                    doc_id=doc_id,
                    text=sub,
                    section=section_name,
                    char_start=char_start,
                    char_end=char_end,
                    ordinal=ordinal,
                )
            )
            running_pos = char_end + 1
            ordinal += 1

    return chunks
