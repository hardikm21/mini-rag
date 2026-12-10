"""Token-based sliding-window chunker with overlap and citation metadata.

Strategy: encode the whole document with the cl100k_base tokenizer, then take
windows of CHUNK_SIZE tokens that step forward by (CHUNK_SIZE - CHUNK_OVERLAP).
Each chunk records its position (index, token range, character offset) and the
nearest heading above it, so answers can cite "title / section / position".
"""
from __future__ import annotations

import bisect
import logging
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # offline or tokenizer download failed -> word fallback
    _ENC = None
    log.warning("tiktoken unavailable, falling back to whitespace tokens")

_WORD_RE = re.compile(r"\S+\s*|\s+")
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")


def encode(text: str) -> list:
    return _ENC.encode(text) if _ENC else _WORD_RE.findall(text)


def decode(tokens: list) -> str:
    return _ENC.decode(tokens) if _ENC else "".join(tokens)


def count_tokens(text: str) -> int:
    return len(encode(text))


@dataclass
class Chunk:
    text: str
    index: int
    token_start: int
    token_end: int
    char_start: int
    section: str


def _find_headings(text: str) -> list[tuple[int, str]]:
    """Return (char_offset, heading) pairs.

    A heading is a Markdown heading, or a short line (<= 10 words, no closing
    punctuation) that sits on its own between blank lines.
    """
    headings: list[tuple[int, str]] = []
    lines = text.splitlines(keepends=True)
    offset = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        md = _MD_HEADING.match(line)
        if md:
            headings.append((offset, md.group(1).strip()))
        elif stripped:
            prev_blank = i == 0 or not lines[i - 1].strip()
            next_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
            # A sentence ending in ":" that introduces a list is not a heading; short labels like "Day 1:" are.
            ends_colon = stripped.endswith(":")
            label_ok = not ends_colon or any(ch.isdigit() for ch in stripped) or len(stripped.split()) <= 2
            if (
                label_ok
                and prev_blank
                and next_blank
                and len(stripped.split()) <= 10
                and stripped[-1] not in ".?!,;"
                and not stripped.startswith(("-", "*", "|", "Q:", "A:"))
            ):
                headings.append((offset, stripped.rstrip(":")))
        offset += len(line)
    return headings


def _section_for(headings: list[tuple[int, str]], positions: list[int], char_pos: int) -> str:
    # Use the heading closest above the chunk start; if the chunk opens with a
    # heading, that heading counts.
    i = bisect.bisect_right(positions, char_pos + 1) - 1
    return headings[i][1] if i >= 0 else "Introduction"


def chunk_text(text: str, size: int, overlap: int) -> list[Chunk]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than the chunk size")

    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    tokens = encode(text)
    headings = _find_headings(text)
    heading_positions = [pos for pos, _ in headings]
    step = size - overlap

    chunks: list[Chunk] = []
    start = 0
    while True:
        end = min(start + size, len(tokens))
        chunk_str = decode(tokens[start:end]).strip()
        char_start = len(decode(tokens[:start])) if start else 0
        if chunk_str:
            chunks.append(
                Chunk(
                    text=chunk_str,
                    index=len(chunks),
                    token_start=start,
                    token_end=end,
                    char_start=char_start,
                    section=_section_for(headings, heading_positions, char_start),
                )
            )
        if end >= len(tokens):
            break
        start += step
    return chunks
