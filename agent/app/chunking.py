"""Splitting text into chunks.

Why chunks: the embedding of a whole 50-page PDF would be a blurry average of
everything in it. Small pieces (a few paragraphs) each get a sharp "meaning",
so a question finds exactly the paragraph that answers it.

Why overlap: a sentence that sits on the border between two chunks would
otherwise be cut in half; repeating the end of one chunk at the start of the
next keeps that context in at least one of them.
"""

import re

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def normalize(text: str) -> str:
    """Tidy whitespace that PDF and web extraction leave behind."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"-\n(?=[a-zčćžšđ])", "", text)  # join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _pieces(text: str, size: int) -> list[str]:
    """Break text into pieces no longer than `size`: paragraphs, then sentences, then hard cuts."""
    pieces = []
    for para in _PARAGRAPH.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            pieces.append(para)
            continue
        for sentence in _SENTENCE_END.split(para):
            while len(sentence) > size:
                cut = sentence.rfind(" ", 0, size)
                cut = cut if cut > size // 2 else size
                pieces.append(sentence[:cut].strip())
                sentence = sentence[cut:]
            if sentence.strip():
                pieces.append(sentence.strip())
    return pieces


def _tail(text: str, overlap: int) -> str:
    """The last `overlap` characters of text, starting at a word border."""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def split_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Greedily pack pieces into chunks of about `size` characters, with `overlap` carried over."""
    text = normalize(text)
    if not text:
        return []
    chunks: list[str] = []
    current = ""
    for piece in _pieces(text, size):
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            carried = _tail(current, overlap)
            current = f"{carried}\n\n{piece}" if carried and len(carried) + len(piece) + 2 <= size else piece
        else:
            current = piece
    if current:
        chunks.append(current)
    return chunks


def split_code(text: str, max_lines: int = 60, overlap: int = 10) -> list[tuple[int, int, str]]:
    """Split source code into windows of lines, returning (start_line, end_line, text), 1-based.

    A window prefers to end on a blank line (usually between functions), so a
    function is less often cut in the middle.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    result = []
    start = 0
    while start < len(lines):
        end = min(start + max_lines, len(lines))
        if end < len(lines):
            for i in range(end - 1, max(start + max_lines // 2, end - 15), -1):
                if not lines[i].strip():
                    end = i + 1
                    break
        chunk = "\n".join(lines[start:end]).strip("\n")
        if chunk.strip():
            result.append((start + 1, end, chunk))
        if end >= len(lines):
            break
        start = max(end - overlap, start + 1)
    return result
