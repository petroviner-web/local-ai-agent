"""Turning files and web pages into chunks with a location.

Every loader returns a Document: a title, a kind and a list of chunks. Each
chunk keeps *where* it came from (page, section or lines), so an answer can
later say "README.md, section Quick start" or "report.pdf, page 12".
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .chunking import normalize, split_code, split_text
from .config import settings

PROSE_EXT = {".md": "markdown", ".markdown": "markdown", ".txt": "text", ".rst": "text"}
CODE_EXT = {
    ".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".gd", ".cs", ".c", ".h", ".cpp", ".hpp", ".cc",
    ".cu", ".cuh", ".hip", ".java", ".kt", ".go", ".rs", ".rb", ".php", ".swift", ".sql", ".sh",
    ".ps1", ".bat", ".css", ".scss", ".html", ".vue", ".svelte", ".yml", ".yaml", ".toml", ".ini",
    ".cfg", ".gradle", ".cmake",
}
CODE_NAMES = {"Dockerfile", "Makefile", "CMakeLists.txt", "docker-compose.yml"}
DOC_EXT = {".pdf": "pdf", ".docx": "docx"}

# Folders that hold dependencies, build output or tool caches, not your own content.
SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env", "dist", "build", "out", "target",
    ".next", ".nuxt", ".godot", ".import", ".idea", ".vscode", "bin", "obj", ".pytest_cache",
    ".mypy_cache", "coverage", ".gradle", "Library", "Temp",
}
# Never index anything that looks like a secret, even if it sits in a project folder.
SECRET_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^\.env", r"\.pem$", r"\.key$", r"^id_(rsa|ed25519|ecdsa)", r"\.pfx$", r"\.p12$",
        r"\.kdbx$", r"credential", r"secret", r"\.keystore$", r"(^|[_.-])tokens?\.(json|txt)$",
    )
]

MAX_TEXT_BYTES = 1_000_000      # skip huge generated text files (minified bundles, data dumps)
MAX_DOC_BYTES = 50_000_000      # PDF / Word limit
MAX_WEB_BYTES = 5_000_000


@dataclass
class Document:
    source: str                     # "inbox/report.pdf", "projects/neon_rain/main.gd" or a URL
    title: str
    kind: str                       # pdf, docx, markdown, text, code, web
    chunks: list[dict] = field(default_factory=list)   # {"text": ..., "page"/"section"/"start_line"...}


def is_secret(name: str) -> bool:
    return any(p.search(name) for p in SECRET_PATTERNS)


def kind_of(path: Path) -> str | None:
    """Which loader handles this file, or None if we skip it."""
    if is_secret(path.name):
        return None
    ext = path.suffix.lower()
    if ext in DOC_EXT:
        return DOC_EXT[ext]
    if ext in PROSE_EXT:
        return PROSE_EXT[ext]
    if ext in CODE_EXT or path.name in CODE_NAMES:
        return "code"
    return None


def _read_text(path: Path) -> str | None:
    data = path.read_bytes()
    if len(data) > MAX_TEXT_BYTES or b"\x00" in data[:8192]:
        return None                 # too big or binary
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1250", errors="replace")   # older Serbian/Croatian Windows files


def _sections(lines: list[tuple[str | None, str]]) -> list[dict]:
    """Chunk (heading, text) blocks; each chunk carries its heading so it keeps context."""
    chunks = []
    for heading, body in lines:
        for piece in split_text(body, settings.chunk_size, settings.chunk_overlap):
            text = f"{heading}\n\n{piece}" if heading else piece
            chunks.append({"text": text, "section": heading})
    return chunks


def _markdown_blocks(text: str) -> list[tuple[str | None, str]]:
    """Split Markdown at headings (#, ##, ...) into (heading, body) blocks."""
    blocks: list[tuple[str | None, str]] = []
    heading, body = None, []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else re.match(r"^(#{1,6})\s+(.*)", line)
        if match:
            if any(b.strip() for b in body):
                blocks.append((heading, "\n".join(body)))
            heading, body = match.group(2).strip(), []
        else:
            body.append(line)
    if any(b.strip() for b in body):
        blocks.append((heading, "\n".join(body)))
    return blocks


def load_pdf(path: Path, source: str) -> Document:
    from pypdf import PdfReader

    reader = PdfReader(path)
    title = (reader.metadata.title if reader.metadata else None) or path.stem
    doc = Document(source, str(title), "pdf")
    for number, page in enumerate(reader.pages, start=1):
        for piece in split_text(page.extract_text() or "", settings.chunk_size, settings.chunk_overlap):
            doc.chunks.append({"text": piece, "page": number})
    return doc


def load_docx(path: Path, source: str) -> Document:
    import docx

    d = docx.Document(str(path))
    title = d.core_properties.title or path.stem
    blocks: list[tuple[str | None, str]] = []
    heading, body = None, []
    for para in d.paragraphs:
        style = (para.style.name or "") if para.style is not None else ""
        if style.startswith("Heading") or style == "Title":
            if any(b.strip() for b in body):
                blocks.append((heading, "\n\n".join(body)))
            heading, body = para.text.strip() or heading, []
        elif para.text.strip():
            body.append(para.text)
    for table in d.tables:                      # tables become "cell | cell" lines
        rows = [" | ".join(c.text.strip() for c in row.cells) for row in table.rows]
        body.append("\n".join(rows))
    if any(b.strip() for b in body):
        blocks.append((heading, "\n\n".join(body)))
    return Document(source, title, "docx", _sections(blocks))


def load_file(path: Path, source: str) -> Document | None:
    """Load one file; None means it is not a supported, readable file."""
    kind = kind_of(path)
    if kind is None:
        return None
    if kind in ("pdf", "docx"):
        if path.stat().st_size > MAX_DOC_BYTES:
            return None
        return load_pdf(path, source) if kind == "pdf" else load_docx(path, source)

    text = _read_text(path)
    if text is None:
        return None
    if kind == "markdown":
        blocks = _markdown_blocks(text)
        title = next((h for h, _ in blocks if h), path.stem)
        return Document(source, title, "markdown", _sections(blocks))
    if kind == "text":
        return Document(source, path.stem, "text", [{"text": t} for t in split_text(text, settings.chunk_size, settings.chunk_overlap)])

    # Code: windows of lines; the file path goes into the text so the embedding "knows" where it is.
    doc = Document(source, path.name, "code")
    for start, end, chunk in split_code(text):
        doc.chunks.append({"text": f"File: {source} (lines {start}-{end})\n\n{chunk}", "start_line": start, "end_line": end})
    return doc


async def load_url(url: str) -> Document:
    """Download a web page and keep only its main text (no menus, ads or footers)."""
    import trafilatura

    if not re.match(r"^https?://", url, re.IGNORECASE):
        raise ValueError("Only http:// and https:// addresses are supported")
    headers = {"User-Agent": "local-ai-agent/0.1 (+personal knowledge base)"}
    async with httpx.AsyncClient(follow_redirects=True, timeout=20.0, headers=headers) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        if len(resp.content) > MAX_WEB_BYTES:
            raise ValueError("Page is larger than 5 MB")
        html = resp.text

    text = trafilatura.extract(html, url=url, include_comments=False, include_tables=True) or ""
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else None) or url
    chunks = [{"text": t} for t in split_text(normalize(text), settings.chunk_size, settings.chunk_overlap)]
    if not chunks:
        raise ValueError("No readable text found on the page")
    return Document(url, title, "web", chunks)
