"""Cutting documents into chunks: sizes, overlap, code windows, and the Markdown sections."""

from app.chunking import normalize, split_code, split_text
from app.loaders import _markdown_blocks
from app.translit import to_latin


def test_empty_text_gives_no_chunks():
    assert split_text("   \n\n  ") == []


def test_chunks_respect_the_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(30))
    chunks = split_text(text, size=500, overlap=80)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)


def test_overlap_repeats_the_end_of_the_previous_chunk():
    text = "\n\n".join(f"Sentence number {i} is here." for i in range(60))
    chunks = split_text(text, size=200, overlap=50)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert previous[-20:].split()[-1] in current


def test_a_very_long_sentence_is_cut_hard():
    chunks = split_text("x" * 2500, size=1000, overlap=0)
    assert [len(c) for c in chunks] == [1000, 1000, 500]


def test_normalize_joins_hyphenated_words_and_spaces():
    assert normalize("inter-\nnet  is\t\tbig\n\n\n\nend") == "internet is big\n\nend"


def test_code_windows_have_line_numbers_and_overlap():
    code = "\n".join(f"line {i}" for i in range(1, 151))
    windows = split_code(code, max_lines=60, overlap=10)
    assert windows[0][0] == 1
    assert windows[-1][1] == 150
    for (_, end, _), (start, _, _) in zip(windows, windows[1:], strict=False):
        assert start <= end                # the next window starts inside the previous one


def test_markdown_is_split_at_headings_but_not_inside_code_blocks():
    text = "intro\n# One\nbody 1\n```\n# not a heading\n```\n## Two\nbody 2"
    blocks = _markdown_blocks(text)
    assert [h for h, _ in blocks] == [None, "One", "Two"]
    assert "# not a heading" in blocks[1][1]


def test_cyrillic_to_latin():
    assert to_latin("Љубав, Ђорђе, Џон и Њујорк") == "Ljubav, Đorđe, Džon i Njujork"
