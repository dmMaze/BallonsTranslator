"""Qt UTF-16 and grapheme indexing used by transformed glyph layouts."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from functools import lru_cache

from qtpy.QtCore import QRegularExpression, QTextBoundaryFinder
from qtpy.QtGui import QTextBlock, QTextCharFormat


@lru_cache(maxsize=1024)
def _utf16_boundaries(text: str):
    """Return each Python character boundary in Qt's UTF-16 coordinates."""
    boundaries = [0]
    offset = 0
    for char in text:
        offset += 2 if ord(char) > 0xFFFF else 1
        boundaries.append(offset)
    return tuple(boundaries)


def _utf16_length(text: str) -> int:
    return _utf16_boundaries(text)[-1]


def _document_offset(offset: int, start: int, length: int) -> int:
    """Map a visible UTF-16 position past or within a temporary preedit.

    >>> [_document_offset(i, 1, 2) for i in range(5)]
    [0, 1, 1, 1, 2]
    """
    return offset - min(length, max(0, offset - start))


def _text_with_preedit(text: str, position: int, preedit: str) -> str:
    """Insert native composition at a Qt UTF-16 boundary.

    >>> _text_with_preedit('𠮷本', 2, '한')
    '𠮷한本'
    """
    index = bisect_left(_utf16_boundaries(text), position)
    return text[:index] + preedit + text[index:]


def _preedit_range(start: int, end: int, at: int, size: int) -> tuple[int, int]:
    """A boundary preedit belongs to the preceding run, except at offset zero.

    >>> _preedit_range(0, 1, 1, 2), _preedit_range(1, 2, 1, 2)
    ((0, 3), (3, 4))
    """
    return (start + size if start and start >= at else start, end + size if end >= at else end)


def visible_formats(
    block: QTextBlock, start: int, end: int,
) -> tuple[tuple[int, int, QTextCharFormat], ...]:
    """Clip document fragments to a visible UTF-16 interval, including IME text.

    >>> callable(visible_formats)
    True
    """
    native = block.layout()
    at, size = native.preeditAreaPosition(), _utf16_length(native.preeditAreaText())
    lookup = getattr(block.document().documentLayout(), 'fragment_format_ranges', None)
    if lookup is not None:
        if not size or end <= at:
            return lookup(block.blockNumber(), start, end)
        # Include the insertion's owner even for a line of only preedit text.
        first = start if start < at else max(0, at - 1, start - size)
        spans = lookup(block.blockNumber(), first, max(1, at, end - size))
    else:
        # Detached Qt documents have no SceneTextLayout index.
        spans = []
        it = block.begin()
        while not it.atEnd():
            fragment = it.fragment()
            lo = fragment.position() - block.position()
            spans.append((lo, lo + fragment.length(), fragment.charFormat()))
            it += 1

    result = []
    for lo, hi, fmt in spans:
        lo, hi = _preedit_range(lo, hi, at, size)
        if lo < end and hi > start:
            result.append((max(lo, start), min(hi, end), fmt))
    return tuple(result)


def _utf16_slice(text: str, start: int, length: int) -> str:
    """Slice without allowing a Qt offset inside a surrogate pair to split it."""
    boundaries = _utf16_boundaries(text)
    start = max(0, min(start, boundaries[-1]))
    end = max(start, min(start + length, boundaries[-1]))
    py_start = max(0, bisect_right(boundaries, start) - 1)
    py_end = min(len(text), bisect_left(boundaries, end))
    return text[py_start:py_end]


def _utf16_char_at(text: str, offset: int) -> str:
    if not text:
        return ''
    boundaries = _utf16_boundaries(text)
    offset = max(0, min(offset, boundaries[-1] - 1))
    return text[bisect_right(boundaries, offset) - 1]


_GRAPHEME = QRegularExpression(r'\X')


def _iter_grapheme_ranges(text: str) -> Iterator[tuple[int, int]]:
    """Yield Qt UTF-16 ranges, keeping joined emoji and Indic clusters intact."""
    kind = QTextBoundaryFinder.BoundaryType.Grapheme
    finder = QTextBoundaryFinder(kind, text)
    offsets = _utf16_boundaries(text) if '\u200d' in text else ()
    start = minimum_end = 0
    while (end := finder.toNextBoundary()) != -1:
        if offsets and end < offsets[-1]:
            if end < minimum_end:
                continue
            index = bisect_left(offsets, end)
            if offsets[index] != end:
                # Mixed scripts can make Qt split a surrogate pair. Recheck
                # the affected run in isolation, including any emoji modifier.
                run = _GRAPHEME.match(text, start).captured().split('\u200d', 1)[0]
                if run:
                    minimum_end = start + QTextBoundaryFinder(kind, run).toNextBoundary()
                continue
            if text[index] == '\u200d' and text[index - 1].isprintable():
                continue
            # Qt 5 can split a joined emoji. Consult \X only at the joiner,
            # since older versions may also combine adjacent unjoined emoji.
            if '\u200d' in text[index - 1:index + 1] and _GRAPHEME.match(text, start).capturedEnd() > end:
                continue
            # A combining mark may attach to the joiner itself after a flag.
            if text[index - 1] == '\u200d' and _GRAPHEME.match(text, end - 1).capturedEnd() > end:
                continue
        yield start, end
        start = end


def _has_multiple_graphemes(text: str) -> bool:
    if len(text) < 2:
        return False
    ranges = _iter_grapheme_ranges(text)
    next(ranges, None)
    return next(ranges, None) is not None


@lru_cache(maxsize=1024)
def _grapheme_ranges(text: str) -> tuple[tuple[int, int], ...]:
    """Return grapheme ranges in Qt UTF-16 coordinates.

    >>> _grapheme_ranges('A')
    ((0, 1),)
    """
    return tuple(_iter_grapheme_ranges(text))


def _grapheme_count(text: str) -> int:
    """Count Qt grapheme clusters for the vertical one-column layout."""
    return len(_grapheme_ranges(text))
