"""Jieba precise-mode word interiors for Koharu Chinese line breaking."""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Iterator
from zlib import error as ZlibError
from zipfile import BadZipFile, ZipFile

from ballontranslator.utils.logger import logger
from .rendering.indexing import _utf16_boundaries


_BLOCK = re.compile(
    r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002a6df\U0002a700-\U0002ebef\U0002f800-\U0002fa1f'
    r'A-Za-z0-9+#&._%-]+'
)
_HMM_HAN = re.compile(r'[\u4e00-\u9fd5]{2,}')
_TOTAL = math.log(60101964)  # Sum of the 349045 jieba-rs 0.12.0 frequencies.
_MISSING = (-1e20,) * 4
# Predecessors for begin, end, middle and single, in jieba's tie order.
_PREVIOUS = (
    ((1, -.5897149736854513), (3, -.7211965654669841)),
    ((0, -.510825623765990), (2, -.33344856811948514)),
    ((0, -.916290731874155), (2, -1.2603623820268226)),
    ((1, -.8085250474669937), (3, -.6658631448798212)),
)


@lru_cache(maxsize=1)
def _dictionary() -> ZipFile | None:
    try:
        return ZipFile(Path(__file__).parents[2] / 'assets/koharu/jieba.dat')
    except (OSError, BadZipFile) as error:
        logger.warning('Restore assets/koharu/jieba.dat for Chinese word breaks: %s', error)
        return None


@lru_cache(maxsize=96)
def _page(index: int) -> tuple[dict[str, int], dict[str, list[float]]]:
    # Pages keyed by the high bytes of the first scalar avoid parsing the
    # entire vocabulary on the GUI thread. The packaged data is immutable.
    archive = _dictionary()
    if archive is None:
        return {}, {}
    try:
        words, emissions = json.loads(archive.read(str(index)))
    except KeyError:
        return {}, {}
    except (OSError, BadZipFile, ValueError, TypeError, ZlibError) as error:
        logger.warning('Ignoring damaged Koharu word dictionary page %s: %s', index, error)
        return {}, {}
    return words, emissions


def _unknown(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    """Recover multi-character words in runs of consecutive singletons."""
    if end - start < 2 or text[start:end] in _page(ord(text[start]) >> 8)[0]:
        return
    for match in _HMM_HAN.finditer(text, start, end):
        scores = [-.26268660809250016, -1e20, -1e20, -1.4652633398537678]
        history = []
        for i, char in enumerate(match.group()):
            emission = _page(ord(char) >> 8)[1].get(char, _MISSING)
            if i == 0:
                scores = [value + prob for value, prob in zip(scores, emission)]
                continue
            choices = [max((scores[prev] + transition + prob, prev)
                           for prev, transition in pair)
                       for pair, prob in zip(_PREVIOUS, emission)]
            scores, previous = zip(*choices)
            history.append(previous)
        state = 1 if scores[1] > scores[3] else 3
        cuts = [match.end()]
        for pos, previous in enumerate(reversed(history), 1):
            state = previous[state]
            if state in (1, 3):
                cuts.append(match.end() - pos)
        cuts.append(match.start())
        cuts.reverse()
        for left, right in zip(cuts, cuts[1:]):
            if right - left > 1:
                yield left, right


def _words(text: str) -> Iterator[tuple[int, int]]:
    """Best suffix path by log frequency, preferring longer words on ties."""
    size = len(text)
    scores = [0.] * (size + 1)
    ends = [0] * size
    for start in reversed(range(size)):
        words, _ = _page(ord(text[start]) >> 8)
        best = -math.inf
        for end in range(start + 1, min(start + 16, size) + 1):
            frequency = words.get(text[start:end])
            if frequency:
                score = math.log(frequency) - _TOTAL + scores[end]
                if score >= best:
                    best, ends[start] = score, end
        if not ends[start]:
            best, ends[start] = scores[start + 1] - _TOTAL, start + 1
        scores[start] = best
    start = singles = 0
    while start < size:
        end = ends[start]
        if end > start + 1:
            yield from _unknown(text, singles, start)
            yield start, end
            singles = end
        start = end
    yield from _unknown(text, singles, size)


@lru_cache(maxsize=512)
def chinese_word_ranges(text: str) -> tuple[tuple[int, int], ...]:
    """Return only nontrivial Han words in Qt UTF-16 offsets.

    >>> chinese_word_ranges('已经去了吗')
    ((0, 2),)
    """
    offsets = _utf16_boundaries(text)
    spans = []
    for match in _BLOCK.finditer(text):
        word = match.group()
        if len(word) < 2 or word.isascii():
            continue
        for start, end in _words(word):
            if not word[start:end].isascii():
                spans.append((offsets[match.start() + start], offsets[match.start() + end]))
    return tuple(spans)
