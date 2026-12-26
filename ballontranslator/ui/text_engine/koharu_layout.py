"""Qt measurements and Koharu's page-level sizing policy.

The pure outline and line solver lives in :mod:`koharu_growth`. This module
connects it to BallonsTranslator's rich-text document and applies the policy
from Koharu's placement stage to dialogue, free text and sound effects.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real
from statistics import median_high
from typing import Iterator, Optional, Sequence, TYPE_CHECKING
import unicodedata

from qtpy.QtCore import QRectF, QTextBoundaryFinder
from qtpy.QtGui import QFont, QPainterPath, QTextBlock, QTextCursor, QTextDocument, QTextLayout, QTextLine, QTextOption, QTransform

from ballontranslator.utils.bubble_shape import bubble_path, expand_shared_bubble_shapes
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.fontformat import TextAlignment, pt2px, px2pt
from ballontranslator.utils.logger import logger as LOGGER
from . import koharu_growth as kg
from .koharu_growth import Anchor, Align, Break, MARGINS as KOHARU_MARGINS, Segment
from .koharu_words import chinese_word_ranges
from .koharu_unicode import is_chinese_script_text

if TYPE_CHECKING:
    from ballontranslator.utils.textblock import TextBlock
    from .bubble_layout import BubbleProfile, TextFit
    from .item import TextBlkItem
    from .layout import DocumentFontSizes, SceneTextLayout

KOHARU_ROLE_TEXT_LABELS = (None, '', 'text', 'balloon', 'qipao')
SOUND_LABELS = ('onomatopoeia', 'sfx')
_OPENING = frozenset('‘“(（〔[［{｛〈《「『【⦅｟〘〖«〝')


def koharu_margins() -> tuple[float, ...]:
    """Keep upstream stops above the configured minimum, then try that minimum."""
    endpoint = min(1., max(0., pcfg.bubble_margin_ratio))
    return tuple(stop for stop in KOHARU_MARGINS if stop > endpoint) + (endpoint,)


def _koharu_alignment(fontformat, vertical: bool) -> Align:
    value = fontformat.vertical_alignment if vertical else fontformat.alignment
    if value == TextAlignment.Center:
        return Align.CENTER
    if value == TextAlignment.Right:
        return Align.END
    return Align.START


def koharu_box(block: TextBlock) -> bool:
    """Free text and sound effects use boxes. Respect disabled bubble wrapping."""
    if block.det_model != 'koharu' or (block.bubble_shape and not block.bubble_layout):
        return False
    return block.label in SOUND_LABELS or (
        block.bubble_shape is None and block.label in KOHARU_ROLE_TEXT_LABELS
    )


def koharu_eligible(document: QTextDocument) -> bool:
    """Check the *current* document before building tracking or fitting metrics."""
    from .annotations import AnnotationProperty, emphasis_values

    if not pcfg.koharu_font_sizing_flag:
        return False
    text = document.toPlainText()
    if not text.strip() or any(unicodedata.bidirectional(ch) in ('R', 'AL', 'AN', 'RLE', 'RLO', 'RLI')
                               for ch in text):
        return False
    block = document.firstBlock()
    while block.isValid():
        it = block.begin()
        while not it.atEnd():
            fmt = it.fragment().charFormat()
            if fmt.hasProperty(AnnotationProperty.RUBY_TEXT) or emphasis_values(fmt)[0] != 'none':
                return False
            it += 1
        block = block.next()
    return True


def _block_fragments(block) -> list[tuple[int, int, object]]:
    fragments = []
    it = block.begin()
    while not it.atEnd():
        fragment = it.fragment()
        start = fragment.position() - block.position()
        fragments.append((start, start + fragment.length(), fragment.charFormat()))
        it += 1
    return fragments


def _format_px(fmt) -> float:
    from .layout import font_point_size

    return float(pt2px(font_point_size(fmt.font())))


def _shape_block_line(block: QTextBlock, fragments: Sequence[tuple]) -> tuple[QTextLayout, QTextLine, float]:
    """Shape once at a common em so pixel rounding cannot change the next fit."""
    from .layout import normalized_koharu_char_format

    text = block.text()
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.NoWrap)
    option.setUseDesignMetrics(True)
    ranges = []
    em = max(_format_px(fmt) for _, _, fmt in fragments)
    for start, end, fmt in fragments:
        item = QTextLayout.FormatRange()
        item.start = start
        item.length = end - start
        normalized = normalized_koharu_char_format(fmt, vertical=False)
        font = normalized.font()
        font.setPixelSize(max(1, round(1024 * _format_px(fmt) / em)))
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 100.)
        font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.NoSubpixelAntialias)
        normalized.setFont(font)
        item.format = normalized
        ranges.append(item)
    # A paragraph can inherit different tracking after an HTML round trip.
    # Shape its base font at the same em as the first explicit run.
    shaped = QTextLayout(text, ranges[0].format.font())
    shaped.setTextOption(option)
    shaped.setFormats(ranges)
    shaped.beginLayout()
    line = shaped.createLine()
    if line.isValid():
        line.setLineWidth(1e9)
    shaped.endLayout()
    return shaped, line, em / 1024


def _line_x(line, position: int) -> float:
    if line is None or not line.isValid():
        return 0.0
    position = max(0, min(int(position), line.textLength()))
    value = line.cursorToX(position)
    if isinstance(value, (tuple, list)):
        value = value[0]
    return float(value)


def _line_advance(line, start: int, end: int) -> float:
    if end <= start:
        return 0.0
    return abs(_line_x(line, end) - _line_x(line, start))


def _break_offsets(text: str, chinese: bool) -> set[int]:
    from .rendering.indexing import _utf16_boundaries

    finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Line, text)
    boundaries = set()
    while (end := finder.toNextBoundary()) >= 0:
        boundaries.add(end)
    if chinese:
        # Unicode 17 LB19a permits a break outside CJK quotation marks.
        offsets = _utf16_boundaries(text)
        for i, char in enumerate(text):
            if char in '“‘' and i and unicodedata.east_asian_width(text[i - 1]) in 'WF':
                boundaries.add(offsets[i])
            elif char in '”’' and i + 1 < len(text) and unicodedata.east_asian_width(text[i + 1]) in 'WF':
                boundaries.add(offsets[i + 1])
        for start, end in chinese_word_ranges(text):
            boundaries.difference_update(range(start + 1, end))
    if '·' in text:
        boundaries.difference_update(offset for char, offset in zip(text, _utf16_boundaries(text)) if char == '·')
    return boundaries


def measure_document_segments(document: QTextDocument, vertical: bool) -> list[Segment]:
    """Measure legal UTF-16 breaks, with hanging spaces and mandatory paragraphs.

    >>> measure_document_segments(QTextDocument(''), True)[0].after is Break.END
    True
    """
    from .layout import CharFontFormat, normalized_koharu_char_format
    from .rendering.indexing import _grapheme_ranges, _utf16_length, _utf16_slice
    from .vertical_layout import koharu_vertical_groups, koharu_vertical_cell

    segments = []
    chinese = is_chinese_script_text(document.toPlainText())
    last_block = document.blockCount() - 1
    block = document.firstBlock()
    while block.isValid():
        text = block.text()
        total = _utf16_length(text)
        final = Break.END if block.blockNumber() == last_block else Break.MANDATORY
        if not total:
            segments.append(Segment(end=block.position(), after=final, size=_format_px(block.charFormat())))
            block = block.next()
            continue
        boundaries = _break_offsets(text, chinese)
        fragments = _block_fragments(block)
        if vertical:
            groups, upright = koharu_vertical_groups(block)
            combined = {start: start + length for start, length, _ in groups}
            formats = [CharFontFormat(normalized_koharu_char_format(fmt, vertical=True))
                       for _, _, fmt in fragments]
            index = 0
            advance = trailing = size = opening = 0.
            skip = 0
            punctuation = False
            for first, last in _grapheme_ranges(text):
                if first < skip:
                    continue
                while index + 1 < len(fragments) and first >= fragments[index][1]:
                    index += 1
                fmt = formats[index]
                size = max(size, fmt.em_px)
                if first in combined:
                    last = skip = combined[first]
                    cell = fmt.em_px
                    char = _utf16_slice(text, first, last - first)[-1]
                else:
                    grapheme = _utf16_slice(text, first, last - first)
                    char = grapheme[0]
                    cell, _, _ = koharu_vertical_cell(fmt, grapheme, first in upright)
                    if not advance and char in _OPENING:
                        opening = min(max(0., cell - fmt.em_px * .5), fmt.em_px * .5)
                advance += cell
                if char.isspace():
                    trailing += cell
                else:
                    trailing = 0.
                    punctuation = unicodedata.category(char).startswith('P')
                if last in boundaries or last == total:
                    segments.append(Segment(
                        end=block.position() + last, advance=advance, trailing=trailing,
                        after=final if last == total else Break.NORMAL,
                        punctuation=punctuation, size=size, opening_space=opening,
                    ))
                    advance = trailing = size = opening = 0.
                    punctuation = False
        else:
            shaped, line, scale = _shape_block_line(block, fragments)
            first = 0
            for last in sorted(boundaries | {total}):
                if last <= first:
                    continue
                advance = _line_advance(line, first, last) * scale
                stripped = _utf16_slice(text, first, last - first).rstrip()
                visible = _line_advance(line, first, first + _utf16_length(stripped)) * scale
                size = max(_format_px(fmt) for start, end, fmt in fragments
                           if start < last and end > first)
                opening = 0.
                if stripped and stripped[0] in _OPENING:
                    cell = _line_advance(line, first, first + 1) * scale
                    opening = min(max(0., cell - size * .5), size * .5)
                segments.append(Segment(
                    end=block.position() + last, advance=advance,
                    opening_space=opening,
                    trailing=max(advance - visible, 0.),
                    after=final if last == total else Break.NORMAL,
                    punctuation=bool(stripped) and unicodedata.category(stripped[-1]).startswith('P'),
                    size=size,
                ))
                first = last
        block = block.next()
    return segments


def _koharu_outline(profile: Optional[BubbleProfile], width: float, height: float,
                    vertical: bool) -> kg.Outline | QRectF:
    if profile is None:
        return QRectF(0., 0., width, height)
    return kg.Outline.from_path(bubble_path(profile.shape.nodes), vertical=vertical,
                                scale_x=width, scale_y=height)


@dataclass
class KoharuPlan:
    """A settled Koharu placement in layout content coordinates."""

    slots: list[QRectF]
    breaks: list[int]
    axis: float
    font_px: float
    width: float
    height: float
    vertical: bool
    margin: float
    pitch: float
    text: str
    overflowed: bool = False


def _koharu_plan(placed: kg.Placed, segments: Sequence[Segment], *, vertical: bool,
                 align: Align, font_px: float, width: float, height: float,
                 margin: float, text: str) -> KoharuPlan:
    slots = kg.flow_slots(placed, segments, vertical, align)
    return KoharuPlan(
        slots=slots, breaks=placed.breaks, axis=0.0,
        font_px=float(font_px), width=float(width), height=float(height),
        vertical=vertical, margin=float(margin),
        pitch=float(placed.lines[0].pitch) if placed.lines else 0.0,
        text=text,
        overflowed=bool(placed.overflowed),
    )


def _koharu_override_valid(plan: Optional[KoharuPlan], layout: 'SceneTextLayout',
                           vertical: bool) -> bool:
    if plan is None or plan.vertical != vertical:
        return False
    if abs(plan.width - layout.available_width) > 0.05:
        return False
    if abs(plan.height - layout.available_height) > 0.05:
        return False
    current = layout.max_font_size(to_px=True)
    if abs(plan.font_px - current) > 1e-6:
        return False
    if plan.text != layout.document().toPlainText():
        return False
    return abs(plan.margin - layout.koharu_margin()) <= 1e-6


def koharu_flow_plan(layout: SceneTextLayout, vertical: bool) -> Optional[KoharuPlan]:
    """Settle the current document at its saved font size with Koharu geometry."""
    if not layout.koharu_active:
        return None
    override = layout.koharu_plan_override
    if _koharu_override_valid(override, layout, vertical):
        return override
    margin = layout.koharu_margin()
    width = float(layout.available_width)
    height = float(layout.available_height)
    if width <= 0.0 or height <= 0.0:
        return None
    document = layout.document()
    align = _koharu_alignment(layout.fontformat, vertical)
    segments = measure_document_segments(document, vertical)
    try:
        outline = _koharu_outline(None if layout.koharu_box else layout.flow_profile, width, height, vertical)
        style = dict(vertical=vertical, align=align, anchor=Anchor.CENTER,
                     line_height=float(layout.line_spacing))
        placed = kg.place(segments, outline, 1., inset=float(margin), **style)
        if placed.overflowed and not layout.koharu_box:
            # PathFit::None also gets the half-inset trial at its floor.
            placed = kg.place(segments, outline, 1., inset=float(margin) / 2., **style)
    except (ArithmeticError, ValueError) as error:
        LOGGER.debug('Koharu flow geometry failed: %s', error)
        return None
    if not placed.lines:
        return None
    return _koharu_plan(
        placed, segments, vertical=vertical, align=align,
        font_px=layout.max_font_size(to_px=True), width=width, height=height,
        margin=float(margin), text=document.toPlainText(),
    )


def _verify_koharu_fit(item: 'TextBlkItem', rect: QRectF, sizes: 'DocumentFontSizes',
                       profile: Optional[BubbleProfile], margin_ratio: float,
                       *, target_px: float, original: float,
                       allow_overflow: bool) -> Optional[tuple[float, float, KoharuPlan]]:
    """Lay the planned slots out with Qt; reject when real shaping disagrees."""
    from .bubble_layout import _ink_fits

    source = item.layout
    doc = item.document().clone()
    try:
        doc.setUndoRedoEnabled(False)
        padding = source.effectPadding()
        doc.setDocumentMargin(padding)
        layout = type(source)(doc, item.fontformat)
        layout.relayout_on_changed = False
        layout.flow_profile = profile
        layout.koharu_box = profile is None
        layout.flow_margin = margin_ratio
        device = source.paintDevice()
        layout.setPaintDevice(device)
        doc.setDocumentLayout(layout)
        cursor = QTextCursor(doc)
        layout.setMaxSize(rect.width() + 2 * padding, rect.height() + 2 * padding, False)
        # Round the absolute target before scaling runs. Multiplying a
        # ratio back by the old size can flip a half-centipoint tie on refit.
        target_px = pt2px(max(.01, round(px2pt(target_px), 2)))
        sizes.apply(cursor, target_px / original)
        layout.reLayoutEverything()
        plan = layout.koharu_plan
        if plan is None or layout.flow_actual_ends != plan.breaks:
            return None
        if plan.overflowed and not allow_overflow:
            return None
        if not plan.overflowed and not _ink_fits(layout, rect):
            return None
        return target_px, float(layout.max_font_size(to_px=True)), plan
    finally:
        doc.deleteLater()


def _koharu_line_occupancy(placed: kg.Placed, vertical: bool) -> float:
    across = placed.frame.width() if vertical else placed.frame.height()
    if not placed.lines or across <= 0.0:
        return 0.0
    top = min(line.top for line in placed.lines)
    bottom = max(line.top + line.pitch for line in placed.lines)
    return max(0.0, bottom - top) / across


@dataclass(frozen=True)
class _KoharuMeasure:
    drawn: float
    placed: kg.Placed
    occupancy: float
    segments: Sequence[Segment]


def _measure(item: TextBlkItem, rect: QRectF, profile: Optional[BubbleProfile],
             set_px: float, margin: float, cache: dict, fit_mode: str = 'best') -> Optional[_KoharuMeasure]:
    """Reuse shaping and room geometry for the lifetime of a single page pass.

    >>> callable(_measure)
    True
    """
    if rect.isEmpty() or set_px <= 0.:
        return None
    vertical = item.fontformat.vertical
    room_key = (profile, rect.width(), rect.height(), vertical)
    key = (item, room_key, set_px, margin, fit_mode)
    if key in cache:
        return cache[key]
    try:
        if item not in cache:
            cache[item] = measure_document_segments(item.document(), vertical)
        original = item.layout.max_font_size(to_px=True)
        if not cache[item] or original <= 0.:
            return None
        scale_key = (item, set_px)
        if scale_key not in cache:
            ratio = set_px / original
            cache[scale_key] = cache[item] if ratio == 1. else [
                replace(seg, size=seg.size * ratio, advance=seg.advance * ratio,
                        trailing=seg.trailing * ratio, opening_space=seg.opening_space * ratio)
                for seg in cache[item]
            ]
        segments = cache[scale_key]
        if room_key not in cache:
            cache[room_key] = _koharu_outline(*room_key)
        _, placed = kg.fit_segments(
            segments, cache[room_key], vertical=vertical, align=_koharu_alignment(item.fontformat, vertical),
            anchor=Anchor.CENTER, inset=margin, line_height=item.fontformat.line_spacing, fit_mode=fit_mode,
        )
        result = _KoharuMeasure(set_px * placed.scale, placed,
                                _koharu_line_occupancy(placed, vertical), segments)
    except (ArithmeticError, ValueError) as error:
        LOGGER.warning('Koharu measurement failed for block %s: %s', item.idx, error)
        result = None
    cache[key] = result
    return result


def _koharu_maximum_size(fit: TextFit, state: _KoharuPolicyState,
                         measured: _KoharuMeasure) -> Optional[tuple[float, float, KoharuPlan]]:
    """Verify the solver's answer at the actual Qt point size."""
    from .layout import DocumentFontSizes

    item = fit.item
    if fit.sizes is None:
        fit.sizes = DocumentFontSizes(item.document())
    placed, target_px = measured.placed, measured.drawn
    if not placed.lines:
        return None
    try:
        # Qt rounds authored sizes to hundredths of a point. Verify the
        # canonical placement once there, then search only the gap between
        # a verified lower bound and the solver's upper bound when necessary.
        def verify(px: float) -> Optional[tuple[float, float, KoharuPlan]]:
            return _verify_koharu_fit(
                item, fit.rect, fit.sizes, None if fit.box else fit.profile, state.margin, target_px=px,
                original=fit.original, allow_overflow=placed.overflowed,
            )

        candidate = verify(target_px)
        if state.fit_mode == 'none' or placed.overflowed:
            return candidate
        # Rounding up can add a column without overflowing. Prefer the
        # adjacent smaller size only when it restores the solver's breaks.
        if candidate is not None:
            _, rounded_px, plan = candidate
            if rounded_px <= target_px or plan.breaks == placed.breaks:
                return candidate
        high = target_px
        low = pt2px(round(px2pt(high), 2) - .01)
        if low <= 0:
            return candidate
        lower = verify(low)
        if lower is not None and (candidate is None or lower[2].breaks == placed.breaks):
            return lower
        if candidate is not None:
            return candidate
        # A Qt font substitution or DPI change can break at a different
        # word even at half size. Find a valid interval from the top down.
        for step in range(1, 9):
            low = target_px * (1. - step / 10.)
            best = verify(low)
            if best is not None:
                break
            high = low
        else:
            return None
        for _ in range(10):
            if high - low < pt2px(.01):
                break
            middle = (low + high) * .5
            candidate = verify(middle)
            if candidate is None:
                high = middle
            else:
                low, best = middle, candidate
        return best
    except Exception as error:
        LOGGER.warning('Koharu layout could not measure text block %s: %s', item.idx, error)
        return None


@dataclass
class _KoharuPolicyState:
    """Native Koharu's frame state after reach, lift, roomier or together."""

    set_px: float
    margin: float
    fit_mode: str = 'best'
    held: Optional[float] = None


def _valid_size(value: object) -> bool:
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) > 0.0)


def _reach_fixed(fit: TextFit, set_px: float, margins: Sequence[float],
                 cache: dict) -> Optional[_KoharuPolicyState]:
    """Try the widest room first, then the first inset that holds the set size."""
    most = margins[-1]
    widest = _measure(fit.item, fit.rect, fit.profile, set_px, most, cache=cache)
    if widest is None:
        return None
    held = widest.drawn
    if held >= 0.999 * set_px:
        for margin in margins:
            measured = _measure(fit.item, fit.rect, fit.profile, set_px, margin, cache=cache)
            if measured is not None and measured.drawn >= 0.999 * set_px:
                return _KoharuPolicyState(set_px=set_px, margin=margin)
    if held < kg.NEAR * set_px:
        return _KoharuPolicyState(set_px, most, 'none', held)
    return _KoharuPolicyState(set_px, most)


def _empty_fixed(fit: TextFit, set_px: float, margin: float, fit_mode: str,
                 cache: dict) -> Optional[bool]:
    measured = _measure(
        fit.item, fit.rect, fit.profile, set_px, margin, fit_mode=fit_mode, cache=cache,
    )
    if measured is None or not measured.placed.lines:
        return None
    return measured.occupancy < kg.EMPTY


def _lift_state(fit: TextFit, page: _KoharuPolicyState, page_size: float,
                margins: Sequence[float], cache: dict) -> _KoharuPolicyState:
    """Port ``size::lift``, including Koharu's past-border fallback."""
    source = koharu_source_size(fit.item.blk)
    if source <= page_size:
        return page
    if not _empty_fixed(fit, page_size, page.margin, page.fit_mode, cache):
        return page
    own = _reach_fixed(fit, source, margins, cache)
    if own is None:
        return page
    if own.held is None:
        return own
    edge = min(own.margin, kg.EDGE)
    fills = _measure(fit.item, fit.rect, fit.profile, source, edge, cache)
    if fills is None:
        return page
    if fills.drawn >= page_size:
        frame = _KoharuPolicyState(source, edge)
        start = fills.drawn
    else:
        frame, start = page, page_size
    if start >= 0.999 * source:
        return frame
    if not _empty_fixed(fit, start, frame.margin, 'none', cache):
        return frame
    grown = source
    if _empty_fixed(fit, source, frame.margin, 'none', cache) is False:
        low, high = start, source
        for _ in range(8):
            middle = (low + high) * 0.5
            if _empty_fixed(fit, middle, frame.margin, 'none', cache) is True:
                low = middle
            else:
                high = middle
        grown = high
    return _KoharuPolicyState(grown, frame.margin, 'none', frame.held or start)


def _roomier_state(fit: TextFit, state: _KoharuPolicyState, page_size: float,
                   margins: Sequence[float], cache: dict) -> _KoharuPolicyState:
    """Port ``size::roomier`` from the frame and size reach selected."""
    if (state.held is not None or state.fit_mode != 'best'
            or state.set_px > page_size + 1e-9):
        return state
    threshold = kg.ROOMY * state.set_px
    for margin in margins:
        if margin > state.margin:
            continue
        measured = _measure(
            fit.item, fit.rect, fit.profile, state.set_px, margin, fit_mode='best', cache=cache,
        )
        if measured is None:
            break
        state.margin = margin
        if measured.drawn >= threshold:
            break
    return state


def _finalize_fit(fit: TextFit, state: _KoharuPolicyState, measured: _KoharuMeasure) -> None:
    result = _koharu_maximum_size(fit, state, measured)
    if result is not None:
        # A failed shared-room cap keeps the already verified individual fit.
        fit.target, fit.fitted, fit.plan = result
        fit.margin_ratio = state.margin


def _page_transform(rect: QRectF, angle: float) -> QTransform:
    center = rect.center()
    return (QTransform().translate(center.x(), center.y()).rotate(angle)
            .translate(-rect.width() / 2., -rect.height() / 2.))


def _line_boxes(fit: TextFit, measure: _KoharuMeasure) -> list[QRectF]:
    """Place the actual line lengths on the page, including outline clearance."""
    vertical = fit.item.fontformat.vertical
    align = _koharu_alignment(fit.item.fontformat, vertical)
    transform = _page_transform(fit.rect, fit.item.blk.angle)
    air = measure.drawn / 8.
    boxes = []
    for line in measure.placed.lines:
        box = kg.line_box(line, measure.segments, measure.placed.scale, vertical, align)
        boxes.append(transform.mapRect(box.adjusted(-air, -air, air, air)))
    return boxes


def _widest_box(own: QRectF, sheet: QRectF, line: float,
                obstacles: Sequence[tuple[QRectF, bool]]) -> QRectF:
    """Grow along the lines first, then across, sharing gaps with other free boxes.

    >>> _widest_box(QRectF(50, 20, 20, 80), QRectF(0, 0, 200, 200), 20, []).width()
    50.0
    """
    gap = line / 4.
    bounds = sheet.adjusted(gap, gap, -gap, -gap)
    room = QRectF(own)
    short, long = sorted((own.width(), own.height()))
    width = max(own.width(), min(2.5 * short, long))
    height = max(own.height(), 3. * line)
    for horizontal, extent in ((True, width), (False, height)):
        if horizontal:
            start, end = own.left(), own.right()
            low, high = bounds.left(), bounds.right()
        else:
            start, end = own.top(), own.bottom()
            low, high = bounds.top(), bounds.bottom()
        middle = (start + end) / 2.
        for rect, grows in obstacles:
            if horizontal:
                if rect.bottom() <= room.top() or rect.top() >= room.bottom():
                    continue
                left, right = rect.left(), rect.right()
            else:
                if rect.right() <= room.left() or rect.left() >= room.right():
                    continue
                left, right = rect.top(), rect.bottom()
            if right <= middle:
                low = max(low, (right + start) / 2. if grows else right + gap)
            elif left >= middle:
                high = min(high, (left + end) / 2. if grows else left - gap)
        low, high = min(low, start), max(high, end)
        first = max(low, min(middle - extent / 2., high - extent))
        last = min(first + extent, high)
        if horizontal:
            room.setLeft(min(first, start))
            room.setRight(max(last, end))
        else:
            room.setTop(min(first, start))
            room.setBottom(max(last, end))
    return room


def _box_rooms(own: QRectF, widest: QRectF) -> Iterator[QRectF]:
    """Koharu's 16 horizontal and four vertical steps, skipping equal frames."""
    vertical = range(5) if widest.height() > own.height() else (0,)
    horizontal = range(17) if widest.width() > own.width() else (0,)
    for row in vertical:
        y = own.y() + (widest.y() - own.y()) * row / 4.
        height = own.height() + (widest.height() - own.height()) * row / 4.
        for col in horizontal:
            x = own.x() + (widest.x() - own.x()) * col / 16.
            width = own.width() + (widest.width() - own.width()) * col / 16.
            yield QRectF(x, y, width, height)


def _reach_box(fit: TextFit, widest: QRectF, size: float, cache: dict) -> None:
    """Keep the first room that holds the set size, or the widest available."""
    own = fit.rect
    if own == widest:
        return
    maximum = _measure(fit.item, widest, None, size, 0., cache)
    if maximum is None:
        return
    chosen = widest
    if maximum.drawn >= .999 * size:
        # Reuse the set-size runs. These trial frames are visited only once.
        style = fit.item.fontformat
        align = _koharu_alignment(style, style.vertical)
        for room in _box_rooms(own, widest):
            frame = QRectF(0., 0., room.width(), room.height())
            placed = kg.place(maximum.segments, frame, 1., vertical=style.vertical, align=align,
                              anchor=Anchor.CENTER, inset=0., line_height=style.line_spacing)
            if not placed.overflowed:
                chosen = room
                break
    if chosen != own:
        fit.source_rect = list(own.getRect())
        fit.rect = chosen


def _area(rect: QRectF) -> float:
    return rect.width() * rect.height()


def _page_obstacles(items: Sequence[TextBlkItem]) -> tuple[dict[TextBlkItem, QRectF], dict[TextBlkItem, QPainterPath]]:
    sources = {}
    walls = {}
    for item in items:
        block = item.blk
        points = block.lines_array()
        if points.size and points.ndim == 3 and points.shape[-1] == 2:
            xy = points.reshape(-1, 2)
            x, y = xy.min(axis=0)
            right, bottom = xy.max(axis=0)
            sources[item] = QRectF(x, y, right - x, bottom - y)
        elif block.bubble_shape is None:
            frame = block.koharu_source_rect or block._bounding_rect
            if frame:
                sources[item] = QRectF(*frame)
            else:
                sources[item] = item.absBoundingRect(qrect=True)
        shape = block.koharu_initial_shape or block.bubble_shape
        if shape is not None:
            rect = QRectF(*shape.frame)
            path = bubble_path(shape.nodes, QRectF(0., 0., rect.width(), rect.height()))
            walls[item] = _page_transform(rect, block.angle).map(path)
    return sources, walls


def _clear_page(states: dict[TextFit, _KoharuPolicyState], measures: dict[TextFit, _KoharuMeasure],
                fixed: Sequence[TextBlkItem], page_size: float, sheet: Optional[QRectF], cache: dict,
                sources: dict[TextBlkItem, QRectF], walls: dict[TextBlkItem, QPainterPath]) -> None:
    """Place sound effects first, then free text, then held/lifted dialogue.

    >>> _clear_page({}, {}, [], 24., None, {}, {}, {})
    """
    movable = [fit for fit, state in states.items()
               if fit.box or state.held is not None or state.set_px > page_size]
    if not movable:
        return
    current = {fit.item: _line_boxes(fit, measure) for fit, measure in measures.items()}
    sounds = {fit.item for fit in states if fit.sound}
    fixed_boxes = []
    for item in fixed:
        if item.document().isEmpty():
            continue
        ink = item.geometry_controller.layout_ink_bounds()
        if not ink.isEmpty():
            fixed_boxes.append(item.mapRectToScene(ink))
        else:
            # Native horizontal layout has per-line extents only.
            block = item.document().firstBlock()
            while block.isValid():
                layout = block.layout()
                for index in range(layout.lineCount()):
                    line = layout.lineAt(index)
                    fixed_boxes.append(item.mapRectToScene(line.naturalTextRect()))
                block = block.next()
        annotations = item.layout.annotation_ink_bounds()
        if not annotations.isEmpty():
            fixed_boxes.append(item.mapRectToScene(annotations))

    def priority(fit: TextFit) -> tuple[int, float]:
        rank = 0 if fit.sound else 1 if fit.box else 2
        return rank, -sum(map(_area, current[fit.item]))

    for fit in sorted(movable, key=priority):
        item = fit.item
        state = states[fit]
        group = item.blk.bubble_group
        others = [box for other, boxes in current.items() if other is not item and other not in sounds for box in boxes]
        others.extend(fixed_boxes)
        others.extend(box for other, box in sources.items() if other is not item)
        sound_boxes = [box for other in sounds if other is not item for box in current[other]]
        barriers = [] if fit.box else [path for other, path in walls.items() if other is not item
                                       and (group is None or other.blk.bubble_group != group)]
        legacy = fit.reference_px is not None or (item.blk.koharu_base_px is not None
                                                 and not _valid_size(item.blk._source_font_size))

        def clear(measure: _KoharuMeasure, boxes: Sequence[QRectF]) -> bool:
            if legacy and measure.placed.overflowed:
                return False
            return all((sheet is None or sheet.contains(box))
                       and not any(box.intersects(other) for other in others)
                       and not any(box.intersects(other) for other in sound_boxes)
                       and not any(wall.intersects(box) for wall in barriers) for box in boxes)

        if clear(measures[fit], current[item]):
            continue
        if fit.box:
            high = measures[fit].drawn
            floor, mode = high / 2., 'shrink'
        else:
            high = min(state.set_px, measures[fit].drawn)
            floor = state.held if state.held is not None else page_size
            mode = 'none'

        def trial(px: float) -> Optional[_KoharuMeasure]:
            return _measure(item, fit.rect, None if fit.box else fit.profile, px, state.margin, cache, mode)

        smallest = trial(floor)
        if smallest is None:
            continue
        boxes = _line_boxes(fit, smallest)
        fits_floor = clear(smallest, boxes)
        if fit.sound and not fits_floor:
            sound_boxes = []
            fits_floor = clear(smallest, boxes)
        low = floor
        if fits_floor:
            for _ in range(8):
                middle = (low + high) / 2.
                candidate = trial(middle)
                if candidate is not None and clear(candidate, _line_boxes(fit, candidate)):
                    low = middle
                else:
                    high = middle
        elif fit.sound:
            # Unavoidable overlap: minimize covered dialogue, keeping the
            # original size on ties, as in placement/size.rs.
            def covered(lines: Sequence[QRectF]) -> float:
                return sum(_area(box.intersected(other)) for box in lines for other in others)

            least = covered(current[item])
            low = high
            for step in range(9):
                px = floor + (high - floor) * step / 8.
                candidate = trial(px)
                if candidate is not None:
                    overlap = covered(_line_boxes(fit, candidate))
                    if overlap < least:
                        least, low = overlap, px
            if low == high:
                continue
        elif fit.box:
            continue
        if not fit.box and low <= 1.01 * floor:
            low, mode = floor, 'best'
        measure = trial(low)
        if measure is not None:
            states[fit] = _KoharuPolicyState(low, state.margin, mode)
            measures[fit] = measure
            current[item] = _line_boxes(fit, measure)


def adapt_koharu_fits(
    candidates: Sequence[TextFit], *,
    page_items: Optional[Sequence[TextBlkItem]] = None,
    sheet: Optional[QRectF] = None,
) -> None:
    """Measure page dialogue, then settle the requested translations together.

    >>> adapt_koharu_fits([])
    """
    requested = {fit.item: fit for fit in candidates if fit.koharu and fit.auto_size and not fit.rect.isEmpty()}
    if not requested:
        return
    items = list(dict.fromkeys([*(page_items or ()), *requested]))
    margins = koharu_margins()
    sources, walls = _page_obstacles(items)
    # Unselected dialogue contributes to the median in its initial room.
    # Only its existing ink may obstruct the requested translations.
    balloons = []
    free = []
    sizes = []
    groups: dict[str, list[TextBlkItem]] = {}
    for item in items:
        block = item.blk
        if block.label not in KOHARU_ROLE_TEXT_LABELS:
            continue
        if _valid_size(block._source_font_size):
            sizes.append(block._source_font_size)
        if block.bubble_group and block.bubble_shape is not None:
            groups.setdefault(block.bubble_group, []).append(item)
        if block.bubble_shape is None and not koharu_box(block):
            continue
        if item not in requested and not koharu_eligible(item.document()):
            continue
        if block.bubble_shape is not None:
            balloons.append(item)
        else:
            free.append(item)
    if not sizes:
        # Keep old projects' first-run size stable inside the undo boundary.
        for item in balloons + free:
            stored = item.blk.koharu_base_px
            if stored is None:
                stored = item.layout.max_font_size(to_px=True)
                if item in requested:
                    requested[item].reference_px = stored
            if stored > 0:
                sizes.append(stored)
    source = median_high(sizes) if sizes else None
    dialogue = balloons or free
    widest = {}
    boxes = [item for item, fit in requested.items() if fit.box]
    if not balloons:
        boxes.extend(item for item in free if item not in requested)
    for item in boxes:
        if item in requested:
            own = requested[item].rect
        else:
            own = QRectF(*(item.blk.koharu_source_rect or item.blk.bounding_rect()))
        if sheet is None or item.fontformat.vertical or item.blk.bubble_shape is not None:
            widest[item] = own
            continue
        obstacles = [(rect, other.blk.bubble_shape is None) for other, rect in sources.items() if other is not item]
        obstacles.extend((wall.boundingRect(), False) for wall in walls.values())
        obstacles = [(rect, grows) for rect, grows in obstacles
                     if grows or _area(rect.intersected(own)) < .5 * _area(own)]
        bounds = sheet
        if item.blk.koharu_panel_rect:
            panel = sheet.intersected(QRectF(*item.blk.koharu_panel_rect))
            if _area(panel.intersected(own)) > .8 * _area(own):
                bounds = panel
        widest[item] = _widest_box(own, bounds, source or min(own.width(), own.height()), obstacles)

    cache = {}
    baseline = []
    for item in dialogue:
        if item in widest:
            rect, profile, margin = widest[item], None, 0.
        else:
            shape = item.blk.koharu_initial_shape or item.blk.bubble_shape
            rect, profile, margin = QRectF(*shape.frame), item.layout.profile_for_shape(shape), margins[0]
        measured = _measure(item, rect, profile, source or item.layout.max_font_size(to_px=True), margin, cache)
        if measured is not None and measured.drawn > 0:
            baseline.append(measured.drawn)
    page_size = median_high(baseline) if baseline else source
    for members in groups.values():
        if not page_size or len(members) < 2 or not any(item in requested for item in members):
            continue
        expanded = expand_shared_bubble_shapes(
            [item.blk.koharu_initial_shape or item.blk.bubble_shape for item in members], .5 * page_size,
        )
        for item, shape in zip(members, expanded):
            if item in requested:
                fit = requested[item]
                fit.profile = item.layout.profile_for_shape(shape)
                fit.rect = QRectF(*shape.frame)

    states: dict[TextFit, _KoharuPolicyState] = {}
    measures: dict[TextFit, _KoharuMeasure] = {}
    for item in items:
        fit = requested.get(item)
        if fit is None:
            continue
        if fit.box:
            # With no dialogue on the page, each sound keeps its own size.
            size = page_size
            if fit.sound:
                own_size = koharu_source_size(item.blk)
                if own_size:
                    size = min(own_size, page_size) if page_size else own_size
            if not size:
                size = item.blk.koharu_base_px or fit.original
                fit.reference_px = size
            _reach_box(fit, widest[item], size, cache)
            state = _KoharuPolicyState(size, 0.)
        else:
            if not page_size:
                continue
            state = _reach_fixed(fit, page_size, margins, cache)
            if state is None:
                continue
            state = _lift_state(fit, state, page_size, margins, cache)
            state = _roomier_state(fit, state, page_size, margins, cache)
        measure = _measure(item, fit.rect, None if fit.box else fit.profile, state.set_px,
                           state.margin, cache, state.fit_mode)
        if measure is not None:
            states[fit] = state
            measures[fit] = measure
    fixed = [item for item in items if requested.get(item) not in measures]
    _clear_page(states, measures, fixed, page_size or 0., sheet, cache, sources, walls)
    for fit, state in states.items():
        _finalize_fit(fit, state, measures[fit])
    _together(states, cache)


def koharu_source_size(block: TextBlock) -> float:
    """Measured source em, with the detector estimate for older projects."""
    size = block._source_font_size or block._detected_font_size
    return float(size) if _valid_size(size) else 0.


def _together(states: dict[TextFit, _KoharuPolicyState], cache: dict) -> None:
    """Compare all verified draws before limiting any member of a balloon."""
    groups: dict[str, list[tuple[TextFit, float]]] = {}
    for fit in states:
        group = fit.item.blk.bubble_group
        source = koharu_source_size(fit.item.blk)
        if not fit.box and group is not None and source > 0 and fit.fitted > 0:
            groups.setdefault(group, []).append((fit, source))
    for members in groups.values():
        if len(members) < 2:
            continue
        draws = {fit: fit.fitted for fit, _ in members}
        for fit, source in members:
            state = states[fit]
            if state.fit_mode != 'best':
                continue
            least = min(draws[other] for other, size in members
                        if min(source, size) >= kg.ALIKE * max(source, size))
            if draws[fit] <= 1.001 * least:
                continue
            smaller = _measure(fit.item, fit.rect, fit.profile, least, state.margin, fit_mode='shrink', cache=cache)
            if smaller is not None:
                replacement = _KoharuPolicyState(least, state.margin, 'shrink')
                _finalize_fit(fit, replacement, smaller)
