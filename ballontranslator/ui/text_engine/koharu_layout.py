"""Qt measurements and Koharu's page-level sizing policy.

The pure outline and line solver lives in :mod:`koharu_growth`. This module
connects it to BallonsTranslator's rich-text document and applies the policy
from Koharu's ``placement/size.rs``. It is imported only for blocks whose
contour can be represented exactly; the legacy BalloonsTranslator fitter stays
as the owner of the opt-out path.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from statistics import median_high
from typing import Optional, Sequence
import unicodedata

import numpy as np
from qtpy.QtCore import QRectF, QTextBoundaryFinder
from qtpy.QtGui import QTextCursor, QTextLayout, QTextOption, QTransform

from ballontranslator.utils.bubble_shape import bubble_path
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.fontformat import TextAlignment, pt2px
from ballontranslator.utils.logger import logger as LOGGER
from . import koharu_growth as kg
from .koharu_growth import Anchor, Align, Break, Segment

KOHARU_MARGINS = kg.MARGINS
KOHARU_ROOMY = kg.ROOMY
KOHARU_NEAR = kg.NEAR
KOHARU_ALIKE = kg.ALIKE


def koharu_margins(min_margin: Optional[float] = None) -> tuple[float, ...]:
    """Adaptive shrink stops ending at BT's configured bubble margin.

    Koharu's upstream default is 1.0, 0.875, 0.75 em.  Keeping 0.75 as the
    default reproduces that sequence exactly; other configured margins replace
    the final stop while retaining upstream stops above it.
    """
    endpoint = pcfg.bubble_margin_ratio if min_margin is None else min_margin
    try:
        endpoint = float(endpoint)
    except (TypeError, ValueError):
        endpoint = KOHARU_MARGINS[-1]
    if not math.isfinite(endpoint):
        endpoint = KOHARU_MARGINS[-1]
    endpoint = min(1.0, max(0.0, endpoint))
    stops = [KOHARU_MARGINS[0]]
    stops.extend(margin for margin in KOHARU_MARGINS[1:]
                 if margin > endpoint + 1e-6)
    if endpoint < KOHARU_MARGINS[0] - 1e-6:
        stops.append(endpoint)
    return tuple(stops)


# Qt's hinted layout in BT is measured from rich text that may have been
# resampled from a different size.  Keep a tenth-pixel / 0.2% guard inside
# size::reach's NEAR boundary so an approximation of 0.899 does not discard a
# Best fit that Koharu's own renderer measures just above 0.9.
KOHARU_NEAR_GUARD = .002


def _koharu_alignment(fontformat, vertical: bool) -> Align:
    value = fontformat.vertical_alignment if vertical else fontformat.alignment
    if value == TextAlignment.Center:
        return Align.CENTER
    if value == TextAlignment.Right:
        return Align.END
    return Align.START


def _koharu_eligible(layout: 'SceneTextLayout') -> bool:
    """Whether Koharu's geometry layer can faithfully lay this layout out.

    Ruby, emphasis marks, Tate-chu-yoko and bidi already have native BT layout
    paths with their own pitch and direction rules; keep them on the legacy
    flow planner instead of approximating them here.
    """
    from .annotations import AnnotationProperty, emphasis_values

    if layout.flow_profile is None:
        return False
    document = layout.document()
    text = document.toPlainText()
    if not text.strip():
        return False
    if any(unicodedata.bidirectional(ch) in ('R', 'AL', 'AN') for ch in text):
        return False
    formats = [fmt for block in layout.block_qcharfmt_lst for fmt in block]
    if any(fmt.hasProperty(AnnotationProperty.RUBY_TEXT) for fmt in formats):
        return False
    if any(emphasis_values(fmt)[0] != 'none' for fmt in formats):
        return False
    if any(fmt.property(AnnotationProperty.TEXT_COMBINE_UPRIGHT) == 'all' for fmt in formats):
        return False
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


def _format_at(fragments, position: int, default):
    for start, end, fmt in fragments:
        if start <= position < end:
            return fmt
    return fragments[-1][2] if fragments else default


def _format_px(fmt) -> float:
    from .layout import font_point_size

    return float(pt2px(font_point_size(fmt.font())))


def _shape_block_line(block):
    """Shape one block without wrapping so cursor positions measure its pieces."""
    text = block.text()
    shaped = QTextLayout(text, block.charFormat().font())
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.NoWrap)
    shaped.setTextOption(option)
    ranges = []
    it = block.begin()
    while not it.atEnd():
        fragment = it.fragment()
        item = QTextLayout.FormatRange()
        item.start = fragment.position() - block.position()
        item.length = fragment.length()
        item.format = fragment.charFormat()
        ranges.append(item)
        it += 1
    if ranges:
        shaped.setFormats(ranges)
    shaped.beginLayout()
    line = shaped.createLine()
    if line.isValid():
        line.setLineWidth(1e9)
    shaped.endLayout()
    return shaped, line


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


def _rotates_in_vertical(char: str, standard_roman: bool = True) -> bool:
    """Whether BT's vertical layout rotates this character."""
    if not char or char.isspace():
        return False
    from .vertical_layout import (
        PUNSET_HALF, PUNSET_STANDARD_VERTICAL_ROMAN, PUNSET_VERNEEDROTATE,
    )
    if standard_roman:
        return char in PUNSET_STANDARD_VERTICAL_ROMAN
    if char in PUNSET_VERNEEDROTATE:
        return True
    if char in PUNSET_HALF or unicodedata.east_asian_width(char) in ('F', 'W'):
        return False
    return unicodedata.name(char, '').startswith(('LATIN ', 'ROMAN NUMERAL '))


def _segment_after(block_number: int, last_block: int, end: int, total: int) -> Break:
    if end < total:
        return Break.NORMAL
    return Break.END if block_number == last_block else Break.MANDATORY


def measure_document_segments(document, vertical: bool,
                              letter_spacing: float = 1.0,
                              standard_roman: bool = True) -> list[Segment]:
    """Measure a QTextDocument as Koharu segments at its current font sizes.

    Horizontal text uses Qt's line-break opportunities and shaped advances;
    spaces stay attached to the preceding segment as hanging trailing width.
    Vertical text uses one upright cell per grapheme and groups rotated Latin
    runs into a word, matching BT's vertical shaping closely enough for fit.
    """
    from .layout import CharFontFormat
    from .rendering.indexing import _grapheme_ranges, _utf16_char_at, _utf16_length, _utf16_slice

    segments: list[Segment] = []
    last_block = document.blockCount() - 1
    block = document.firstBlock()
    while block.isValid():
        text = block.text()
        fragments = _block_fragments(block)
        total = _utf16_length(text)
        block_number = block.blockNumber()
        default_fmt = block.charFormat()

        def size_at(first: int, last: int) -> float:
            sizes = [_format_px(fmt) for start, end, fmt in fragments
                     if start < last and end > first]
            return max(sizes) if sizes else _format_px(default_fmt)

        if total == 0:
            segments.append(Segment(
                end=block.position(), advance=0.0, trailing=0.0,
                after=Break.END if block_number == last_block else Break.MANDATORY,
                size=size_at(0, 0),
            ))
            block = block.next()
            continue

        shaped, line = _shape_block_line(block)
        if not vertical:
            finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Line, text)
            boundaries = {0, total}
            while True:
                boundary = finder.toNextBoundary()
                if boundary < 0:
                    break
                if 0 < boundary < total:
                    boundaries.add(boundary)
            ordered = sorted(boundaries)
            for first, last in zip(ordered, ordered[1:]):
                if last <= first:
                    continue
                advance = _line_advance(line, first, last)
                piece = _utf16_slice(text, first, last - first)
                stripped = piece.rstrip()
                visible_length = _utf16_length(stripped)
                visible_end = first + visible_length
                trailing_advance = (_line_advance(line, first, visible_end)
                                    if visible_end > first else 0.0)
                trailing = max(advance - trailing_advance, 0.0)
                last_char = (_utf16_char_at(text, visible_end - 1)
                             if visible_end > first else '')
                segments.append(Segment(
                    end=block.position() + last,
                    advance=advance,
                    trailing=trailing,
                    after=_segment_after(block_number, last_block, last, total),
                    punctuation=bool(last_char) and unicodedata.category(last_char).startswith('P'),
                    size=size_at(first, last),
                ))
        else:
            ranges = _grapheme_ranges(text)
            index = 0
            while index < len(ranges):
                first, last = ranges[index]
                char = _utf16_char_at(text, first)
                fmt = _format_at(fragments, first, default_fmt)
                cfmt = CharFontFormat(fmt, letter_spacing)
                if not char or char.isspace():
                    advance = max(float(cfmt.space_width), 0.0)
                    segments.append(Segment(
                        end=block.position() + last,
                        advance=advance,
                        trailing=advance,
                        after=_segment_after(block_number, last_block, last, total),
                        size=size_at(first, last),
                        cross=float(cfmt.tbr.width()),
                    ))
                    index += 1
                    continue
                if _rotates_in_vertical(char, standard_roman):
                    # BT lays rotated characters out one grapheme cell at a
                    # time and adds the semantic letter spacing to each
                    # vertical advance. Grouping a run such as "??" by its
                    # horizontal shaped width under-measured the column and
                    # made the live vertical layout split it into an extra
                    # column.
                    spacing_advance = float(cfmt.tbr.height()) * (float(cfmt.letter_spacing) - 1.0)
                    name = unicodedata.name(char, '')
                    if (char.isalpha() and unicodedata.east_asian_width(char) not in ('F', 'W')
                            and name.startswith(('LATIN ', 'ROMAN NUMERAL '))):
                        br = cfmt.punc_rect(char)[1]
                        cw2 = cfmt.punc_rect(char + char)[1].width()
                        cell = br.width() - (br.width() * 2.0 - cw2)
                    else:
                        cell = _line_advance(line, first, last)
                    advance = max(cell + spacing_advance, 0.5)
                    segments.append(Segment(
                        end=block.position() + last,
                        advance=advance,
                        trailing=0.0,
                        after=_segment_after(block_number, last_block, last, total),
                        punctuation=unicodedata.category(char).startswith('P'),
                        size=size_at(first, last),
                        cross=float(cfmt.tbr.width()),
                    ))
                    index += 1
                    continue
                height = float(cfmt.tbr.height())
                advance = max(height * float(cfmt.letter_spacing), 1.0)
                segments.append(Segment(
                    end=block.position() + last,
                    advance=advance,
                    trailing=0.0,
                    after=_segment_after(block_number, last_block, last, total),
                    punctuation=unicodedata.category(char).startswith('P'),
                    size=size_at(first, last),
                    cross=float(cfmt.tbr.width()),
                ))
                index += 1
        block = block.next()
    return segments


def _koharu_outline(profile: 'BubbleProfile', width: float, height: float,
                    vertical: bool) -> kg.Outline:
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
    # Share of the room used across the lines.  Koharu's lift step uses this
    # to recognise a short line stranded in a large balloon.
    occupancy: float = 1.0


def _koharu_plan(placed: kg.Placed, segments: Sequence[Segment], *, vertical: bool,
                 align: Align, font_px: float, width: float, height: float,
                 margin: float, text: str) -> KoharuPlan:
    slots = kg.flow_slots(placed, segments, vertical, align)
    across = placed.frame.width() if vertical else placed.frame.height()
    if placed.lines and across > 0.0:
        top = min(line.top for line in placed.lines)
        bottom = max(line.top + line.pitch for line in placed.lines)
        occupancy = max(0.0, bottom - top) / across
    else:
        occupancy = 0.0
    return KoharuPlan(
        slots=list(slots), breaks=list(placed.breaks), axis=0.0,
        font_px=float(font_px), width=float(width), height=float(height),
        vertical=vertical, margin=float(margin),
        pitch=float(placed.lines[0].pitch) if placed.lines else 0.0,
        text=text,
        overflowed=bool(placed.overflowed),
        occupancy=float(occupancy),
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
    if abs(plan.font_px - current) > max(0.25, current * 0.002):
        return False
    if plan.text != layout.document().toPlainText():
        return False
    margin = layout.flow_margin
    if margin is None or abs(plan.margin - float(margin)) > 1e-6:
        return False
    return True


def koharu_flow_plan(layout: 'SceneTextLayout', vertical: bool) -> Optional[KoharuPlan]:
    """Settle the current document at its saved font size with Koharu geometry."""
    if not _koharu_eligible(layout):
        return None
    margin = layout.flow_margin
    if margin is None:
        margin = koharu_margins()[-1]
    width = float(layout.available_width)
    height = float(layout.available_height)
    if width <= 0.0 or height <= 0.0:
        return None
    document = layout.document()
    align = _koharu_alignment(layout.fontformat, vertical)
    segments = measure_document_segments(
        document, vertical, layout.letter_spacing,
        bool(getattr(layout.fontformat, 'standard_vertical_roman_alignment', True)),
    )
    outline = _koharu_outline(layout.flow_profile, width, height, vertical)
    try:
        placed = kg.place(
            segments, outline, 1.0, vertical=vertical, align=align,
            anchor=Anchor.CENTER, inset=float(margin),
            line_height=float(layout.line_spacing),
        )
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


def koharu_flow_plan_for(layout: 'SceneTextLayout', vertical: bool) -> Optional[KoharuPlan]:
    """Return the settled Koharu flow for this pass, when the mode applies."""
    if not pcfg.koharu_font_sizing_flag or layout.flow_margin is None:
        return None
    override = getattr(layout, 'koharu_plan_override', None)
    if _koharu_override_valid(override, layout, vertical):
        return override
    return koharu_flow_plan(layout, vertical)


def _verify_koharu_fit(item: 'TextBlkItem', rect: QRectF, sizes: 'DocumentFontSizes',
                       profile: 'BubbleProfile', margin_ratio: float,
                       placed: kg.Placed, segments: Sequence[Segment], *,
                       vertical: bool, align: Align, target_px: float,
                       original: float) -> Optional[tuple[float, float, KoharuPlan]]:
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
        layout.flow_margin = margin_ratio
        device = source.paintDevice()
        layout.setPaintDevice(device)
        doc.setDocumentLayout(layout)
        cursor = QTextCursor(doc)
        layout.setMaxSize(rect.width() + 2 * padding, rect.height() + 2 * padding, False)
        sizes.apply(cursor, target_px / original)
        plan = _koharu_plan(
            placed, segments, vertical=vertical, align=align, font_px=target_px,
            width=rect.width(), height=rect.height(), margin=margin_ratio,
            text=doc.toPlainText(),
        )
        layout.koharu_plan_override = plan
        layout.reLayoutEverything()
        if layout.flow_overflow and not plan.overflowed:
            return None
        if layout.flow_line != len(plan.breaks):
            return None
        # An overflowing Koharu plan deliberately draws through its room when
        # no readable size fits.  It still has to reproduce every planned line.
        if not plan.overflowed and not _ink_fits(layout, rect):
            return None
        actual = float(layout.max_font_size(to_px=True))
        plan.font_px = actual
        # Qt may round every rich-text run independently when the size is
        # applied.  Re-solve at those actual metrics and verify that canonical
        # plan too, so reopening the saved project reconstructs the same
        # breaks that the applied editor displayed.
        canonical = koharu_flow_plan(layout, vertical)
        if canonical is None or not canonical.slots:
            return None
        layout.koharu_plan_override = canonical
        layout.reLayoutEverything()
        if layout.flow_line != len(canonical.breaks):
            return None
        if layout.flow_overflow and not canonical.overflowed:
            return None
        if not canonical.overflowed and not _ink_fits(layout, rect):
            return None
        actual = float(layout.max_font_size(to_px=True))
        canonical.font_px = actual
        return float(target_px), actual, canonical
    finally:
        doc.deleteLater()


def _segments_at_px(document, vertical: bool, letter_spacing: float, ratio: float,
                      sizes=None, standard_roman: bool = True) -> list[Segment]:
    """Measure segments from a clone whose fonts are actually set at ratio.

    Qt hints glyph advances and cell heights at device pixels, so scaling
    metrics measured at another size drifts from the real layout by enough to
    flip a line or column near its room boundary. Cloning the document and
    applying the ratio gives the same shaped metrics BT will lay out with.
    """
    if abs(ratio - 1.0) <= 1e-9:
        return measure_document_segments(document, vertical, letter_spacing,
                                         standard_roman)
    from .layout import DocumentFontSizes
    clone = document.clone()
    try:
        clone.setUndoRedoEnabled(False)
        cursor = QTextCursor(clone)
        if sizes is None:
            sizes = DocumentFontSizes(document)
        sizes.apply(cursor, ratio)
        return measure_document_segments(clone, vertical, letter_spacing,
                                         standard_roman)
    finally:
        clone.deleteLater()


def _koharu_geometry(item: 'TextBlkItem', rect: QRectF, profile: 'BubbleProfile',
                     margin_ratio: float, base_px: Optional[float] = None,
                     page_measurement: bool = False):
    """Measure the document and path at ``base_px``; None when ineligible."""
    source = item.layout
    if page_measurement:
        # size::page draws every dialogue to compute the page median.  A block
        # whose annotations stay on BT's native renderer still occupies its
        # balloon in that census; dropping it changes the median population.
        if source.flow_profile is None:
            return None
    elif not _koharu_eligible(source):
        return None
    original = float(source.max_font_size(to_px=True))
    width = float(rect.width())
    height = float(rect.height())
    if original <= 0.0 or width <= 0.0 or height <= 0.0:
        return None
    set_px = float(base_px) if base_px is not None and base_px > 0.0 else original
    vertical = bool(item.fontformat.vertical)
    align = _koharu_alignment(item.fontformat, vertical)
    style = dict(
        vertical=vertical, align=align, anchor=Anchor.CENTER,
        inset=float(margin_ratio), line_height=float(item.fontformat.line_spacing),
    )
    standard_roman = bool(getattr(item.fontformat, 'standard_vertical_roman_alignment', True))
    segments = _segments_at_px(item.document(), vertical,
                               item.fontformat.letter_spacing, set_px / original,
                               standard_roman=standard_roman)
    if not segments:
        return None
    outline = _koharu_outline(profile, width, height, vertical)
    return original, set_px, vertical, align, style, segments, outline


def _koharu_drawn_at(item: 'TextBlkItem', rect: QRectF, profile: 'BubbleProfile',
                     margin_ratio: float, base_px: float) -> Optional[float]:
    """Koharu's drawn Best-fit size when the text is set at ``base_px``.

    size::page measures every dialogue text at the page's source size and
    takes the median of these drawn sizes; no Qt verification is needed.
    """
    try:
        geometry = _koharu_geometry(
            item, rect, profile, margin_ratio, base_px, page_measurement=True,
        )
        if geometry is None:
            return None
        _original, set_px, _vertical, _align, style, segments, outline = geometry
        _, placed = kg.fit_segments(segments, outline, **style)
        return float(set_px * placed.scale)
    except Exception as error:
        LOGGER.debug('Koharu page-size measurement failed for block %s: %s', item.idx, error)
        return None


def _koharu_occupancy_at(item: 'TextBlkItem', rect: QRectF,
                         profile: 'BubbleProfile', margin_ratio: float,
                         base_px: float) -> Optional[float]:
    """Share of the room used across the lines at exactly ``base_px``.

    This is the measurement behind Koharu ``size::empty``.  It deliberately
    uses ``place`` rather than growth or shrinking: the question is whether
    the text set at the page size strands a short line in a large balloon.
    """
    try:
        geometry = _koharu_geometry(item, rect, profile, margin_ratio, base_px)
        if geometry is None:
            return None
        _original, _set_px, vertical, align, style, segments, outline = geometry
        placed = kg.place(
            segments, outline, 1.0, vertical=vertical, align=align,
            anchor=Anchor.CENTER, inset=float(margin_ratio),
            line_height=style['line_height'],
        )
        across = placed.frame.width() if vertical else placed.frame.height()
        if not placed.lines or across <= 0.0:
            return None
        top = min(line.top for line in placed.lines)
        bottom = max(line.top + line.pitch for line in placed.lines)
        return max(0.0, bottom - top) / across
    except (ArithmeticError, ValueError) as error:
        LOGGER.debug('Koharu empty-room measurement failed for block %s: %s', item.idx, error)
        return None


def _koharu_maximum_size(item: 'TextBlkItem', rect: QRectF, sizes: 'DocumentFontSizes',
                         profile: 'BubbleProfile', margin_ratio: float,
                         cap: Optional[float] = None,
                         base_px: Optional[float] = None
                         ) -> Optional[tuple[float, float, KoharuPlan]]:
    """Fit a bubble text with Koharu's real InPath placement and growth rules.

    ``base_px`` is the set size the Best fit starts from: Koharu's page size
    after size::page/lift, rather than BT's configured translation font.
    """
    try:
        geometry = _koharu_geometry(item, rect, profile, margin_ratio, base_px)
        if geometry is None:
            return None
        original, set_px, vertical, align, style, segments, outline = geometry
        standard_roman = bool(getattr(item.fontformat, 'standard_vertical_roman_alignment', True))
        _, placed = kg.fit_segments(segments, outline, **style)
        target_px = set_px * placed.scale
        if cap is not None and target_px > cap + 1e-6:
            placed = kg.place(segments, outline, cap / set_px, **style)
            if placed.overflowed:
                return None
            target_px = float(cap)
        elif (cap is None and base_px is not None and base_px > 0.0
              and margin_ratio <= max(koharu_margins()[-1], kg.EDGE) + 1e-6
              and target_px < KOHARU_NEAR * set_px
              - max(0.1, set_px * KOHARU_NEAR_GUARD)):
            # size::reach tests the page size in the narrowest allowed room.
            # Below NEAR it abandons Best fit, leaves that frame PathFit::None
            # and keeps the set size, so the text overruns instead of shrinking.
            overflowing = kg.place(segments, outline, 1.0, **style)
            if overflowing.overflowed and overflowing.lines:
                placed = overflowing
                target_px = set_px
        elif cap is None and abs(target_px - set_px) <= max(0.5, set_px * 0.01):
            # Qt quantizes shaped advances to device pixels; grown Koharu
            # outlines can then gain a fraction of a pixel on every refit.
            # Keep a size that already fits when the solved change is tiny,
            # so repeated auto layout settles instead of ratcheting upward.
            current = kg.place(segments, outline, 1.0, **style)
            if not current.overflowed and current.lines:
                placed = current
                target_px = set_px
        if placed.overflowed and not placed.lines:
            return None
        # Settle the breaks once more with Qt's actual hinted metrics at the
        # target size.  The linear Koharu solver can disagree with hinted
        # advances or glyph ink at the boundary by a fraction of a pixel.  If
        # the real layout rejects that candidate, lower the *solved* target
        # until the same Koharu placement verifies; never hand the block back
        # to BallonsTranslator's unrelated geometric fitter.
        intended_overflow = bool(placed.overflowed)
        verified = None
        for _attempt in range(32):
            actual_segments = _segments_at_px(
                item.document(), vertical, item.fontformat.letter_spacing,
                target_px / original, sizes, standard_roman,
            )
            actual_placed = kg.place(actual_segments, outline, 1.0, **style)
            # Overflow is a deliberate Koharu outcome for text that no room
            # can hold at a readable size.  Keep its widest-band placement;
            # shrinking it to make a verification probe pass was the old
            # BallonsTranslator heuristic that this mode replaces.
            shape_ok = bool(actual_placed.lines) and (
                (intended_overflow and actual_placed.overflowed)
                or not actual_placed.overflowed
            )
            if shape_ok:
                candidate = _verify_koharu_fit(
                    item, rect, sizes, profile, margin_ratio,
                    actual_placed, actual_segments, vertical=vertical,
                    align=align, target_px=target_px, original=original,
                )
                if candidate is not None and (cap is None or candidate[1] <= cap + .05):
                    verified = candidate
                    break
            if intended_overflow:
                break
            target_px *= .99
        return verified
    except Exception as error:
        LOGGER.warning('Koharu layout could not measure text block %s: %s', item.idx, error)
        return None


def _lift(fits: Sequence[TextFit], page_size: float) -> None:
    """Port ``size::lift`` for a short dialogue stranded in a large bubble.

    When the original fills more of its balloon and the translation at page
    size occupies under half the room across its lines, refit from the source
    size near the border (0.125 em).  Keep the original page size when that
    cannot fill at least as much as the page.  Koharu treats the result as a
    lifted floor, so the roomier pass does not later push it past this draw.
    """
    for fit in fits:
        if not getattr(fit, 'koharu', False) or fit.plan is None:
            continue
        source = _source_size(fit.item.blk)
        if source <= page_size:
            continue
        occupation = _koharu_occupancy_at(
            fit.item, fit.rect, fit.profile, KOHARU_MARGINS[0], page_size,
        )
        if occupation is None or occupation >= kg.EMPTY:
            continue
        result = _koharu_maximum_size(
            fit.item, fit.rect, fit.sizes, fit.profile, kg.EDGE, base_px=source,
        )
        if result is None:
            continue
        target, fitted, plan = result
        if not fitted or fitted < page_size - .01:
            continue
        fit.target, fit.fitted, fit.plan = target, fitted, plan
        fit.base_px, fit.margin_ratio = float(source), float(kg.EDGE)
        fit.lifted = True


def adapt_koharu_fits(fits: Sequence[TextFit]) -> None:
    """Apply Koharu's page placement policy to a page or a selection.

    This is the ``placement/size.rs`` pipeline in page order: measure ``page``
    at source size, set each Best-fit text from it, narrow through the
    ``roomier`` margins until it draws 1.15 times the page, then bring alike
    parts of one shared balloon to their smallest common draw (``together``).
    BT's median cap and geometric-mean growth are never consulted.
    """
    dialogues = [
        fit for fit in fits
        if (fit.fitted or getattr(fit, 'koharu', False))
        and fit.item.blk.bubble_layout and fit.profile is not None
    ]
    bubbles = [fit for fit in dialogues if fit.fitted]
    if not bubbles:
        return
    margins = koharu_margins()
    for fit in bubbles:
        if fit.margin_ratio != margins[0]:
            fit.set_margin(margins[0])
        fit.persist_margin = True
    # size::page sets each dialogue text to the page's median source size
    # (when the detector measured one) before reading its Best-fit draw.
    sources = []
    for fit in dialogues:
        source = getattr(fit.item.blk, '_source_font_size', None)
        if (isinstance(source, Real) and not isinstance(source, bool)
                and math.isfinite(source) and source > 0):
            sources.append(float(source))
    page_source = median_high(sources) if sources else None
    koharu_fits = [fit for fit in dialogues
                   if hasattr(fit, 'measure_drawn_at') and hasattr(fit, 'set_base_size')]
    if koharu_fits:
        baseline = []
        for fit in dialogues:
            if fit in koharu_fits:
                stored = getattr(fit.item.blk, 'koharu_base_px', None)
                base = (page_source if page_source is not None
                        else float(stored) if isinstance(stored, Real) and stored > 0
                        else float(fit.original))
                drawn = fit.measure_drawn_at(base)
                if drawn and drawn > 0:
                    baseline.append(drawn)
            elif fit.fitted:
                baseline.append(fit.fitted)
        page_size = median_high(baseline) if baseline else None
    else:
        page_size = median_high(fit.fitted for fit in bubbles)
    if not page_size or page_size <= 0:
        return
    # Projects saved before source-ink measurement have no stable page em.
    # Remember the first-run reference separately so later Auto Layout passes
    # start from the same set size instead of feeding fitted output back in.
    if page_source is None:
        for fit in koharu_fits:
            block = fit.item.blk
            stored = getattr(block, 'koharu_base_px', None)
            if not isinstance(stored, Real) or isinstance(stored, bool) or stored <= 0:
                block.koharu_base_px = float(getattr(block, 'koharu_base_px', None)
                                              or fit.original)
    # Placement starts every text at the page size.  The configured translation
    # font is only a unit for BT's rich-text document; it is not a Koharu set
    # size and therefore never caps growth here.
    for fit in koharu_fits:
        fit.set_base_size(page_size)
    _lift(koharu_fits, page_size)
    threshold = page_size * KOHARU_ROOMY
    for fit in bubbles:
        if (not fit.fitted or getattr(fit, 'lifted', False)
                or getattr(fit, 'plan', None) is not None and fit.plan.overflowed
                or fit.fitted >= threshold - 1e-6):
            continue
        for margin in margins[1:]:
            fit.set_margin(margin)
            if (not fit.fitted or getattr(fit, 'plan', None) is not None and fit.plan.overflowed
                    or fit.fitted >= threshold - 1e-6):
                break

    _together(bubbles)


def _source_size(block) -> float:
    """Measured source em, or zero for projects that predate the detector."""
    source = getattr(block, '_source_font_size', None)
    if not isinstance(source, Real) or isinstance(source, bool):
        source = getattr(block, '_detected_font_size', None)
    if (not isinstance(source, Real) or isinstance(source, bool)
            or not math.isfinite(float(source)) or source <= 0.):
        return 0.
    return float(source)


def _together(fits: Sequence[TextFit]) -> None:
    """Koharu's ``together``: set comparable parts of a balloon alike.

    Sources within 15% form one group.  A member drawing more than 0.1%
    above the smallest draw stops growing and uses that common size.  Older
    projects without measured source sizes keep their group together, as the
    detector's shared contour is the only available association.
    """
    groups: dict[str, list[tuple[float, TextFit]]] = {}
    for fit in fits:
        block = fit.item.blk
        group = getattr(block, 'bubble_group', None)
        if group is not None and fit.fitted:
            groups.setdefault(group, []).append((_source_size(block), fit))
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda pair: pair[0], reverse=True)
        first = 0
        while first < len(members):
            last = first + 1
            while (last < len(members)
                   and members[last][0] >= KOHARU_ALIKE * members[first][0]):
                last += 1
            alike = [fit for _, fit in members[first:last]]
            if len(alike) > 1:
                cap = min(fit.fitted for fit in alike)
                # A gap in one member's valid sizes can lower the common
                # target.  Each retry strictly lowers a measured pixel size.
                while True:
                    previous = cap
                    for fit in alike:
                        # Koharu's together() only lowers Best-fit members. A
                        # PathFit::None member already keeps its overflowing size.
                        if getattr(fit, 'plan', None) is None or not fit.plan.overflowed:
                            fit.limit(cap)
                        cap = min(cap, fit.fitted)
                    if cap == previous:
                        break
            first = last
