"""Raster profiles and measured fitting for the existing Qt text layouts."""

from bisect import bisect_left, bisect_right
from copy import copy
from dataclasses import dataclass
from itertools import accumulate
import math
from numbers import Real
import re
from statistics import median, median_high
from typing import Optional, Sequence, TYPE_CHECKING
import unicodedata

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, QTextBoundaryFinder
from qtpy.QtGui import QFontMetricsF, QImage, QPainter, QTextCursor, QTextLayout, QTextOption, QTransform

from ballontranslator.utils.bubble_shape import BubbleShape, bubble_path
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.fontformat import TextAlignment, pt2px
from ballontranslator.utils.logger import logger as LOGGER
from . import koharu_growth as kg
from .koharu_growth import Anchor, Align, Break, Segment
from .rendering.glyph import glyph_geometry
from .rendering.indexing import _grapheme_ranges, _utf16_slice

if TYPE_CHECKING:
    from .item import TextBlkItem
    from .layout import DocumentFontSizes, SceneTextLayout


class BubbleProfile:
    """One bounded raster per path, retained only by the live document layout.

    Resizes and font searches reuse normalized scanline intervals. Taking the
    intersection across an ink band excludes tails, holes and narrow necks.

    >>> callable(BubbleProfile.band)
    True
    """

    def __init__(self, shape: BubbleShape) -> None:
        self.shape = shape
        path = bubble_path(shape.nodes)
        self.bounds = path.boundingRect().intersected(QRectF(0., 0., 1., 1.))
        # The raster is normalized and never exceeds 512 squared pixels,
        # independent of page resolution. Leave one sample of safety at edges.
        side = 512
        image = QImage(side, side, QImage.Format.Format_Grayscale8)
        image.fill(0)
        painter = QPainter(image)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(Qt.GlobalColor.white)
        painter.scale(side, side)
        painter.drawPath(path)
        painter.end()
        bits = image.constBits()
        if hasattr(bits, 'setsize'):
            bits.setsize(image.sizeInBytes())
        mask = np.frombuffer(bits, np.uint8).reshape(side, image.bytesPerLine())[:, :side] != 0
        self.intervals = []
        for raster in (mask, mask.T):
            # Use the widest continuous span, even when a tail or partition
            # puts the frame center outside the usable part of the bubble.
            counts = np.count_nonzero(raster, axis=1)
            left = raster.argmax(axis=1)
            right = side - raster[:, ::-1].argmax(axis=1)
            split = np.flatnonzero((counts > 0) & (right - left > counts))
            left += 1
            right -= 1
            left[counts == 0], right[counts == 0] = side, 0
            if len(split):
                # Rectangles/ellipses need no run extraction. Only concave
                # scanlines can contain multiple candidate spans.
                rows, edges = np.nonzero(np.diff(raster[split], axis=1, prepend=False, append=False))
                rows, starts, ends = rows[::2], edges[::2], edges[1::2]
                widths = ends - starts
                widest = np.zeros(len(split), np.intp)
                np.maximum.at(widest, rows, widths)
                selected = widths == widest[rows]
                left[split[rows[selected]]] = starts[selected] + 1
                right[split[rows[selected]]] = ends[selected] - 1
            self.intervals.append((left / side, right / side))

    def band(self, start: float, end: float, vertical: bool = False) -> tuple[float, float]:
        if start < 0 or end > 1 or start >= end:
            return .5, .5
        left, right = self.intervals[int(vertical)]
        first = max(0, math.floor(start * len(left)))
        last = min(len(left), max(first + 1, math.ceil(end * len(left))))
        return float(left[first:last].max()), float(right[first:last].min())

    def nested_envelope(self, vertical: bool, alignment: TextAlignment = TextAlignment.Center) -> 'BubbleProfile':
        """Fill inward pinches to bound a search without rasterizing again.

        >>> callable(BubbleProfile.nested_envelope)
        True
        """
        left, right = self.intervals[int(vertical)]
        axis = self.bounds.center().x() if vertical else self.bounds.center().y()
        middle = round(axis * len(left))
        low, high = left.copy(), right.copy()
        for side in (slice(middle, None), slice(middle - 1, None, -1)):
            # Each row inherits the reach of all rows farther from the center.
            np.minimum.accumulate(low[side][::-1], out=low[side][::-1])
            np.maximum.accumulate(high[side][::-1], out=high[side][::-1])
        # Filling a cut can pull the median axis toward it and *reduce*
        # symmetric room in other bands. Give all relaxed spans a common
        # midpoint so each retains at least its original usable length.
        if alignment == TextAlignment.Center:
            half = (high - low) / 2
            low, high = .5 - half, .5 + half
        elif vertical and (not np.array_equal(left, left[::-1]) or not np.array_equal(right, right[::-1])):
            # Top/Bottom can slide columns sideways. The relaxed profile
            # need not try the same origins, so allow any column's height.
            low.fill(left.min())
            high.fill(right.max())
        if np.array_equal(low, left) and np.array_equal(high, right):
            return self
        envelope = copy(self)
        envelope.intervals = self.intervals.copy()
        envelope.intervals[int(vertical)] = low, high
        return envelope


@dataclass(frozen=True)
class FitResult:
    font_size: float
    overflow: bool
    below_readability_floor: bool


@dataclass(frozen=True)
class FlowUnit:
    end: int
    advance: float
    trailing: float
    breakable: bool
    mandatory: bool
    penalty: float


def _flow_break_penalty(before: str, after: str) -> float:
    """Prefer sentence pauses and keep short English function words attached.

    >>> _flow_break_penalty('Stop! ', 'Now') < _flow_break_penalty('the ', 'book')
    True
    """
    before, after = before.rstrip(), after.lstrip()
    if before.endswith(('.', '!', '?', '…', '‼', '⁇', '⁈', '⁉', '。', '！', '？')):
        return 0.
    if before.endswith((',', ';', ':', '—', '–', '，', '、')):
        return 20.
    if re.match(r'[A-Za-z]*', after)[0].lower() in {
        'and', 'but', 'or', 'so', 'because', 'although', 'while', 'then',
    }:
        return 40.
    # These words have at most four letters; one extra rejects longer tokens
    # without backtracking through a long mixed-script prefix.
    if re.search(r'[A-Za-z]*$', before[-5:])[0].lower() in {
        'a', 'an', 'the', 'to', 'of', 'for', 'in', 'on', 'at', 'with', 'from',
    }:
        return 300.
    return 100.


def measure_flow_units(layout: 'SceneTextLayout', vertical: bool) -> list[FlowUnit]:
    """Reuse Qt's first layout pass; never reshape text in a second model."""
    # shortcut: Ruby and bidi keep Qt wrapping; balance them when their shaped
    # base/reading units and visual-order spans can be measured without loss.
    if any(layout._ruby_metrics):
        return []
    units = []
    block = layout.document().firstBlock()
    while block.isValid():
        text = block.text()
        if any(unicodedata.bidirectional(char) in ('R', 'AL', 'AN') for char in text):
            return []
        finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Line, text)
        legal = set()
        while (end := finder.toNextBoundary()) >= 0:
            legal.add(end)
        ranges = _grapheme_ranges(text)
        range_index = 0
        text_layout = block.layout()
        first_unit = len(units)
        for number in range(text_layout.lineCount()):
            line = text_layout.lineAt(number)
            end = line.textStart() + line.textLength()
            if line.textLength() == 0:
                units.append(FlowUnit(block.position() + end, 0., 0., True, True, 0.))
                continue
            if vertical:
                offsets = layout.line_spaces_lst[block.blockNumber()][number][2]
                cfmt = layout.get_char_fontfmt(block.blockNumber(), line.textStart())
                record = layout._line_record(block, number)
                trailing = (max(0., cfmt.tbr.height() * (cfmt.letter_spacing - 1.))
                            if cfmt is not None and 'text_combine_height' not in record else 0.)
                pieces = [(line.textStart(), end, max(0., offsets[-1] - offsets[0]), trailing)]
            else:
                pieces = []
                while range_index < len(ranges) and ranges[range_index][0] < end:
                    start, stop = ranges[range_index]
                    range_index += 1
                    advance = abs(layout._cursor_x(line, stop) - layout._cursor_x(line, start))
                    pieces.append((start, stop, advance, 0.))
            for start, stop, advance, trailing in pieces:
                content = _utf16_slice(text, start, stop - start)
                if not vertical and content.isspace():
                    if content == ' ':
                        cfmt = layout.get_char_fontfmt(block.blockNumber(), start)
                        if cfmt is not None:
                            # Qt clips hanging word separators at soft wraps;
                            # balancing may put that separator inside another line.
                            advance = max(0., float(cfmt.font_metrics.horizontalAdvance(' ')))
                    trailing = advance
                final = stop >= block.length() - 1 or '\u2028' in content
                breakable = stop in legal or final
                # English opportunities follow spaces; score the surrounding phrase,
                # not the final whitespace grapheme of the measured unit.
                penalty = (_flow_break_penalty(_utf16_slice(text, 0, stop),
                                               _utf16_slice(text, stop, block.length() - 1 - stop))
                           if breakable else 0.)
                unit = FlowUnit(block.position() + stop, advance, trailing,
                                breakable, final, penalty)
                if units and not units[-1].breakable and not units[-1].mandatory:
                    previous = units.pop()
                    unit = FlowUnit(unit.end, previous.advance + unit.advance, unit.trailing,
                                    unit.breakable, unit.mandatory, unit.penalty)
                units.append(unit)
                if len(units) > 1024:
                    return []
        if len(units) == first_unit:
            units.append(FlowUnit(block.position(), 0., 0., True, True, 0.))
        block = block.next()
    return units


@dataclass(frozen=True)
class FlowBreaks:
    ends: list[int]
    used: list[float]
    cost: float


def balanced_flow_breaks(units: list[FlowUnit], widths: list[float]) -> Optional[FlowBreaks]:
    """Choose legal breaks that fill every planned line, preserving paragraphs.

    >>> units = [FlowUnit(i + 1, 10., 0., True, i == 5, 0.) for i in range(6)]
    >>> balanced_flow_breaks(units, [40., 40.]).ends
    [3, 6]
    """
    size, count = len(units), len(widths)
    # Bound work for unusually long editing documents; Qt remains the fallback.
    if not count <= size <= 1024 or min(widths) < 1.:
        return None
    # Even removing every trailing gap cannot make this plan large enough.
    if sum(unit.advance - unit.trailing for unit in units) > sum(widths) + .1 * count:
        return None
    costs = np.full(size + 1, np.inf)
    costs[0] = 0.
    previous = np.full((count, size + 1), -1, np.int32)
    prefix = list(accumulate((unit.advance for unit in units), initial=0.))
    mandatory = [i for i, unit in enumerate(units, 1) if unit.mandatory]
    widest_gap = max(unit.trailing for unit in units)
    remaining = sum(widths)
    for row, width in enumerate(widths):
        following = np.full(size + 1, np.inf)
        remaining -= width
        rows_left = count - row - 1
        # Skip prefixes whose suffix cannot fit, even if each later row
        # discards the largest trailing gap. Never jump a paragraph break.
        earliest = bisect_left(prefix, prefix[-1] - remaining - rows_left * (widest_gap + .1) - 1e-7)
        for start in np.flatnonzero(np.isfinite(costs)):
            next_break = bisect_right(mandatory, start)
            last = size - rows_left
            if next_break < len(mandatory):
                last = min(last, mandatory[next_break])
            for end in range(max(start + 1, earliest), last + 1):
                unit = units[end - 1]
                visible = prefix[end] - prefix[start] - unit.trailing
                if visible > width + .1:
                    break
                if unit.breakable:
                    cost = costs[start] + ((width - visible) / width) ** 2 * 1000. + unit.penalty
                    if cost < following[end]:
                        following[end] = cost
                        previous[row, end] = start
        costs = following
    if not np.isfinite(costs[size]):
        return None
    ends, used = [], []
    end = size
    for row in range(count - 1, -1, -1):
        ends.append(units[end - 1].end)
        start = int(previous[row, end])
        used.append(prefix[end] - prefix[start] - units[end - 1].trailing)
        end = start
    return FlowBreaks(ends[::-1], used[::-1], float(costs[size]) / 1000.)


def flow_anchor(slots: list[QRectF], axis: float, used: Sequence[float],
                vertical: bool, alignment: TextAlignment) -> tuple[float, bool]:
    """Return the common text anchor and whether the block exceeds its bands.

    >>> flow_anchor([QRectF(10, 0, 60, 20)], 50., [50.], False, TextAlignment.Left)
    (20.0, False)
    """
    if alignment == TextAlignment.Center or not used:
        return axis, False
    half = max(used) / 2
    start = QRectF.top if vertical else QRectF.left
    end = QRectF.bottom if vertical else QRectF.right
    # Every short line needs only its own far edge inside its band.
    if alignment == TextAlignment.Left:
        low = start(slots[0])
        high = min(end(slot) - length for slot, length in zip(slots, used))
        target = axis - half
    else:
        low = max(start(slot) + length for slot, length in zip(slots, used))
        high = end(slots[0])
        target = axis + half
    if low > high + .1:
        return target, True
    return max(low, min(target, high)), False


@dataclass(frozen=True)
class FlowPlan:
    slots: list[QRectF]
    axis: float
    ends: list[int]
    cost: float


# Upstream placement/size.rs and fit.rs constants shared with koharu_growth.
KOHARU_MARGINS = kg.MARGINS
KOHARU_ROOMY = kg.ROOMY
KOHARU_NEAR = kg.NEAR
KOHARU_ALIKE = kg.ALIKE


def _bubble_inset(extent: float, margin_ratio: Optional[float] = None) -> float:
    if margin_ratio is None:
        margin_ratio = pcfg.bubble_margin_ratio
    return max(4., extent * margin_ratio)


def _flow_inset(layout: 'SceneTextLayout', extent: float) -> float:
    # Koharu measures its path inset in ems of the font being drawn, while
    # legacy BT flow uses the tighter glyph ink extent. Adaptive margins
    # opt into the em-based measurement without changing legacy layout.
    if layout.flow_margin is not None:
        em = layout.max_font_size(to_px=True)
        if em > 0:
            extent = em
    return _bubble_inset(extent, layout.flow_margin)


class BubbleFlow:
    """Compare placements at one measured font size without reshaping text.

    >>> callable(BubbleFlow.ranked_plans)
    True
    """

    def __init__(self, layout: 'SceneTextLayout', extent: float) -> None:
        self.profile = layout.flow_profile
        self.vertical = layout.flow_vertical
        self.extent = extent
        self.step = layout.flow_step
        self.inset = _flow_inset(layout, extent)
        bounds = self.profile.bounds
        if self.vertical:
            self.across, self.inline = layout.available_width, layout.available_height
            self.center, span = bounds.center().x(), bounds.width()
            self.alignment = TextAlignment(layout.fontformat.vertical_alignment)
        else:
            self.across, self.inline = layout.available_height, layout.available_width
            self.center, span = bounds.center().y(), bounds.height()
            self.alignment = layout.fontformat.alignment
        self.remaining = span * self.across - self.inset * 2 - extent
        self.maximum = min(64, int(max(0., self.remaining) / self.step) + 1)

    def bands(self, count: int, offset: float = 0.) -> tuple[list[QRectF], float]:
        origin = self.center * self.across - ((count - 1) * self.step + self.extent) / 2 + offset
        starts = [origin + index * self.step for index in range(count)]
        spans = []
        across = max(self.across, 1.)
        for start in starts:
            low, high = self.profile.band(start / across, (start + self.extent) / across, self.vertical)
            spans.append((low * self.inline + self.inset, high * self.inline - self.inset))
        common_left = max(low for low, _ in spans)
        common_right = min(high for _, high in spans)
        # Inside the shared interval, total symmetric room is greatest at
        # the median midpoint. A single bulge cannot pull the axis aside.
        axis = median((low + high) / 2 for low, high in spans)
        if common_left <= common_right:
            axis = min(max(axis, common_left), common_right)
        slots = []
        for start, (low, high) in zip(starts, spans):
            # Wrap from the shared edge to each band's own far edge. Only
            # after wrapping do we know how far the block can move.
            if self.alignment == TextAlignment.Left:
                begin, length = common_left, max(0., high - common_left)
            elif self.alignment == TextAlignment.Right:
                length = max(0., common_right - low)
                begin = common_right - length
            else:
                half = max(0., min(axis - low, high - axis))
                begin, length = axis - half, half * 2
            slots.append(QRectF(start, begin, self.extent, length) if self.vertical
                         else QRectF(begin, start, length, self.extent))
        if self.vertical:
            slots.reverse()
        return slots, axis

    def ranked_plans(self, units: list[FlowUnit], center: float) -> list[FlowPlan]:
        """Prefer full, balanced bands near the middle of the usable contour.

        >>> callable(BubbleFlow.ranked_plans)
        True
        """
        plans = []
        total = sum(unit.advance for unit in units)
        required = total - sum(unit.trailing for unit in units)
        mandatory = [unit.penalty for unit in units if unit.mandatory]
        optional = min((unit.penalty for unit in units if not unit.mandatory), default=0.)
        best = float('inf')
        for count in range(max(2, len(mandatory)), min(self.maximum, len(units)) + 1):
            break_cost = (sum(mandatory) + (count - len(mandatory)) * optional) / 1000.
            if break_cost >= best:
                break
            if (self.inline - 2 * self.inset + .1) * count < required:
                continue
            slots, axis = self.bands(count)
            offsets = [0.]
            if self.vertical and self.alignment != TextAlignment.Center:
                # A cut can hold every column against the opposite edge.
                # Try nearby origins only when it costs meaningful space.
                room = (self.remaining - (count - 1) * self.step) / 2
                edge = (slots[0].top() - center if self.alignment == TextAlignment.Left
                        else center - slots[0].bottom())
                drift = edge + required / (2 * count)
                heights = [slot.height() for slot in slots]
                tight = sum(heights) < required and max(heights) - min(heights) > .5
                if room > .5 and (tight or max(drift, abs(axis - center)) > self.extent / 4):
                    offsets.extend(sign * room * part / 4 for part in range(1, 5) for sign in (-1, 1))
            for offset in offsets:
                if offset:
                    slots, axis = self.bands(count, offset)
                widths = [slot.height() if self.vertical else slot.width() for slot in slots]
                capacity = sum(widths)
                if capacity + .1 * count < required or min(widths) < 1.:
                    continue
                # Cauchy-Schwarz bounds the sum of squared unused shares.
                # Even perfect breaking cannot beat that lower bound.
                shift_cost = .25 * (offset / self.extent) ** 2
                slack_cost = max(0., capacity - total) ** 2 / sum(w * w for w in widths)
                if break_cost + slack_cost + shift_cost >= best:
                    continue
                breaks = balanced_flow_breaks(units, widths)
                if breaks is None:
                    continue
                longest = max(breaks.used)
                spread = (longest - min(breaks.used)) / max(longest, 1.)
                anchor, _ = flow_anchor(slots, axis, breaks.used, self.vertical, self.alignment)
                midpoint = anchor + (1 - int(self.alignment)) * longest / 2
                cost = breaks.cost + spread ** 2 + shift_cost + .5 * ((midpoint - center) / self.extent) ** 2
                plans.append(FlowPlan(slots, axis, breaks.ends, cost))
                best = min(best, cost)
        return sorted(plans, key=lambda plan: plan.cost)


def _ink_fits(layout: 'SceneTextLayout', rect: QRectF) -> bool:
    if layout.flow_overflow or layout.shrink_width > rect.width() + .1:
        return False
    if not layout.fontformat.vertical and layout.shrink_height > rect.height():
        return False
    padding = layout.effectPadding()
    # Font metrics and raw glyph paths can disagree by a fractional pixel at
    # the baseline; this must not reject every size in an otherwise roomy box.
    frame = QRectF(padding, padding, rect.width(), rect.height()).adjusted(-.5, -.5, .5, .5)
    if getattr(layout, 'koharu_plan', None) is not None:
        # Koharu erodes the outline by the font's em times its margin, not by
        # the line slot's pitch. Using the pitch made _ink_fits reject valid
        # Koharu placements near a margin and silently fell back to the
        # legacy multi-column heuristic.
        margin = layout.flow_margin
        inset = layout.max_font_size(to_px=True) * (0.0 if margin is None else float(margin))
    elif layout.flow_profile is not None:
        slot = layout.flow_slots[0]
        inset = _flow_inset(
            layout,
            slot.width() if layout.fontformat.vertical else slot.height(),
        )
    # Native shaping can split a word anywhere to keep it editable. In
    # vertical text a QTextLine can be one glyph, so check column ends.
    native_ends = (layout.flow_actual_ends if layout.flow_profile is not None
                   and layout.flow_breaks is None and len(layout.flow_actual_ends) > 1 else ())
    block = layout.document().firstBlock()
    while block.isValid():
        text_layout = block.layout()
        if native_ends:
            start = block.position()
            first = bisect_right(native_ends, start)
            last = bisect_left(native_ends, start + block.length() - 1, first)
            ends = [end - start for end in native_ends[first:last]]
        elif layout.flow_profile is None and not layout.fontformat.vertical:
            ends = [text_layout.lineAt(i).textStart() for i in range(1, text_layout.lineCount())]
        else:
            ends = ()
        if ends:
            finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Line, block.text())
            for end in ends:
                finder.setPosition(end)
                if not finder.isAtBoundary():
                    return False
        for index in range(text_layout.lineCount()):
            if layout.fontformat.vertical:
                placement = layout.vertical_line_placement(block, index)
                if placement is None:
                    continue
                line, offset, orientation = placement
            else:
                line, offset, orientation = text_layout.lineAt(index), QPointF(), QTransform()
            ink = glyph_geometry(line, line.textStart(), line.textLength(), offset, orientation, 0.).bounds
            if ink.isEmpty():
                continue
            if not frame.contains(ink):
                return False
            if layout.flow_profile is not None:
                local = ink.translated(-padding, -padding)
                if layout.fontformat.vertical:
                    low, high = layout.flow_profile.band(local.left() / rect.width(), local.right() / rect.width(), vertical=True)
                    first, last, extent = local.top(), local.bottom(), rect.height()
                else:
                    low, high = layout.flow_profile.band(local.top() / rect.height(), local.bottom() / rect.height())
                    first, last, extent = local.left(), local.right(), rect.width()
                # A negative bearing can place ink beyond the advance used
                # to wrap the line, even when the slot itself fits. Koharu
                # already kept its vector outline inset by em air; the 512px
                # raster profile quantizes edges by up to half a sample, so
                # allow that bias instead of rejecting text sitting on air.
                band_tolerance = .75 if getattr(layout, 'koharu_plan', None) is not None else .1
                if (first < low * extent + inset - band_tolerance
                        or last > high * extent - inset + band_tolerance):
                    return False
        block = block.next()
    annotations = layout.annotation_ink_bounds()
    return annotations.isEmpty() or frame.contains(annotations)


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
    from .rendering.indexing import _grapheme_ranges, _utf16_char_at, _utf16_length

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


def _koharu_plan(placed: kg.Placed, segments: Sequence[Segment], *, vertical: bool,
                 align: Align, font_px: float, width: float, height: float,
                 margin: float, text: str) -> KoharuPlan:
    slots = kg.flow_slots(placed, segments, vertical, align)
    return KoharuPlan(
        slots=list(slots), breaks=list(placed.breaks), axis=0.0,
        font_px=float(font_px), width=float(width), height=float(height),
        vertical=vertical, margin=float(margin),
        pitch=float(placed.lines[0].pitch) if placed.lines else 0.0,
        text=text,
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
    return True


def koharu_flow_plan(layout: 'SceneTextLayout', vertical: bool) -> Optional[KoharuPlan]:
    """Settle the current document at its saved font size with Koharu geometry."""
    if not _koharu_eligible(layout):
        return None
    margin = layout.flow_margin
    if margin is None:
        margin = KOHARU_MARGINS[-1]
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
    except Exception:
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
        if layout.flow_overflow:
            return None
        if layout.flow_line != len(plan.breaks):
            return None
        if not _ink_fits(layout, rect):
            return None
        actual = float(layout.max_font_size(to_px=True))
        plan.font_px = actual
        return float(target_px), actual, plan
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
                     margin_ratio: float, base_px: Optional[float] = None):
    """Measure the document and path at ``base_px``; None when ineligible."""
    source = item.layout
    if not _koharu_eligible(source):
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
        geometry = _koharu_geometry(item, rect, profile, margin_ratio, base_px)
        if geometry is None:
            return None
        _original, set_px, _vertical, _align, style, segments, outline = geometry
        _, placed = kg.fit_segments(segments, outline, **style)
        return float(set_px * placed.scale)
    except Exception as error:
        LOGGER.debug('Koharu page-size measurement failed for block %s: %s', item.idx, error)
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
        # target size. A boundary line can otherwise flip by a fraction of a
        # pixel between the linear model and the live layout.
        settled = False
        for _attempt in range(12):
            actual_segments = _segments_at_px(
                item.document(), vertical, item.fontformat.letter_spacing,
                target_px / original, sizes, standard_roman,
            )
            actual_placed = kg.place(actual_segments, outline, 1.0, **style)
            if actual_placed.lines and not actual_placed.overflowed:
                segments, placed = actual_segments, actual_placed
                settled = True
                break
            target_px *= 0.99
        if not settled:
            return None
    except Exception as error:
        LOGGER.debug('Koharu geometry fallback for block %s: %s', item.idx, error)
        return None
    return _verify_koharu_fit(
        item, rect, sizes, profile, margin_ratio, placed, segments,
        vertical=vertical, align=align, target_px=target_px, original=original,
    )


def _maximum_size(item: 'TextBlkItem', rect: QRectF, sizes: 'DocumentFontSizes',
                  profile: Optional[BubbleProfile], cap: Optional[float] = None,
                  margin_ratio: Optional[float] = None) -> tuple[float, float]:
    """Return the target and its fitted Qt size, zero for an overset fallback.

    >>> callable(_maximum_size)
    True
    """
    source = item.layout
    original = source.max_font_size(to_px=True)
    vertical = item.fontformat.vertical
    inline = rect.height() if vertical else rect.width()
    doc = item.document().clone()
    try:
        doc.setUndoRedoEnabled(False)
        # Qt clones can revert to a default document margin. Match the live
        # layout's origin without rendering or recomputing effects in probes.
        padding = source.effectPadding()
        doc.setDocumentMargin(padding)
        layout = type(source)(doc, item.fontformat)
        layout.relayout_on_changed = False
        layout.flow_margin = margin_ratio
        device = source.paintDevice()
        layout.setPaintDevice(device)
        doc.setDocumentLayout(layout)
        cursor = QTextCursor(doc)
        actual = 0.

        def measure(size: float, *, ceiling: bool = False) -> bool:
            nonlocal actual
            # Free layout can auto-grow. Always reset the original bounds
            # before the single synchronous layout of this candidate.
            layout.setMaxSize(rect.width() + 2 * padding, rect.height() + 2 * padding, False)
            sizes.apply(cursor, size / original)
            layout.reLayoutEverything()
            if layout.flow_overflow:
                return False
            drawn = layout.max_font_size(to_px=True)
            if cap is not None and drawn > cap + 1e-6:
                return False
            # Resolve Qt fallback glyphs during the search too. Deferring
            # them until the final pass can change the line metrics on refit.
            if _ink_fits(layout, rect):
                actual = drawn if layout.flow_profile is profile else 0.
                return True
            # A larger size can move an overhanging glyph or a native word
            # break to another row. Only the band capacity bounds that search.
            if ceiling and profile is not None:
                actual = 0.
                return True
            return False

        def refine(low: float, high: float, *, ceiling: bool = False) -> float:
            while high - low > .05:
                mid = (low + high) / 2
                if measure(mid, ceiling=ceiling):
                    low = mid
                else:
                    high = mid
            # Reapplying nearly identical ratios to a mixed-size document
            # can move one run by a hundredth of a point on every invocation.
            if (layout.flow_profile is profile and minimum <= original <= limit
                    and abs(low - original) <= .05 and measure(original)):
                return original
            return low

        # A notch can clear the gap between two lines as their pitch grows.
        # A single unbreakable line always straddles the same center.
        layout.flow_profile = profile
        if cap is not None and measure(cap):
            return cap, actual
        if profile is not None:
            first = doc.firstBlock()
            finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Line, first.text())
            if doc.blockCount() > 1 or 0 < finder.toNextBoundary() < first.length() - 1:
                alignment = item.fontformat.vertical_alignment if vertical else item.fontformat.alignment
                layout.flow_profile = profile.nested_envelope(vertical, alignment)
        # Narrow glyphs can fit at an em larger than the inline dimension.
        # Bound growth for zero-ink text by the size editor's range or the
        # page-scale frame, whichever is larger.
        limit = cap if cap is not None else max(1000., rect.width(), rect.height())
        high = min(limit, max(.5, inline))
        minimum = low = min(9., high)
        while (high != cap or layout.flow_profile is not profile) and measure(high, ceiling=True):
            low = high
            if high >= limit:
                break
            high = min(limit, high * 2)
        chosen = refine(low, high, ceiling=True)
        if actual:
            return chosen, actual
        layout.flow_profile = profile
        if chosen == minimum:
            return minimum, actual if measure(minimum) else 0.

        # Qt rounds each run to a physical pixel after the editor rounds its
        # point size. Descend across the next change in *any* run, then refine
        # the highest fitting interval with the actual contour.
        dpis = {QFontMetricsF(doc.defaultFont()).fontDpi()}
        if device is not None:
            dpis.add(device.logicalDpiY())
        scales = {size / original for _, _, size in sizes.ranges}
        scales.update(size / original for _, size in sizes.blocks)
        failed = chosen
        while chosen > minimum and scales:
            if measure(chosen):
                return refine(chosen, failed), actual
            failed = chosen
            chosen = minimum
            for scale in scales:
                points = round(failed * scale, 2)
                for dpi in dpis:
                    pixels = math.floor(points * dpi / 72. + .5)
                    # Last representable hundredth of a point below the
                    # half-pixel boundary, in the editor's two-decimal format.
                    boundary = (pixels - .5) * 7200. / dpi
                    previous = (math.ceil(boundary) - 1) / (100 * scale)
                    if previous < failed:
                        chosen = max(chosen, previous)
        return minimum, actual if measure(minimum) else 0.
    finally:
        doc.deleteLater()


class TextFit:
    """A measured layout ready to apply once, inside the caller's undo boundary.

    >>> callable(TextFit.apply)
    True
    """

    def __init__(self, item: 'TextBlkItem', *, auto_size: bool, use_bubble_frame: bool = False,
                 bounding_rect: Optional[QRectF] = None,
                 margin_ratio: Optional[float] = None,
                 persist_margin: Optional[bool] = None) -> None:
        self.item = item
        block = item.blk
        self.auto_size = auto_size
        self.rect = QRectF(*block.bubble_shape.frame) if use_bubble_frame and block.bubble_layout else (
            QRectF(bounding_rect) if bounding_rect is not None else item.absBoundingRect(qrect=True)
        )
        self.original = item.layout.max_font_size(to_px=True)
        self.target = self.original
        self.fitted = 0.
        self.plan: Optional[KoharuPlan] = None
        self.base_px: Optional[float] = None
        self.sizes = None
        self.profile = item.layout.profile_for_shape(block.bubble_shape if block.bubble_layout else None)
        if margin_ratio is None:
            if (not auto_size and block.bubble_layout
                    and block.bubble_margin is not None):
                margin_ratio = block.bubble_margin
            else:
                margin_ratio = pcfg.bubble_margin_ratio
        self.margin_ratio = float(margin_ratio)
        self.persist_margin = persist_margin
        self._measure()

    def _measure(self) -> None:
        from .layout import DocumentFontSizes

        self.target = self.original
        self.fitted = 0.
        self.plan = None
        self.sizes = None
        if self.auto_size and self.original > 0:
            self.sizes = DocumentFontSizes(self.item.document())
            result = None
            if (pcfg.koharu_font_sizing_flag and self.profile is not None
                    and self.item.blk.bubble_layout):
                result = _koharu_maximum_size(
                    self.item, self.rect, self.sizes, self.profile,
                    self.margin_ratio, base_px=self.base_px,
                )
            if result is not None:
                self.target, self.fitted, self.plan = result
            else:
                self.target, self.fitted = _maximum_size(
                    self.item, self.rect, self.sizes, self.profile,
                    margin_ratio=self.margin_ratio,
                )

    def measure_drawn_at(self, base_px: float) -> float:
        """The Koharu Best-fit drawn size when the text is set at base_px."""
        if (self.auto_size and self.profile is not None
                and self.item.blk.bubble_layout and self.original > 0):
            value = _koharu_drawn_at(
                self.item, self.rect, self.profile, self.margin_ratio, float(base_px),
            )
            if value is not None:
                return value
        return self.fitted

    def set_base_size(self, base_px: float) -> None:
        """Re-fit from Koharu's page size instead of BT's configured font size."""
        base_px = float(base_px)
        if self.base_px is not None and abs(self.base_px - base_px) <= 1e-6:
            return
        self.base_px = base_px
        self._measure()

    def set_margin(self, margin_ratio: float) -> None:
        margin_ratio = float(margin_ratio)
        if margin_ratio == self.margin_ratio:
            return
        self.margin_ratio = margin_ratio
        self._measure()

    def limit(self, cap: float) -> None:
        # A smaller size can move a row into a notch. Keep the individual
        # fit if there is no valid size at or below the requested cap.
        if self.fitted > cap:
            result = None
            if (self.plan is not None and self.item.blk.bubble_layout
                    and self.profile is not None):
                result = _koharu_maximum_size(
                    self.item, self.rect, self.sizes, self.profile,
                    self.margin_ratio, cap, base_px=self.base_px,
                )
            if result is not None:
                self.target, self.fitted, self.plan = result
                return
            target, fitted = _maximum_size(
                self.item, self.rect, self.sizes, self.profile, cap,
                margin_ratio=self.margin_ratio,
            )
            if fitted:
                self.target, self.fitted = target, fitted
                self.plan = None

    def apply(self) -> FitResult:
        item = self.item
        if item.blk.bubble_layout and self.persist_margin is not None:
            item.blk.bubble_margin = self.margin_ratio if self.persist_margin else None
        item.layout.flow_margin = (
            item.blk.bubble_margin if item.blk.bubble_layout else None
        )
        item.layout.flow_profile = self.profile
        item.layout.koharu_plan_override = self.plan
        was_repainting = item.repaint_on_changed
        item.repaint_on_changed = False
        try:
            if self.target != self.original:
                item.setRelFontSize(self.target / self.original, sizes=self.sizes)
            item.setRect(self.rect, repaint=False)
        finally:
            item.repaint_on_changed = was_repainting
        item.repaint_background()
        actual = item.layout.max_font_size(to_px=True)
        item.fontformat.font_size = item.minFontSize()
        # Qt rounds rich-text sizes independently; diagnose the applied layout.
        result = FitResult(actual, not _ink_fits(item.layout, self.rect), actual < 9 - .1)
        if result.overflow:
            LOGGER.warning('Text block %s does not fit its flow area at %.1f px.', item.idx, actual)
        elif result.below_readability_floor:
            LOGGER.warning('Koharu text block %s fitted below 9 px (%.1f px).', item.idx, actual)
        return result


def adapt_koharu_fits(fits: Sequence[TextFit]) -> None:
    """Choose each bubble's first margin that reaches 1.15x the page median.

    Mirrors Koharu's size::page and size::roomier passes: the page baseline is
    the upper median of the bubbles' real Best-fit draws at the widest (1.0 em)
    margin, and each bubble narrows through 0.875 to 0.75 em only until its own
    fit reaches 1.15 times that baseline. A fit keeps whatever size the Koharu
    geometry solved for its chosen margin; there is no second fit flavour to
    blend. Shared-bubble grouping still runs afterwards.
    """
    bubbles = [
        fit for fit in fits
        if fit.fitted and fit.item.blk.bubble_layout and fit.profile is not None
    ]
    if not bubbles:
        return
    for fit in bubbles:
        if fit.margin_ratio != KOHARU_MARGINS[0]:
            fit.set_margin(KOHARU_MARGINS[0])
        fit.persist_margin = True
    # size::page sets each dialogue text to the page's median source size
    # (when the detector measured one) before reading its Best-fit draw.
    sources = []
    for fit in bubbles:
        source = getattr(fit.item.blk, '_source_font_size', None)
        if (isinstance(source, Real) and not isinstance(source, bool)
                and math.isfinite(source) and source > 0):
            sources.append(float(source))
    page_source = median_high(sources) if sources else None
    koharu_fits = [fit for fit in bubbles
                   if hasattr(fit, 'measure_drawn_at') and hasattr(fit, 'set_base_size')]
    if koharu_fits:
        baseline = []
        for fit in bubbles:
            if fit in koharu_fits:
                base = page_source if page_source is not None else float(fit.original)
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
    # roomier() and placement start every text at the page size (lift() is not
    # ported yet); BT's configured translation size is not a Koharu set size.
    for fit in koharu_fits:
        fit.set_base_size(page_size)
    threshold = page_size * KOHARU_ROOMY
    for fit in bubbles:
        if fit.fitted >= threshold - 1e-6:
            continue
        for margin in KOHARU_MARGINS[1:]:
            fit.set_margin(margin)
            if fit.fitted >= threshold - 1e-6:
                break


def limit_dialogue_sizes(fits: Sequence[TextFit]) -> None:
    """Cap successful measured dialogue on one page or in one selection.

    By default larger dialogue is capped to the page median. Koharu font
    sizing instead picks each bubble's adaptive margin (1.0, 0.875, then
    0.75 em) at the first width that reaches 1.15x the page median of the
    widest-margin fits; texts sharing one bubble still keep their shared size.

    >>> limit_dialogue_sizes([])
    """
    dialogue = [fit for fit in fits if fit.fitted and fit.item.blk.label in (None, '', 'text', 'balloon', 'qipao')]
    bubbles = [fit for fit in dialogue if fit.item.blk.bubble_layout]
    dialogue = bubbles or dialogue
    if pcfg.koharu_font_sizing_flag:
        adapt_koharu_fits(dialogue)
        page_size = None
    else:
        if len(dialogue) < 2:
            return
        page_size = median_high(fit.fitted for fit in dialogue)
    groups: dict[str, list[tuple[float, TextFit]]] = {}
    for fit in dialogue:
        block = fit.item.blk
        if not block.bubble_layout or block.bubble_group is None:
            if page_size is not None:
                fit.limit(page_size)
            continue
        # Prefer the detector's measured source em; older projects only carry
        # the legacy estimate or nothing. Unknowns stay together, independent
        # of translated sizes saved by a previous fitting.
        source = getattr(block, '_source_font_size', None)
        if not isinstance(source, Real) or isinstance(source, bool) or not 0 < source <= np.finfo(float).max:
            source = getattr(block, '_detected_font_size', None)
        if not isinstance(source, Real) or isinstance(source, bool) or not 0 < source <= np.finfo(float).max:
            source = 0.
        groups.setdefault(block.bubble_group, []).append((source, fit))

    for members in groups.values():
        members.sort(key=lambda pair: pair[0], reverse=True)
        first = 0
        while first < len(members):
            last = first + 1
            while last < len(members) and members[last][0] >= KOHARU_ALIKE * members[first][0]:
                last += 1
            alike = [fit for _, fit in members[first:last]]
            cap = min(fit.fitted for fit in alike)
            if page_size is not None:
                cap = min(page_size, cap)
            # A gap in one member's valid sizes can lower the common target.
            # Each retry strictly decreases a measured, rounded font size.
            while True:
                previous = cap
                for fit in alike:
                    fit.limit(cap)
                    cap = min(cap, fit.fitted)
                if cap == previous:
                    break
            first = last


def fit_text_in_shape(item: 'TextBlkItem', *, auto_size: bool, use_bubble_frame: bool = False,
                      bounding_rect: Optional[QRectF] = None) -> FitResult:
    """Fit text in its flow area, preserving authored breaks and rich ranges.

    >>> FitResult(8, False, True).below_readability_floor
    True
    """
    koharu = pcfg.koharu_font_sizing_flag and item.blk.bubble_layout and auto_size
    fit = TextFit(
        item, auto_size=auto_size, use_bubble_frame=use_bubble_frame,
        bounding_rect=bounding_rect,
        margin_ratio=KOHARU_MARGINS[0] if koharu else None,
        persist_margin=(bool(koharu) if auto_size else None),
    )
    if koharu:
        adapt_koharu_fits([fit])
    return fit.apply()
