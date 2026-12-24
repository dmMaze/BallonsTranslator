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
from qtpy.QtGui import QFontMetricsF, QImage, QPainter, QTextCursor, QTransform

from ballontranslator.utils.bubble_shape import BubbleShape, bubble_path
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.fontformat import TextAlignment
from ballontranslator.utils.logger import logger as LOGGER
from .rendering.glyph import glyph_geometry
from .rendering.indexing import _grapheme_ranges, _utf16_slice
from .koharu_layout import KOHARU_MARGINS, adapt_koharu_fits, koharu_flow_plan_for

if TYPE_CHECKING:
    from .item import TextBlkItem
    from .layout import DocumentFontSizes, SceneTextLayout


_ALIKE = .85  # Minimum smaller/larger source size ratio for comparable lettering.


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

    def room_around(self, ink: QRectF, rect: QRectF) -> QRectF:
        """Spans crossing the actual ink, excluding tails and cut corners."""
        width, height = rect.width(), rect.height()
        left, right = self.band(ink.top() / height, ink.bottom() / height)
        top, bottom = self.band(ink.left() / width, ink.right() / width, vertical=True)
        return QRectF(left * width, top * height, (right - left) * width, (bottom - top) * height)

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


def _bubble_inset(extent: float, extra: float = 0.) -> float:
    return max(4., extent * min(1., pcfg.bubble_margin_ratio + extra))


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
        self.inset = _bubble_inset(extent)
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


def _ink_fits(layout: 'SceneTextLayout', rect: QRectF, bounds: Optional[QRectF] = None) -> bool:
    """Check the fitted lines, collecting frame-local bounds only for dialogue growth."""
    if layout.flow_overflow or layout.shrink_width > rect.width() + .1:
        return False
    if not layout.fontformat.vertical and layout.shrink_height > rect.height():
        return False
    padding = layout.effectPadding()
    # Font metrics and raw glyph paths can disagree by a fractional pixel at
    # the baseline; this must not reject every size in an otherwise roomy box.
    frame = QRectF(padding, padding, rect.width(), rect.height()).adjusted(-.5, -.5, .5, .5)
    if getattr(layout, 'koharu_plan', None) is not None:
        # Koharu measures its path inset in ems of the drawn font.  A raster
        # edge can disagree with the vector outline by half a sample.
        margin = layout.flow_margin
        inset = layout.max_font_size(to_px=True) * (0.0 if margin is None else float(margin))
    elif layout.flow_profile is not None:
        slot = layout.flow_slots[0]
        inset = _bubble_inset(slot.width() if layout.fontformat.vertical else slot.height())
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
            if bounds is not None:
                bounds |= ink
            if layout.flow_profile is not None:
                local = ink.translated(-padding, -padding)
                if layout.fontformat.vertical:
                    low, high = layout.flow_profile.band(local.left() / rect.width(), local.right() / rect.width(), vertical=True)
                    first, last, extent = local.top(), local.bottom(), rect.height()
                else:
                    low, high = layout.flow_profile.band(local.top() / rect.height(), local.bottom() / rect.height())
                    first, last, extent = local.left(), local.right(), rect.width()
                # A negative bearing can place ink beyond the advance used
                # to wrap the line, even when the slot itself fits.
                tolerance = .75 if getattr(layout, 'koharu_plan', None) is not None else .1
                if first < low * extent + inset - tolerance or last > high * extent - inset + tolerance:
                    return False
        block = block.next()
    annotations = layout.annotation_ink_bounds()
    if not annotations.isEmpty() and not frame.contains(annotations):
        return False
    if bounds is not None:
        bounds |= annotations
        bounds.translate(-padding, -padding)
    return True


def _maximum_size(item: 'TextBlkItem', rect: QRectF, sizes: 'DocumentFontSizes',
                  profile: Optional[BubbleProfile], cap: Optional[float] = None,
                  grow_to: Optional[float] = None) -> tuple[float, float]:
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
        device = source.paintDevice()
        layout.setPaintDevice(device)
        doc.setDocumentLayout(layout)
        cursor = QTextCursor(doc)
        actual = 0.

        def measure(size: float, *, ceiling: bool = False, bounds: Optional[QRectF] = None) -> bool:
            nonlocal actual
            # Free layout can auto-grow. Always reset the original bounds
            # before the single synchronous layout of this candidate.
            layout.setMaxSize(rect.width() + 2 * padding, rect.height() + 2 * padding, False)
            sizes.apply(cursor, size / original)
            layout.reLayoutEverything()
            if layout.flow_overflow:
                return False
            drawn = layout.max_font_size(to_px=True)
            if cap is not None and size <= cap and drawn > cap + 1e-6:
                return False
            # Resolve Qt fallback glyphs during the search too. Deferring
            # them until the final pass can change the line metrics on refit.
            if _ink_fits(layout, rect, bounds):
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

        def grow_dialogue(start: float, maximum: float, ink: QRectF) -> tuple[float, float]:
            # Reuse the successful median probe. In a pinched bubble even a
            # small fraction of the frame can fill the usable body.
            baseline = start, actual
            if profile is None or ink.isEmpty():
                return baseline
            room = profile.room_around(ink, rect)
            if room.isEmpty() or not room.contains(ink):
                return baseline
            fill = max(ink.width() / room.width(), ink.height() / room.height())
            # Taper the gain to zero as either span approaches half full.
            target = min(maximum, start * .5 / fill)
            # Keep the common size when the gain is less than a pixel.
            if target < start + 1. or not any(char.isalnum() for char in doc.toPlainText()):
                return baseline
            larger = QRectF()
            if not measure(target, bounds=larger):
                return baseline
            # Only extra growth needs extra breathing room. Ramp from the
            # user's margin to at most another quarter of a glyph over the
            # first 15% of growth. The live wrapping margin never changes.
            slot = layout.flow_slots[0]
            extent = slot.width() if vertical else slot.height()
            gap = _bubble_inset(extent, .25 * min(1., (target / start - 1.) / .15))
            drift = larger.center() - ink.center()
            room = profile.room_around(larger, rect)
            if (math.hypot(drift.x(), drift.y()) > .25 * actual
                    or room.isEmpty() or not room.contains(larger.adjusted(-gap, -gap, gap, gap))):
                return baseline
            # Qt rounds the requested point size. Reapplying the unrounded
            # ratio would add an identical edit every time Auto Layout runs.
            return (original if actual == original else target), actual

        layout.flow_profile = profile
        if cap is not None:
            ink = QRectF() if grow_to is not None else None
            if measure(cap, bounds=ink):
                if ink is not None:
                    return grow_dialogue(cap, grow_to, ink)
                return cap, actual
        # A notch can clear the gap between two lines as their pitch grows.
        # A single unbreakable line always straddles the same center.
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
    """A measured layout ready to apply once inside the caller's undo boundary.

    With Koharu layout enabled, only a vector bubble text is measured by that
    algorithm.  A failed measurement leaves the block untouched; it never
    falls through to the legacy BallonsTranslator fitter behind the user's
    back.  The opt-out path below is unchanged.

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
        self.sizes = None
        self.plan = None
        self.base_px: Optional[float] = None
        self.lifted = False
        self.profile = item.layout.profile_for_shape(block.bubble_shape if block.bubble_layout else None)
        if margin_ratio is None:
            margin_ratio = (block.bubble_margin if block.bubble_layout and block.bubble_margin is not None
                            else pcfg.bubble_margin_ratio)
        self.margin_ratio = float(margin_ratio)
        self.persist_margin = persist_margin
        self.koharu = bool(
            pcfg.koharu_font_sizing_flag and auto_size and self.original > 0.
            and block.bubble_layout and self.profile is not None
        )
        self._measure()

    def _measure(self) -> None:
        from .layout import DocumentFontSizes

        self.target = self.original
        self.fitted = 0.
        self.plan = None
        self.sizes = None
        if not self.auto_size or self.original <= 0.:
            return
        self.sizes = DocumentFontSizes(self.item.document())
        if self.koharu:
            from .koharu_layout import _koharu_maximum_size

            result = _koharu_maximum_size(
                self.item, self.rect, self.sizes, self.profile,
                self.margin_ratio, base_px=self.base_px,
            )
            if result is not None:
                self.target, self.fitted, self.plan = result
            return
        self.target, self.fitted = _maximum_size(
            self.item, self.rect, self.sizes, self.profile,
        )

    def measure_drawn_at(self, base_px: float) -> float:
        """The Koharu Best-fit draw when this text is set at ``base_px``."""
        if not self.koharu:
            return self.fitted
        from .koharu_layout import _koharu_drawn_at

        value = _koharu_drawn_at(
            self.item, self.rect, self.profile, self.margin_ratio, float(base_px),
        )
        return self.fitted if value is None else value

    def set_base_size(self, base_px: float) -> None:
        """Refit from Koharu's page size instead of BT's configured font."""
        base_px = float(base_px)
        if self.base_px is not None and abs(self.base_px - base_px) <= 1e-6:
            return
        self.base_px = base_px
        if self.koharu:
            self._measure()

    def set_margin(self, margin_ratio: float) -> None:
        margin_ratio = float(margin_ratio)
        if margin_ratio == self.margin_ratio:
            return
        self.margin_ratio = margin_ratio
        if self.koharu:
            self._measure()

    def limit(self, cap: float, *, grow_to: Optional[float] = None) -> None:
        # A smaller size can move a row into a notch. Keep the individual fit
        # if there is no valid size at or below the requested cap.
        if self.fitted <= cap:
            return
        if self.koharu:
            from .koharu_layout import _koharu_maximum_size

            result = _koharu_maximum_size(
                self.item, self.rect, self.sizes, self.profile,
                self.margin_ratio, cap, base_px=self.base_px,
            )
            if result is not None:
                self.target, self.fitted, self.plan = result
            return
        target, fitted = _maximum_size(
            self.item, self.rect, self.sizes, self.profile, cap, grow_to,
        )
        if fitted:
            self.target, self.fitted = target, fitted

    def apply(self) -> FitResult:
        item = self.item
        if self.koharu:
            if item.blk.bubble_layout and self.persist_margin is not None:
                item.blk.bubble_margin = self.margin_ratio if self.persist_margin else None
            item.layout.flow_margin = float(self.margin_ratio)
            item.layout.koharu_plan_override = self.plan
        else:
            item.layout.flow_margin = None
            item.layout.koharu_plan_override = None
        item.layout.flow_profile = self.profile
        was_repainting = item.repaint_on_changed
        item.repaint_on_changed = False
        try:
            if self.target != self.original:
                item.setRelFontSize(self.target / self.original, sizes=self.sizes)
                # A cursor left at the start can retain Qt's initial insertion
                # format across a resize. Follow the first run through undo too.
                cursor = item.textCursor()
                if cursor.atStart() and not cursor.hasSelection():
                    item.setTextCursor(QTextCursor(item.document()))
                elif item.isSelected():
                    item.inline_format_changed.emit()
            item.setRect(self.rect, repaint=False)
        finally:
            item.repaint_on_changed = was_repainting
        item.repaint_background()
        actual = item.layout.max_font_size(to_px=True)
        item.fontformat.font_size = item.minFontSize()
        result = FitResult(actual, not _ink_fits(item.layout, self.rect), actual < 9 - .1)
        if result.overflow:
            LOGGER.warning('Text block %s does not fit its flow area at %.1f px.', item.idx, actual)
        elif result.below_readability_floor:
            LOGGER.warning('Koharu text block %s fitted below 9 px (%.1f px).', item.idx, actual)
        return result


def limit_dialogue_sizes(fits: Sequence[TextFit]) -> None:
    """Balance successful dialogue fits on one page or in one selection.

    >>> limit_dialogue_sizes([])
    """
    candidates = [fit for fit in fits if fit.item.blk.label in (None, '', 'text', 'balloon', 'qipao')]
    if pcfg.koharu_font_sizing_flag:
        # One owner applies the complete Koharu sizing policy.  In particular
        # this returns before the median cap, geometric-mean growth and shared
        # bubble balancing below, which are BallonsTranslator's own policy.
        adapt_koharu_fits(candidates)
        return
    dialogue = [fit for fit in candidates if fit.fitted]
    bubbles = [fit for fit in dialogue if fit.item.blk.bubble_layout]
    dialogue = bubbles or dialogue
    if len(dialogue) < 2:
        return
    page_size = median_high(fit.fitted for fit in dialogue)
    measured = [fit.item.blk._source_font_size for fit in bubbles if fit.item.blk._source_font_size]
    typical = median_high(measured) if measured else None
    groups: dict[str, list[tuple[float, TextFit]]] = {}
    for fit in dialogue:
        block = fit.item.blk
        if not block.bubble_layout or block.bubble_group is None:
            grow_to = None
            if block.bubble_layout and fit.fitted >= page_size + 1.:
                # The geometric mean tempers large jumps. Preserve distinctly
                # smaller asides and give larger source lettering more room.
                source = block._source_font_size
                ratio = source / typical if source and typical else 1.
                if ratio >= _ALIKE:
                    # A merged mask can overstate the original lettering.
                    # Use it as a bounded emphasis cue, never as a target size.
                    reference = min(fit.fitted, page_size * min(1. / _ALIKE, max(1., ratio)))
                    grow_to = math.sqrt(reference * fit.fitted)
            fit.limit(page_size, grow_to=grow_to)
            continue
        # Old projects can have only a detector estimate or no measurement.
        # A previously fitted translation must never become the source size.
        source = block._source_font_size or block._detected_font_size
        if not isinstance(source, Real) or isinstance(source, bool) or not 0 < source <= np.finfo(float).max:
            source = 0.
        groups.setdefault(block.bubble_group, []).append((source, fit))

    for members in groups.values():
        members.sort(key=lambda pair: pair[0], reverse=True)
        measured_cap = page_size
        first = 0
        while first < len(members):
            last = first + 1
            while last < len(members) and members[last][0] >= _ALIKE * members[first][0]:
                last += 1
            alike = [fit for _, fit in members[first:last]]
            # A short aside can have much more room than the main dialogue.
            # Preserve source order where we have actual ink measurements.
            has_ink_size = any(fit.item.blk._source_font_size for fit in alike)
            cap = min(measured_cap if has_ink_size else page_size, min(fit.fitted for fit in alike))
            # A gap in one member's valid sizes can lower the common target.
            # Each retry strictly decreases a measured, rounded font size.
            while True:
                previous = cap
                for fit in alike:
                    fit.limit(cap)
                    cap = min(cap, fit.fitted)
                if cap == previous:
                    break
            if has_ink_size:
                measured_cap = cap
            first = last


def fit_text_in_shape(item: 'TextBlkItem', *, auto_size: bool, use_bubble_frame: bool = False,
                      bounding_rect: Optional[QRectF] = None) -> FitResult:
    """Fit text in its flow area, preserving authored breaks and rich ranges.

    >>> FitResult(8, False, True).below_readability_floor
    True
    """
    fit = TextFit(item, auto_size=auto_size, use_bubble_frame=use_bubble_frame,
                  bounding_rect=bounding_rect)
    if fit.koharu:
        adapt_koharu_fits([fit])
    return fit.apply()
