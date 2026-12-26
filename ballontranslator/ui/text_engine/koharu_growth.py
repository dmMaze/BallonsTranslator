"""Python port of Koharu 0.128.0's text fitting geometry.

The algorithms mirror koharu-renderer's text/room.rs, text/lines.rs and
text/fit.rs: a closed bubble outline is flattened and sampled into spans,
lines are placed inside padded bands, and the largest fitting scale is found
by centring, growing and halving. Geometry uses Koharu's logical axes:
u runs along the inline direction and v along the block direction. Vertical
text maps physical (x, y) to (u, v) = (y, -x), so columns advance right to
left. Coordinates are in the layout content area (padding excluded).

>>> round(axis([[(0.0, 100.0), (10.0, 90.0)]]), 6)
50.0
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, Iterable, Optional, Sequence

from qtpy.QtCore import QRectF
from qtpy.QtGui import QPainterPath


def _path_element(name: str):
    enum = getattr(QPainterPath, 'ElementType', None)
    if enum is not None and hasattr(enum, name):
        return getattr(enum, name)
    return getattr(QPainterPath, name)


_MOVE_TO = _path_element('MoveToElement')
_LINE_TO = _path_element('LineToElement')
_CURVE_TO = _path_element('CurveToElement')

# Constants from fit.rs / placement/size.rs.
SUNK = 0.5
DRIFT = 0.25
CENTRED = 0.85
CEILING = 256.0
SMALL = 0.9
GAIN = 1.1
SLIDES = 8
MARGIN = 6
ROOMY = 1.15
NEAR = 0.9
EMPTY = 0.5
EDGE = 0.125
ALIKE = 0.85
MARGINS = (1.0, 0.875, 0.75)
RUNS = 3
_EPS = 2.220446049250313e-16


class Side(Enum):
    LOW = 1
    HIGH = 2


class Align(Enum):
    START = 'start'
    CENTER = 'center'
    END = 'end'
    JUSTIFY = 'justify'


class Anchor(Enum):
    START = 'start'
    CENTER = 'center'
    END = 'end'


class Break(Enum):
    MANDATORY = 'mandatory'
    NORMAL = 'normal'
    HYPHEN = 'hyphen'
    END = 'end'


@dataclass
class Segment:
    """Text between two break opportunities, measured at scale 1.

    >>> Segment(end=1, advance=10.0, trailing=0.0, after=Break.END, size=10.0).after is Break.END
    True
    """

    end: int = 0
    advance: float = 0.0
    trailing: float = 0.0
    after: Break = Break.NORMAL
    punctuation: bool = False
    inside_word: bool = False
    size: float = 0.0
    rise: float = 0.0
    sink: float = 0.0
    hyphen: float = 0.0
    tab: Optional[tuple[float, float]] = None
    opening_space: float = 0.0


@dataclass
class PlacedLine:
    """One line of segments placed in its band."""

    segments: tuple[int, int]
    start: float
    room: float
    top: float
    pitch: float
    lead: float
    trail: float
    last: bool
    end: int = 0

    def letters(self) -> tuple[float, float]:
        """Its box without the leading ruby and emphasis marks added."""
        return self.top + self.lead, self.pitch - self.lead - self.trail


@dataclass
class Placed:
    """Lines placed at one scale."""

    scale: float
    lines: list[PlacedLine]
    frame: QRectF
    overflowed: bool
    sunk: float = 0.0
    off: float = 0.0
    breaks: list[int] = None

    def __post_init__(self) -> None:
        if self.breaks is None:
            self.breaks = [line.end for line in self.lines]


def _physical(vertical: bool, u0: float, v0: float, u1: float, v1: float) -> QRectF:
    """The rectangle u0..u1 by v0..v1 in logical coordinates, in text space."""
    if vertical:
        return QRectF(-v1, u0, v1 - v0, u1 - u0)
    return QRectF(u0, v0, u1 - u0, v1 - v0)


def _logical_point(x: float, y: float, vertical: bool) -> tuple[float, float]:
    return (y, -x) if vertical else (x, y)


def _parabola_integral(x: float) -> float:
    return x / (0.33 + math.sqrt(math.sqrt(0.67 ** 4 + 0.25 * x * x)))


def _inverse_integral(x: float) -> float:
    return x * (0.61 + math.sqrt(0.39 ** 2 + 0.25 * x * x))


def _flatten_cubic(p0: tuple, p1: tuple, p2: tuple, p3: tuple,
                   tolerance: float) -> Iterable[tuple[float, float]]:
    """Sample the same corners as kurbo 0.13.1's cubic flattening.

    Every sampled vertex becomes a band probe. Even two approximations within
    the same tolerance can therefore select different line counts in grow().
    See assets/koharu/LICENSE.txt for the upstream attribution.

    >>> list(_flatten_cubic((0, 0), (1, 0), (2, 0), (3, 0), .25))
    [(3, 0)]
    """
    # Complex numbers keep the two coordinate components together. The
    # quadratic interpolates the cubic at both ends and the midpoint.
    start, c1, c2, end = (complex(*point) for point in (p0, p1, p2, p3))
    error = abs(3 * (c2 - c1) + start - end)
    count = max(1, math.ceil((error / (math.sqrt(432) * tolerance * .1)) ** (1 / 3)))
    remaining = math.sqrt(tolerance * .9)

    def point(t: float) -> complex:
        u = 1 - t
        return start * u**3 + 3 * u * t * (u * c1 + t * c2) + end * t**3

    quads = []
    total = 0.0
    a = start
    for index in range(count):
        b = point((index + 1) / count)
        control = 2 * point((index + .5) / count) - (a + b) / 2
        first, second = control - a, b - control
        delta = first - second
        cross = ((b - a).conjugate() * delta).imag
        if cross:
            x0 = (first.conjugate() * delta).real / cross
            x1 = (second.conjugate() * delta).real / cross
            if x0 != x1:
                scale = math.sqrt(abs(cross / (abs(delta) * (x1 - x0))))
                low, high = _parabola_integral(x0), _parabola_integral(x1)
                weight = abs(high - low) * scale
                if x0 * x1 < 0 and scale:
                    weight = remaining * abs(high - low) / _parabola_integral(remaining / scale)
                total += weight
                quads.append((a, control, b, low, high, weight))
        a = b
    steps = max(1, math.ceil(total / (2 * remaining)))
    step = 1
    accumulated = 0.0
    for a, control, b, low, high, weight in quads:
        u0, u1 = _inverse_integral(low), _inverse_integral(high)
        if u0 == u1 or not weight:
            continue
        while step < steps and step * total / steps < accumulated + weight:
            fraction = (step * total / steps - accumulated) / weight
            t = (_inverse_integral(low + (high - low) * fraction) - u0) / (u1 - u0)
            value = (1 - t)**2 * a + 2 * t * (1 - t) * control + t**2 * b
            yield value.real, value.imag
            step += 1
        accumulated += weight
    yield p3


def flatten_qpainterpath(path: QPainterPath, tolerance: float = 0.25,
                         scale_x: float = 1.0, scale_y: float = 1.0):
    """Flatten a QPainterPath into physical line edges at the given tolerance.

    >>> path = QPainterPath(); path.addRect(0, 0, 10, 20)
    >>> len(flatten_qpainterpath(path))
    4
    """
    edges = []
    first = None
    last = None

    def scaled(element):
        return float(element.x) * scale_x, float(element.y) * scale_y

    index = 0
    count = path.elementCount()
    while index < count:
        element = path.elementAt(index)
        kind = element.type
        if kind == _MOVE_TO:
            point = scaled(element)
            if last is not None and last != first:
                edges.append((last, first))
            first = point
            last = point
            index += 1
        elif kind == _LINE_TO:
            point = scaled(element)
            if last is None:
                first = last = point
            else:
                edges.append((last, point))
                last = point
            index += 1
        elif kind == _CURVE_TO:
            if index + 2 >= count:
                break
            c1 = scaled(element)
            c2 = scaled(path.elementAt(index + 1))
            point = scaled(path.elementAt(index + 2))
            if last is None:
                last = first = (0.0, 0.0)
            for flattened in _flatten_cubic(last, c1, c2, point, tolerance):
                if flattened != last:
                    edges.append((last, flattened))
                    last = flattened
            index += 3
        else:
            index += 1
    if last is not None and last != first:
        edges.append((last, first))
    return edges


class Outline:
    """A closed outline's inside in logical coordinates.

    >>> outline = Outline.from_polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
    >>> outline.spans(50.0)
    [(0.0, 100.0)]
    """

    def __init__(self, edges, corners, bounds) -> None:
        self.edges = [(tuple(a), tuple(b)) for a, b in edges]
        self.corners = sorted(set(float(c) for c in corners))
        self.bounds = tuple(float(v) for v in bounds)

    @classmethod
    def from_path(cls, path: QPainterPath, vertical: bool = False,
                  scale_x: float = 1.0, scale_y: float = 1.0,
                  tolerance: float = 0.25) -> "Outline":
        """Build an outline from a QPainterPath, scaled and turned to logical axes."""
        physical = flatten_qpainterpath(path, tolerance, scale_x, scale_y)
        edges = []
        for (ax, ay), (bx, by) in physical:
            edges.append((_logical_point(ax, ay, vertical),
                          _logical_point(bx, by, vertical)))
        if not edges:
            return cls([], [], (0.0, 0.0, 0.0, 0.0))
        xs = [p[0] for edge in edges for p in edge]
        ys = [p[1] for edge in edges for p in edge]
        bounds = (min(xs), min(ys), max(xs), max(ys))
        # As in room.rs, corners are the block positions where edges start.
        corners = [a[1] for a, _ in edges]
        return cls(edges, corners, bounds)

    @classmethod
    def from_polygon(cls, points: Sequence[tuple[float, float]],
                     vertical: bool = False) -> "Outline":
        """Closed polygon in text space (physical x, y), for tests and simple shapes."""
        logical = [_logical_point(float(x), float(y), vertical) for x, y in points]
        edges = [(logical[i], logical[(i + 1) % len(logical)]) for i in range(len(logical))]
        xs = [p[0] for p in logical]
        ys = [p[1] for p in logical]
        bounds = (min(xs), min(ys), max(xs), max(ys))
        return cls(edges, [a[1] for a, _ in edges], bounds)

    def spans(self, v: float) -> list[tuple[float, float]]:
        """Inside spans along the inline axis at block position v (even-odd)."""
        crossings = []
        for a, b in self.edges:
            if (a[1] <= v) != (b[1] <= v):
                if b[1] == a[1]:
                    continue
                crossings.append(a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
        crossings.sort()
        return [(crossings[i], crossings[i + 1])
                for i in range(0, len(crossings) - 1, 2)]

    def band(self, v0: float, v1: float) -> list[tuple[float, float]]:
        """Inside spans common to a band, sampled where a spike cannot slip between."""
        def at(sample: int) -> float:
            return v0 + (v1 - v0) * (sample + 0.5) / 5.0

        spans = self.spans(at(0))
        first = bisect_right(self.corners, v0)
        last = bisect_left(self.corners, v1)
        values = [at(i) for i in range(1, 5)] + list(self.corners[first:last])
        for v in values:
            spans = _common(spans, self.spans(v))
        return spans

    def padded(self, v0: float, v1: float, air: float) -> list[tuple[float, float]]:
        """Inside spans kept air away from the outline, as CSS shape-padding does."""
        def less(spans, by: float):
            result = []
            for start, end in spans:
                start += by
                end -= by
                if end > start:
                    result.append((start, end))
            return result

        spans = less(self.band(v0, v1), air)
        if air <= 0.0:
            return spans

        def near(corner: float) -> bool:
            return (v0 - air <= corner < v0) or (v1 < corner < v1 + air)

        rows = []
        for part in range(MARGIN):
            distance = air * (part + 0.5) / MARGIN
            rows.append(v0 - distance)
            rows.append(v1 + distance)
        rows.extend(corner for corner in self.corners if near(corner))
        for v in rows:
            distance = max(v0 - v, v - v1)
            chord = math.sqrt(max(air * air - distance * distance, 0.0))
            spans = _common(spans, less(self.spans(v), chord))
        return spans


def _common(a, b):
    result = []
    for a0, a1 in a:
        for b0, b1 in b:
            start, end = max(a0, b0), min(a1, b1)
            if end > start:
                result.append((start, end))
    return result


def axis(bands) -> Optional[float]:
    """The inline axis lines in bands are centred on.

    >>> axis([[(0.0, 100.0)], [(10.0, 90.0)]])
    50.0
    """
    def room(at: float) -> tuple[int, float]:
        reaches = [r for spans in bands if (r := reach(spans, at)) is not None]
        return len(reaches), sum(end - start for start, end in reaches)

    best_axis = None
    best_key = None
    for spans in bands:
        for start, end in spans:
            candidate = (start + end) * 0.5
            key = room(candidate)
            # Rust's Iterator::max_by returns the last of equally maximum items.
            if best_key is None or key >= best_key:
                best_key = key
                best_axis = candidate
    return best_axis


def holding(spans, at: float) -> Optional[tuple[float, float]]:
    """The first span holding at."""
    for start, end in spans:
        if start <= at <= end:
            return start, end
    return None


def reach(spans, at: float) -> Optional[tuple[float, float]]:
    """The span holding at, cut to reach equally on both sides of it."""
    held = holding(spans, at)
    if held is None:
        return None
    start, end = held
    distance = min(at - start, end - at)
    if distance > 0.0:
        return at - distance, at + distance
    return None


def _next_stop(at: float, every: float) -> float:
    if every <= 0.0:
        return at
    return math.floor(at / every) * every + every


def _length(segments: Sequence[Segment], first: int, last: int, scale: float) -> float:
    """The length of segments first..last set on one line at scale."""
    if last <= first:
        return 0.0
    total = 0.0
    for segment in segments[first:last - 1]:
        if segment.tab is not None:
            tab, every = segment.tab
            total = _next_stop(total + segment.advance - tab, every)
        else:
            total += segment.advance
    last_segment = segments[last - 1]
    hyphen = last_segment.hyphen if last_segment.after is Break.HYPHEN else 0.0
    return (total + last_segment.advance - last_segment.trailing + hyphen) * scale


def line_length(segments: Sequence[Segment], first: int, last: int, scale: float) -> float:
    """Public segment-range length at scale.

    >>> segs = [Segment(advance=11.0, trailing=1.0, size=10.0)]
    >>> line_length(segs, 0, 1, 1.0)
    10.0
    """
    return _length(segments, first, last, scale)


def _line_cost(last: Segment, used: float, room: float, balance: str) -> float:
    paragraph_end = last.after in (Break.MANDATORY, Break.END)
    cost = 0.0
    if last.after in (Break.MANDATORY, Break.END):
        cost = 0.0
    elif last.after is Break.NORMAL and last.punctuation:
        cost = 0.0
    elif last.after is Break.NORMAL and last.inside_word:
        cost = 27.0
    elif last.after is Break.NORMAL:
        cost = 2.0
    else:
        cost = 1000.0
    if used > room + 0.01:
        over = (used - room) / max(room, 1.0)
        cost += 1_000_000.0 * (1.0 + over) * (1.0 + over)
    elif room > 0.0 and not (balance == 'ragged' and paragraph_end):
        slack = (room - used) / room
        cost += 100.0 * slack * slack
    return cost


def _ends(segments: Sequence[Segment], start: int, scale: float, room: float):
    at = 0.0
    stop = False
    for end in range(start + 1, len(segments) + 1):
        if stop:
            break
        last = segments[end - 1]
        hyphen = last.hyphen if last.after is Break.HYPHEN else 0.0
        used = (at + last.advance - last.trailing + hyphen) * scale
        if last.tab is not None:
            tab, every = last.tab
            at = _next_stop(at + last.advance - tab, every)
        else:
            at += last.advance
        long = used > room * 2.0 + 1.0
        stop = last.after is Break.MANDATORY or (
            long and end > start + 1 and last.after is not Break.HYPHEN)
        yield end, used


def _paragraphs(segments: Sequence[Segment]) -> list[tuple[int, int]]:
    lines = []
    start = 0
    for at, segment in enumerate(segments):
        if segment.after in (Break.MANDATORY, Break.END):
            lines.append((start, at + 1))
            start = at + 1
    if start < len(segments):
        lines.append((start, len(segments)))
    return lines


def _solve(segments: Sequence[Segment], scale: float, balance: str,
           count: Optional[int], room: Callable[[int], float]):
    n = len(segments)
    lines_count = count if count is not None else 0
    size = (lines_count + 1) * (n + 1) * RUNS
    inf = float('inf')
    cost = [inf] * size
    previous = [0] * size

    def at(line: int, end: int, run: int) -> int:
        return (line * (n + 1) + end) * RUNS + run

    cost[0] = 0.0
    passes = [(0, 0)] if count is None else [(line, line + 1) for line in range(count)]
    for line, next_line in passes:
        line_room = max(room(line), 0.0)
        for start in range(n):
            if all(not math.isfinite(cost[at(line, start, run)]) for run in range(RUNS)):
                continue
            for end, used in _ends(segments, start, scale, line_room):
                last = segments[end - 1]
                line_cost = _line_cost(last, used, line_room, balance)
                for run in range(RUNS):
                    state = at(line, start, run)
                    if not math.isfinite(cost[state]):
                        continue
                    next_run = run + 1 if last.after is Break.HYPHEN else 0
                    if next_run == RUNS:
                        continue
                    total = cost[state] + line_cost
                    target = at(next_line, end, next_run)
                    if total < cost[target]:
                        cost[target] = total
                        previous[target] = state
    candidates = [at(lines_count, n, run) for run in range(RUNS)]
    state = min(candidates, key=lambda index: cost[index])
    if not math.isfinite(cost[state]):
        return None

    def end_of(index: int) -> int:
        return (index // RUNS) % (n + 1)

    lines = []
    while state != 0:
        lines.append((end_of(previous[state]), end_of(state)))
        state = previous[state]
    lines.reverse()
    return lines


@dataclass
class Lines:
    lines: list[tuple[int, int]]
    overflowed: bool


def break_lines(segments: Sequence[Segment], scale: float, balance: str = 'even',
                count: Optional[int] = None,
                room: Callable[[int], float] = lambda _line: 1.0) -> Optional[Lines]:
    """Break segments into lines filling their room, as lines.rs does.

    >>> segs = [Segment(advance=11.0, trailing=1.0, size=10.0) for _ in range(6)]
    >>> segs[-1].after = Break.END
    >>> break_lines(segs, 1.0, 'even', None, lambda _: 45.0).lines
    [(0, 3), (3, 6)]
    >>> break_lines(segs, 1.0, 'ragged', None, lambda _: 45.0).lines
    [(0, 4), (4, 6)]
    """
    if not segments:
        return Lines([], False)
    if balance == 'unbounded':
        lines = _paragraphs(segments)
    else:
        solved = _solve(segments, scale, balance, count, room)
        if solved is None:
            return None
        lines = solved
    overflowed = False
    if balance != 'unbounded':
        for line, (start, end) in enumerate(lines):
            index = line if count is not None else 0
            used = _length(segments, start, end, scale)
            if used > max(room(index), 0.0) + 0.01:
                overflowed = True
                break
    return Lines(lines, overflowed)


def _pitch(segments: Sequence[Segment], scale: float, line_height: float):
    if not segments:
        return 0.0, 0.0, 0.0
    size = max(segment.size for segment in segments)
    largest_rise = max(segment.rise for segment in segments)
    largest_sink = max(segment.sink for segment in segments)
    set_size = size * line_height

    def leading(value: float) -> float:
        if value == 0.0:
            return 0.0
        return max(value + size * 0.5 - set_size, 0.0)

    lead = leading(largest_rise) * scale
    trail = leading(largest_sink) * scale
    return (set_size + leading(largest_rise) + leading(largest_sink)) * scale, lead, trail


def _shared(side: Side, spans) -> float:
    if side is Side.LOW:
        return max(span[0] for span in spans)
    return min(span[1] for span in spans)


def _block(side: Side, edge: float, centre: float, spans, used) -> float:
    longest = max(used, default=0.0)
    centred = centre - longest * 0.5
    if side is Side.LOW:
        latest = min(span[1] - use for span, use in zip(spans, used))
        return max(min(centred, latest), edge)
    earliest = max(span[0] + use for span, use in zip(spans, used))
    return min(max(centred + longest, earliest), edge) - longest


class InPath:
    """Text in a closed bubble path at one scale, inset by air ems."""

    def __init__(self, segments: Sequence[Segment], scale: float, outline: Outline,
                 anchor: Anchor, inset: float, *, vertical: bool, align: Align,
                 line_height: float) -> None:
        self.segments = segments
        self.scale = float(scale)
        self.outline = outline
        self.anchor = anchor
        self.inset = float(inset)
        self.vertical = vertical
        self.align = align
        self.size = max((segment.size for segment in self.segments), default=0.0)
        if align is Align.CENTER:
            self.edge = None
        elif align in (Align.START, Align.JUSTIFY):
            self.edge = Side.LOW
        else:
            self.edge = Side.HIGH
        pitch, lead, trail = _pitch(self.segments, self.scale, line_height)
        self.pitch = max(pitch, 0.01)
        self.lead = lead
        self.trail = trail
        self.em = self.size * self.scale
        self.air = self.size * self.scale * self.inset
        bounds = outline.bounds
        self.frame = _physical(vertical, bounds[0], bounds[1], bounds[2], bounds[3])

    def place(self) -> Placed:
        fewest, most = self.counts()
        best = self.best(range(fewest, most + 1))
        if best is not None and not best[1].overflowed:
            return best[1]
        return self.overflowing()

    def counts(self) -> tuple[int, int]:
        bounds = self.outline.bounds
        extent = bounds[3] - bounds[1]
        most = max(1, min(64, int(math.floor((extent - 2.0 * self.air) / self.pitch))))
        most = min(most, max(len(self.segments), 1))
        length = sum(segment.advance - segment.trailing for segment in self.segments) * self.scale * 0.9999
        room = max((bounds[2] - bounds[0]) - 2.0 * self.air, 0.0) + 0.01
        fewest = max(1, int(math.ceil(length / room)))
        return fewest, most

    def best(self, counts: Iterable[int]):
        best = None
        for count in counts:
            result = self.lines(count)
            if result is None:
                continue
            cost, placed = result
            if best is None:
                best = (cost, placed)
                continue
            best_cost, best_placed = best
            better = ((best_placed.overflowed and not placed.overflowed)
                      or (best_placed.overflowed == placed.overflowed and cost < best_cost))
            if better:
                best = (cost, placed)
        return best

    def lines(self, count: int):
        bounds = self.outline.bounds
        pitch, air = self.pitch, self.air
        total = pitch * count
        if self.anchor is Anchor.START:
            anchored = bounds[1] + air
        elif self.anchor is Anchor.CENTER:
            anchored = (bounds[1] + bounds[3]) * 0.5 - total * 0.5
        else:
            anchored = bounds[3] - air - total
        top = (self.slid(anchored, count, self.edge)
               if self.vertical and self.edge is not None else anchored)
        axis_value, spans = self.spans(top, count)
        shared = (self.edge, _shared(self.edge, spans)) if self.edge is not None else None
        rooms = []
        for start, end in spans:
            if shared is None:
                rooms.append(end - start)
            elif shared[0] is Side.LOW:
                rooms.append(max(end - shared[1], 0.0))
            else:
                rooms.append(max(shared[1] - start, 0.0))
        broken = break_lines(self.segments, self.scale, 'even', count,
                             lambda index: rooms[index])
        if broken is None:
            return None
        used = [_length(self.segments, first, last, self.scale)
                for first, last in broken.lines]
        inside_words = sum(
            1 for first, last in broken.lines
            if last > first and self.segments[last - 1].inside_word
        ) * 0.25
        cost = inside_words
        for line, (first, last) in enumerate(broken.lines):
            used_length = used[line]
            line_room = rooms[line]
            if used_length > line_room:
                cost += 1e6 * (1.0 + used_length - line_room)
            elif line_room > 0.0:
                slack = (line_room - used_length) / line_room
                cost += slack * slack
        middle = self.middle(top, count, axis_value) if self.vertical else None
        centre = middle if middle is not None else axis_value
        longest = max(used, default=0.0)
        block_start = (_block(shared[0], shared[1], centre, spans, used)
                       if shared is not None else None)
        if shared is not None:
            held = [(start, end) for start, end in spans if end > start]
            if shared[0] is Side.LOW:
                sunk = max(0.0, shared[1] - min(start for start, _ in held)) if held else 0.0
            else:
                sunk = max(0.0, max(end for _, end in held) - shared[1]) if held else 0.0
        else:
            sunk = 0.0
        off = 0.0
        if middle is not None and block_start is not None:
            off = abs(block_start + longest * 0.5 - middle)
        lines = []
        for at, (first, last) in enumerate(broken.lines):
            if block_start is not None:
                start, room = block_start, longest
            else:
                start, room = spans[at][0], spans[at][1] - spans[at][0]
            segment_after = self.segments[last - 1].after if last > first else Break.END
            lines.append(PlacedLine(
                segments=(first, last), start=start, room=room,
                top=top + pitch * at, pitch=pitch, lead=self.lead, trail=self.trail,
                last=segment_after in (Break.MANDATORY, Break.END),
                end=self.segments[last - 1].end if last > first else 0,
            ))
        return cost, Placed(
            scale=self.scale, lines=lines, frame=self.frame,
            overflowed=broken.overflowed, sunk=sunk, off=off,
        )

    def spans(self, top: float, count: int):
        pitch, air = self.pitch, self.air
        bands = []
        for line in range(count):
            middle = top + pitch * line + (self.lead - self.trail + pitch) * 0.5
            bands.append(self.outline.padded(middle - self.em * 0.5, middle + self.em * 0.5, air))
        axis_value = axis(bands)
        if axis_value is None:
            axis_value = (self.outline.bounds[0] + self.outline.bounds[2]) * 0.5
        spans = []
        for band in bands:
            found = reach(band, axis_value) if self.edge is None else holding(band, axis_value)
            spans.append(found if found is not None else (axis_value, axis_value))
        return axis_value, spans

    def middle(self, top: float, count: int, axis_value: float) -> Optional[float]:
        across = top + (self.pitch * count + self.lead - self.trail) * 0.5
        band = self.outline.band(across - self.em * 0.5, across + self.em * 0.5)
        held = holding(band, axis_value)
        if held is None:
            return None
        return (held[0] + held[1]) * 0.5

    def slid(self, anchored: float, count: int, side: Side) -> float:
        bounds = self.outline.bounds
        pitch, air = self.pitch, self.air
        length = sum(segment.advance - segment.trailing
                     for segment in self.segments) * self.scale / count
        used = [length] * count

        def key(top: float):
            axis_value, spans = self.spans(top, count)
            edge = _shared(side, spans)
            room = 0.0
            for start, end in spans:
                room += max(end - edge, 0.0) if side is Side.LOW else max(edge - start, 0.0)
            centre = self.middle(top, count, axis_value)
            if centre is None:
                centre = axis_value
            block_start = _block(side, edge, centre, spans, used)
            return abs(block_start + length * 0.5 - centre), room

        here, room = key(anchored)
        if here <= pitch * 0.25:
            return anchored
        shift = self.lead - self.trail
        head = (shift + pitch - self.em) * 0.5
        foot = (pitch - shift - self.em) * 0.5
        low = bounds[1] + air - head
        high = bounds[3] - air - pitch * count + foot
        if high <= low:
            return anchored
        tops = []
        for step in range(SLIDES + 1):
            top = low + (high - low) * step / SLIDES
            distance, more = key(top)
            if more >= room:
                tops.append((distance, top))
        tops.append((here, anchored))
        best = min(distance for distance, _ in tops)
        candidates = [top for distance, top in tops if distance <= best + 0.5]
        return min(candidates, key=lambda top: abs(top - anchored))

    def overflowing(self) -> Placed:
        bounds = self.outline.bounds
        pitch, air = self.pitch, self.air
        middle = (bounds[1] + bounds[3]) * 0.5
        step = pitch * 0.5
        bands = max(0, int(math.floor((bounds[3] - bounds[1] - pitch) / step)))
        best_span = None
        for at in range(bands + 1):
            v0 = bounds[1] + step * at
            band = self.outline.band(v0, v0 + pitch)
            axis_value = axis([band])
            if axis_value is None:
                continue
            found = reach(band, axis_value)
            if found is None:
                continue
            if best_span is None or (found[1] - found[0]) > (best_span[1] - best_span[0]):
                best_span = found
        if best_span is not None:
            start, end = best_span[0] + air, best_span[1] - air
        else:
            start, end = bounds[0], bounds[2]
        if end <= start:
            start, end = bounds[0], bounds[2]
            if end <= start:
                start, end = start, start + 1.0
        room = end - start
        broken = break_lines(self.segments, self.scale, 'even', None, lambda _: room)
        if broken is None:
            broken = Lines(_paragraphs(self.segments), False)
        lines_count = len(broken.lines)
        total = pitch * lines_count
        if self.anchor is Anchor.START:
            top = bounds[1] + air
        elif self.anchor is Anchor.CENTER:
            top = middle - total * 0.5
        else:
            top = bounds[3] - air - total
        longest = max((_length(self.segments, first, last, self.scale)
                       for first, last in broken.lines), default=0.0)
        if self.edge is not None and longest < room:
            draw_start, draw_room = start + (room - longest) * 0.5, longest
        else:
            draw_start, draw_room = start, room
        lines = []
        for at, (first, last) in enumerate(broken.lines):
            segment_after = self.segments[last - 1].after if last > first else Break.END
            lines.append(PlacedLine(
                segments=(first, last), start=draw_start, room=draw_room,
                top=top + pitch * at, pitch=pitch, lead=self.lead, trail=self.trail,
                last=segment_after in (Break.MANDATORY, Break.END),
                end=self.segments[last - 1].end if last > first else 0,
            ))
        return Placed(
            scale=self.scale, lines=lines, frame=self.frame, overflowed=True,
            sunk=0.0, off=0.0,
        )


def _boxed(segments: Sequence[Segment], frame: QRectF, scale: float, vertical: bool,
           align: Align, line_height: float) -> Placed:
    """Koharu fit::boxed in logical axes, with a centred stack and no inset.

    >>> _boxed([Segment(size=10, advance=8)], QRectF(0, 0, 40, 24), 1., False, Align.START, 1.2).lines[0].top
    6.0
    """
    room, across = (frame.height(), frame.width()) if vertical else (frame.width(), frame.height())
    balance = 'even' if align is Align.CENTER else 'ragged'
    broken = break_lines(segments, scale, balance, room=lambda _: room)
    if broken is None:
        return Placed(scale, [], frame, True)
    pitches = [_pitch(segments[start:end], scale, line_height) for start, end in broken.lines]
    total = sum(pitch for pitch, _, _ in pitches)
    top = (-across if vertical else 0.) + (across - total) / 2.
    lines = []
    for span, (pitch, lead, trail) in zip(broken.lines, pitches):
        last = segments[span[1] - 1]
        lines.append(PlacedLine(span, 0., room, top, pitch, lead, trail,
                                last.after in (Break.MANDATORY, Break.END), last.end))
        top += pitch
    return Placed(scale, lines, frame, broken.overflowed or total > across + .01)


def place(segments: Sequence[Segment], outline: Outline | QRectF, scale: float, *,
          vertical: bool, align: Align, anchor: Anchor, inset: float,
          line_height: float) -> Placed:
    """Place segments in a bubble or a free text box at one scale."""
    if isinstance(outline, QRectF):
        return _boxed(segments, outline, scale, vertical, align, line_height)
    return InPath(segments, scale, outline, anchor, inset, vertical=vertical,
                  align=align, line_height=line_height).place()


def _overflows(segments: Sequence[Segment], outline: Outline | QRectF, scale: float, *,
               vertical: bool, align: Align, anchor: Anchor, inset: float, line_height: float) -> bool:
    if isinstance(outline, QRectF):
        # The box solver has no band-count shortcut. Let the caller place it once.
        return False
    fewest, most = InPath(segments, scale, outline, anchor, inset, vertical=vertical,
                          align=align, line_height=line_height).counts()
    return fewest > most


def _hyphens(segments: Sequence[Segment], placed: Placed) -> int:
    count = 0
    for line in placed.lines:
        first, last = line.segments
        if line.last or last <= first:
            continue
        if last - 1 < len(segments) and segments[last - 1].after is Break.HYPHEN:
            count += 1
    return count


def centre_placed(segments: Sequence[Segment], outline: Outline | QRectF, placed: Placed, *,
                  vertical: bool, align: Align, anchor: Anchor, inset: float,
                  line_height: float) -> Placed:
    """placed, or the largest scale down to CENTRED at which columns sit centred."""
    size = max((segment.size for segment in segments), default=0.0)

    def off(value: Placed) -> float:
        return value.off / max(size * value.scale, _EPS)

    if off(placed) <= DRIFT:
        return placed
    steps = int(round((1.0 - CENTRED) / 0.03))
    for step in range(1, steps + 1):
        scale = 1.0 - 0.03 * step
        candidate = place(segments, outline, scale, vertical=vertical, align=align,
                          anchor=anchor, inset=inset, line_height=line_height)
        if not candidate.overflowed and off(candidate) <= DRIFT:
            return candidate
    return placed


def _halve(overflows: Callable[[float], bool], at: Callable[[float], Placed],
           low: float, high: float, best: Placed) -> Placed:
    for _ in range(8):
        middle = (low + high) * 0.5
        if overflows(middle):
            high = middle
            continue
        candidate = at(middle)
        if candidate.overflowed:
            high = middle
        else:
            low = middle
            best = candidate
    return best


def grow(segments: Sequence[Segment], outline: Outline | QRectF, set_placed: Placed, *,
         vertical: bool, align: Align, anchor: Anchor, inset: float,
         line_height: float) -> Placed:
    """The largest scale above 1 at which segments still fit as set_placed."""
    def overflows(scale: float) -> bool:
        return _overflows(segments, outline, scale, vertical=vertical, align=align,
                          anchor=anchor, inset=inset, line_height=line_height)

    def at_fn(scale: float) -> Placed:
        return place(segments, outline, scale, vertical=vertical, align=align,
                     anchor=anchor, inset=inset, line_height=line_height)

    set_hyphens = _hyphens(segments, set_placed)
    size = max((segment.size for segment in segments), default=0.0)
    em_set = max(size * set_placed.scale, _EPS)
    set_sunk = set_placed.sunk / em_set
    set_off = set_placed.off / em_set

    def at(scale: float) -> Placed:
        candidate = at_fn(scale)
        em = max(size * candidate.scale, _EPS)
        candidate.overflowed = bool(
            candidate.overflowed
            or _hyphens(segments, candidate) > set_hyphens
            or candidate.sunk / em > set_sunk + SUNK
            or candidate.off / em > set_off + DRIFT
        )
        return candidate

    low, best = 1.0, set_placed
    while low < CEILING:
        high = low * 2.0
        if overflows(high):
            return _halve(overflows, at, low, high, best)
        candidate = at(high)
        if candidate.overflowed:
            return _halve(overflows, at, low, high, best)
        low, best = high, candidate
    return best


def _largest_fit(floor: float, overflows: Callable[[float], bool],
                 at: Callable[[float], Placed]) -> Placed:
    """The largest scale from 1 down to floor at which at fits, else at(floor)."""
    if floor >= 1.0 or not overflows(1.0):
        set_placed = at(1.0)
        if not set_placed.overflowed or floor >= 1.0:
            return set_placed
    step = (1.0 - floor) / 8.0
    above = 1.0
    for probe in range(1, 8):
        scale = 1.0 - step * probe
        if overflows(scale):
            above = scale
            continue
        candidate = at(scale)
        if not candidate.overflowed:
            return _halve(overflows, at, scale, above, candidate)
        above = scale
    scale = 1.0 - step * 8.0
    candidate = at(scale)
    if candidate.overflowed:
        return candidate
    return _halve(overflows, at, scale, above, candidate)


def fit_segments(segments: Sequence[Segment], outline: Outline | QRectF, *,
                 vertical: bool, align: Align, anchor: Anchor, inset: float,
                 line_height: float, fit_mode: str = 'best') -> tuple[Sequence[Segment], Placed]:
    """Fit a path or free box. Best can grow, Shrink stops at half size, None holds.

    >>> shape = Outline.from_polygon([(0, 0), (100, 0), (100, 60), (0, 60)])
    >>> segs = [Segment(end=1, advance=11.0, trailing=1.0, size=10.0, after=Break.END)]
    >>> _, placed = fit_segments(segs, shape, vertical=False, align=Align.START,
    ...                          anchor=Anchor.CENTER, inset=1.0, line_height=1.2)
    >>> placed.overflowed, len(placed.lines)
    (False, 1)
    """
    if fit_mode not in ('best', 'shrink', 'none'):
        raise ValueError(f'unknown Koharu fit mode {fit_mode!r}')
    style = dict(vertical=vertical, align=align, anchor=anchor, line_height=line_height)

    def overflows(scale: float, inset_value: float) -> bool:
        return _overflows(segments, outline, scale, inset=inset_value, **style)

    def at(scale: float, inset_value: float) -> Placed:
        return place(segments, outline, scale, inset=inset_value, **style)

    set_placed = at(1.0, inset)
    if not set_placed.overflowed:
        set_placed = centre_placed(segments, outline, set_placed, inset=inset, **style)
        if fit_mode != 'best':
            return segments, set_placed
        return segments, grow(segments, outline, set_placed, inset=inset, **style)

    floor = 0.5 if fit_mode in ('best', 'shrink') else 1.0
    placed = _largest_fit(
        floor,
        lambda scale: overflows(scale, inset),
        lambda scale: set_placed if scale == 1.0 else at(scale, inset),
    )
    current_inset = inset
    if placed.overflowed and isinstance(outline, Outline):
        current_inset = inset / 2.0
        placed = at(floor, current_inset)
    if not placed.overflowed:
        return segments, placed
    if fit_mode != 'best':
        return segments, placed

    # A Best-fit text has no floor of its own: shrink on as it last broke
    # until the room holds it, down to 1 / CEILING of that floor.
    def sure(scale: float) -> bool:
        return overflows(scale * floor, current_inset)

    def shrink_at(scale: float) -> Placed:
        return at(scale * floor, current_inset)

    shrunk = _largest_fit(1.0 / CEILING, sure, shrink_at)
    return segments, shrunk


def line_box(line: PlacedLine, segments: Sequence[Segment], scale: float,
             vertical: bool, align: Align) -> QRectF:
    """Visible line extent in physical coordinates, as in arrange::position.

    >>> row = PlacedLine((0, 1), 0, 40, 0, 12, 0, 0, True)
    >>> line_box(row, [Segment(advance=20)], 1., False, Align.CENTER).x()
    10.0
    """
    first, last = line.segments
    used = _length(segments, first, last, scale)
    lead = segments[first].opening_space * scale if first < last else 0.
    free = line.room - used + lead
    start = line.start - lead
    if align is Align.CENTER:
        start += free * .5
    elif align is Align.END:
        start += max(free, 0.)
    return _physical(vertical, start, line.top, start + used, line.top + line.pitch)


def flow_slots(placed: Placed, segments: Sequence[Segment], vertical: bool,
               align: Align) -> list[QRectF]:
    """Convert placed lines to BT flow slots in layout content coordinates.

    Horizontal lines keep their start, room and pitch; Qt aligns text within
    the slot width. Vertical columns are converted back to text space and
    their inline alignment offset is baked into the slot's top because BT's
    vertical layout draws every column from its slot's top.

    >>> placed = Placed(1.0, [PlacedLine((0, 1), 0.0, 10.0, 0.0, 12.0, 0.0, 0.0, True, 1)], QRectF(), False)
    >>> flow_slots(placed, [Segment(size=10.0)], False, Align.START)[0].getRect()
    (0.0, 0.0, 10.0, 12.0)
    """
    slots = []
    for line in placed.lines:
        if not vertical:
            first, last = line.segments
            lead = segments[first].opening_space * placed.scale if first < last else 0.
            slots.append(QRectF(line.start - lead, line.top, max(line.room + lead, 0.0), line.pitch))
            continue
        box = line_box(line, segments, placed.scale, True, align)
        box.setHeight(max(line.start + line.room - box.top(), box.height() + .5, 1.))
        slots.append(box)
    return slots
