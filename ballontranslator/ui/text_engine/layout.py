from bisect import bisect_right
from functools import cached_property, lru_cache
import math
import struct
from typing import Callable, Iterator, List, NamedTuple, Optional, Sequence, Tuple, TYPE_CHECKING

from qtpy.QtCore import QPointF, QRectF, Signal, QSizeF
from qtpy.QtGui import (
    QAbstractTextDocumentLayout,
    QFont,
    QFontMetricsF,
    QPixmap,
    QRawFont,
    QTextBlock,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextFrame,
    QTextLayout,
)

from ballontranslator.utils.fontformat import FontFormat, LineSpacingType, TextAlignment, pt2px, px2pt
from ballontranslator.utils.bubble_shape import BubbleShape
from .font_family import qfont_with_family
from .annotations import (
    AnnotationProperty,
    FONT_FEATURES_AVAILABLE,
    emphasis_values,
    letter_spacing_value,
    line_spacing_values,
    sync_native_ligature_shaping,
)

if TYPE_CHECKING:
    from ballontranslator.utils.textblock import TextBlock
    from .bubble_layout import BubbleProfile


KOHARU_LETTER_SPACING_FORMAT_PROPERTY = 0x100000 + 1244


def normalized_koharu_char_format(
    char_format: QTextCharFormat,
    *,
    vertical: bool,
) -> QTextCharFormat:
    """Return a derived format with identity tracking for Koharu metrics."""
    normalized = QTextCharFormat(char_format)
    normalized.setProperty(AnnotationProperty.LETTER_SPACING, 1.0)
    sync_native_ligature_shaping(normalized, vertical=vertical)
    return normalized


def selection_segments_excluding(
    start: int,
    end: int,
    exclusions: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Subtract logical ranges from one selection range.

    >>> selection_segments_excluding(0, 6, ((1, 3), (4, 5)))
    [(0, 1), (3, 4), (5, 6)]
    """
    segments = [(start, end)] if end > start else []
    for exclusion_start, exclusion_end in exclusions:
        remaining = []
        for segment_start, segment_end in segments:
            if (
                exclusion_end <= segment_start
                or exclusion_start >= segment_end
            ):
                remaining.append((segment_start, segment_end))
                continue
            if segment_start < exclusion_start:
                remaining.append((segment_start, exclusion_start))
            if exclusion_end < segment_end:
                remaining.append((exclusion_end, segment_end))
        segments = remaining
    return segments


def paint_context_without_selection_ranges(
    document: QTextDocument,
    block: QTextBlock,
    context: QAbstractTextDocumentLayout.PaintContext,
    exclusions: Sequence[Tuple[int, int]],
) -> QAbstractTextDocumentLayout.PaintContext:
    """Copy a paint context while removing layout-owned selection cells.

    >>> callable(paint_context_without_selection_ranges)
    True
    """
    if not exclusions:
        return context
    delegated = QAbstractTextDocumentLayout.PaintContext()
    delegated.clip = QRectF(context.clip)
    delegated.cursorPosition = context.cursorPosition
    delegated.palette = context.palette
    selections = []
    block_length = max(0, block.length() - 1)
    for selection in context.selections:
        if not selection.cursor.hasSelection():
            selections.append(selection)
            continue
        local_start = max(
            0, selection.cursor.selectionStart() - block.position()
        )
        local_end = min(
            block_length,
            selection.cursor.selectionEnd() - block.position(),
        )
        for start, end in selection_segments_excluding(
            local_start, local_end, exclusions
        ):
            copied = QAbstractTextDocumentLayout.Selection()
            copied.cursor = QTextCursor(document)
            copied.cursor.setPosition(block.position() + start)
            copied.cursor.setPosition(
                block.position() + end,
                QTextCursor.MoveMode.KeepAnchor,
            )
            copied.format = selection.format
            selections.append(copied)
    # PaintContext list access may return a copy; publish the completed list.
    delegated.selections = selections
    return delegated

def _metrics_font(ffamily: str, size: float, weight: int, italic: bool) -> QFont:
    # QFont's string constructor splits comma-bearing family names into a
    # fallback list. The shared boundary preserves one database family name.
    font = qfont_with_family(QFont(), ffamily)
    font.setPointSizeF(size)
    font.setWeight(weight)
    font.setItalic(italic)
    return font

@lru_cache(maxsize=2048)
def get_punc_rect(char: str, ffamily: str, size: float, weight: int, italic: bool) -> List[QRectF]:
    """Return representative ink metrics with a full-metric fallback.

    The horizontal baseline probe must use the selected face's line metrics
    when none of its reference glyphs exist. Ordinary CJK/punctuation queries
    retain valid substitute ink because Qt also uses it to draw those glyphs.
    Empty tight boxes fall back to ordinary bounds, then line metrics.

    >>> len(get_punc_rect('A', 'Sans Serif', 12, QFont.Weight.Normal, False))
    2
    """
    font = _metrics_font(ffamily, size, weight, italic)
    fm = QFontMetricsF(font)
    tight = fm.tightBoundingRect(char)
    bounds = fm.boundingRect(char)
    if char == '木fg':
        raw_font = QRawFont.fromFont(font)
        if raw_font.isValid() and not any(
            raw_font.supportsCharacter(ord(character)) for character in char
        ):
            # Substitute probe ink can have an unrelated baseline. This does
            # not apply to vertical cells, which use actual CJK fallback ink.
            tight = QRectF(
                bounds.left(), -fm.ascent(), max(0.0, bounds.width()),
                max(0.0, fm.ascent() + fm.descent()),
            )
    if tight.width() <= 0 or tight.height() <= 0:
        tight = QRectF(bounds)
    if tight.width() <= 0 or tight.height() <= 0:
        tight = QRectF(
            0.0,
            -fm.ascent(),
            max(0.0, fm.horizontalAdvance(char)),
            max(0.0, fm.ascent() + fm.descent()),
        )
    return [tight, bounds]

@lru_cache(maxsize=2048)
def get_char_width(char: str, ffamily: str, size: float, weight: int, italic: bool) -> float:
    fm = QFontMetricsF(_metrics_font(ffamily, size, weight, italic))
    return fm.horizontalAdvance(char)


# HarfRust falls back to Unicode presentation forms in faces without vert.
_VERTICAL_FORMS = dict(zip(
    '–—‥…、。〈〉《》「」『』【】〔〕〖〗﹏！（），：；？［］＿｛｝',
    '︲︱︰︙︑︒︿﹀︽︾﹁﹂﹃﹄︻︼︹︺︗︘︴︕︵︶︐︓︔︖﹇﹈︳︷︸',
))


class KoharuFontMetrics(NamedTuple):
    """Unhinted vertical-unit metrics used by Koharu's arrange pass."""

    ascent: float
    descent: float
    em_centre: float
    lean: float


class KoharuGlyphMetrics(NamedTuple):
    """Metric and outline points for one glyph at the laid-out pixel size."""

    horizontal_advance: float
    vertical_advance: float
    vertical_origin: float
    ink: Optional[Tuple[float, float, float, float]]


@lru_cache(maxsize=128)
def _koharu_font_tables(
    ffamily: str, weight: int, italic: bool,
) -> Optional[tuple[
    bool, QRawFont, float, bytes, bytes, bytes, bytes, bytes, bytes,
]]:
    raw_font = QRawFont.fromFont(_metrics_font(ffamily, 16.0, weight, italic))
    if not raw_font.isValid():
        return None
    # Layout sizes may collapse to an integer pixel value inside QRawFont.
    # Measure outlines once at a large size and scale them by the exact
    # requested pixel size, matching Koharu's unhinted HarfRust metrics.
    vector_font = _metrics_font(ffamily, px2pt(1024.0), weight, italic)
    vector_font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    vector_raw = QRawFont.fromFont(vector_font)
    if not vector_raw.isValid():
        return None
    try:
        hhea = bytes(raw_font.fontTable(b'hhea'))
        os2 = bytes(raw_font.fontTable(b'OS/2'))
        hmtx = bytes(raw_font.fontTable(b'hmtx'))
        vhea = bytes(raw_font.fontTable(b'vhea'))
        vmtx = bytes(raw_font.fontTable(b'vmtx'))
        vorg = bytes(raw_font.fontTable(b'VORG'))
        has_vert = FONT_FEATURES_AVAILABLE and b'vert' in bytes(raw_font.fontTable(b'GSUB'))
    except (AttributeError, TypeError):
        return None
    units_per_em = float(raw_font.unitsPerEm())
    if len(hhea) < 36 or len(hmtx) < 4 or units_per_em <= 0.0:
        return None
    return (
        has_vert, vector_raw, units_per_em, hhea, os2, hmtx, vhea, vmtx, vorg,
    )


@lru_cache(maxsize=256)
def get_koharu_font_metrics(
    ffamily: str, size: float, weight: int, italic: bool,
) -> Optional[KoharuFontMetrics]:
    """Return hhea/OS2 metrics in layout pixels, matching skrifa metadata."""
    tables = _koharu_font_tables(ffamily, weight, italic)
    if tables is None:
        return None
    _has_vert, _vector_raw, units_per_em, hhea, os2, _hmtx, _vhea, _vmtx, _vorg = tables
    ascent_units, descent_units = struct.unpack_from('>hh', hhea, 4)
    em_centre_units = float(ascent_units + descent_units) * 0.5
    if len(os2) >= 72:
        typo_ascent, typo_descent = struct.unpack_from('>hh', os2, 68)
        if typo_ascent != 0 or typo_descent != 0:
            em_centre_units = float(typo_ascent + typo_descent) * 0.5
    scale = float(pt2px(size)) / units_per_em
    # fontique synthesises a 14-degree oblique when an upright face is asked
    # for italic text. A real italic face already carries its own slant.
    lean = math.tan(math.radians(14.0)) if italic else 0.0
    return KoharuFontMetrics(
        ascent=float(ascent_units) * scale,
        descent=float(-descent_units) * scale,
        em_centre=em_centre_units * scale,
        lean=lean,
    )


def _vertical_metric(
    vhea: bytes,
    vmtx: bytes,
    glyph_id: int,
) -> Optional[tuple[float, float]]:
    """Return one glyph's ``vmtx`` advance and top side bearing in units.

    >>> _vertical_metric(b'', b'', 0) is None
    True
    """
    if len(vhea) < 36 or len(vmtx) < 4:
        return None
    long_count = struct.unpack_from('>H', vhea, 34)[0]
    if long_count <= 0 or len(vmtx) < long_count * 4:
        return None
    if glyph_id < long_count:
        advance, bearing = struct.unpack_from('>Hh', vmtx, glyph_id * 4)
        return float(advance), float(bearing)
    last_advance = struct.unpack_from('>H', vmtx, (long_count - 1) * 4)[0]
    short = long_count * 4 + (glyph_id - long_count) * 2
    if short + 2 <= len(vmtx):
        bearing = struct.unpack_from('>h', vmtx, short)[0]
    else:
        bearing = 0
    return float(last_advance), float(bearing)


def _vorg_origin(vorg: bytes, glyph_id: int) -> Optional[float]:
    """Return an explicit CFF vertical origin from the ``VORG`` table."""
    if len(vorg) < 8:
        return None
    default = float(struct.unpack_from('>h', vorg, 4)[0])
    count = struct.unpack_from('>H', vorg, 6)[0]
    if len(vorg) < 8 + count * 4:
        return None
    low = 0
    high = count
    while low < high:
        middle = (low + high) // 2
        index, origin = struct.unpack_from('>Hh', vorg, 8 + middle * 4)
        if index < glyph_id:
            low = middle + 1
        elif index > glyph_id:
            high = middle
        else:
            return float(origin)
    return default


@lru_cache(maxsize=1024)
def _vertical_glyph(char: str, family: str, weight: int, italic: bool) -> int:
    tables = _koharu_font_tables(family, weight, italic)
    if tables is None:
        return 0
    raw = tables[1]
    if not raw.supportsCharacter(ord(char)):
        return 0
    base = raw.glyphIndexesForString(char)[0]
    full = {'!': '！', '?': '？'}.get(char, char)
    if not raw.supportsCharacter(ord(full)):
        full = char
    glyph = raw.glyphIndexesForString(full)[0]
    if tables[0]:
        font = _metrics_font(family, 16., weight, italic)
        font.setFeature(QFont.Tag.fromString('vert'), 1)
        shaped = QTextLayout(full, font)
        shaped.beginLayout()
        line = shaped.createLine()
        line.setNumColumns(1)
        shaped.endLayout()
        for run in line.glyphRuns():
            if run.glyphIndexes():
                glyph = run.glyphIndexes()[0]
                break
    elif full in _VERTICAL_FORMS:
        alternate = raw.glyphIndexesForString(_VERTICAL_FORMS[full])[0]
        if alternate:
            glyph = alternate
    if glyph and glyph != base and not raw.pathForGlyph(glyph).isEmpty():
        return glyph
    return 0


@lru_cache(maxsize=4096)
def get_koharu_glyph_metrics(
    char: str, ffamily: str, size: float, weight: int, italic: bool, glyph_id: int = 0,
) -> Optional[KoharuGlyphMetrics]:
    """Return hmtx/vmtx advances and the control-point ink of one glyph."""
    if not char:
        return None
    tables = _koharu_font_tables(ffamily, weight, italic)
    if tables is None:
        return None
    _has_vert, vector_raw, units_per_em, hhea, _os2, hmtx, vhea, vmtx, vorg = tables
    if not glyph_id:
        glyphs = vector_raw.glyphIndexesForString(char[0])
        if not glyphs or not glyphs[0]:
            return None
        glyph_id = int(glyphs[0])
    horizontal_count = struct.unpack_from('>H', hhea, 34)[0]
    metric_index = min(glyph_id, max(0, horizontal_count - 1))
    if len(hmtx) < (metric_index + 1) * 4:
        return None
    horizontal_units = struct.unpack_from('>H', hmtx, metric_index * 4)[0]
    ascent_units, descent_units = struct.unpack_from('>hh', hhea, 4)
    pixel_size = float(pt2px(size))
    scale = pixel_size / units_per_em
    vector_size = float(vector_raw.pixelSize())
    vector_scale = pixel_size / vector_size
    vertical = _vertical_metric(vhea, vmtx, glyph_id)
    if vertical is None:
        vertical_units = float(ascent_units - descent_units)
    else:
        vertical_units, top_bearing = vertical
    ink = None
    y_max_units = None
    try:
        path = vector_raw.pathForGlyph(glyph_id)
        if not path.isEmpty():
            control = path.controlPointRect()
            if control.width() > 0.0 or control.height() > 0.0:
                # QPainterPath is y-down; Koharu's outline pen is y-up.
                ink = (
                    float(control.left()) * vector_scale,
                    float(control.right()) * vector_scale,
                    float(-control.bottom()) * vector_scale,
                    float(-control.top()) * vector_scale,
                )
                y_max_units = (
                    float(-control.top()) * units_per_em / vector_size
                )
    except (AttributeError, RuntimeError, TypeError):
        ink = None
    origin_units = _vorg_origin(vorg, glyph_id)
    if origin_units is None:
        origin_units = (
            (y_max_units + (top_bearing if vertical is not None else 0.0))
            if y_max_units is not None
            else float(ascent_units)
        )
    return KoharuGlyphMetrics(
        horizontal_advance=float(horizontal_units) * scale,
        vertical_advance=float(vertical_units) * scale,
        vertical_origin=float(origin_units) * scale,
        ink=ink,
    )


def clear_font_metrics_cache() -> None:
    """Discard metrics that may have been measured using a fallback font."""
    get_char_width.cache_clear()
    get_punc_rect.cache_clear()
    _vertical_glyph.cache_clear()
    _koharu_font_tables.cache_clear()
    get_koharu_font_metrics.cache_clear()
    get_koharu_glyph_metrics.cache_clear()


def _block_cursor_position(block: QTextBlock, cursor_position: int) -> int:
    layout = block.layout()
    if cursor_position < -1:
        if not layout.preeditAreaText():
            return -1
        # Qt encodes IME preedit cursor positions as -(preeditCursor + 2).
        return layout.preeditAreaPosition() - (cursor_position + 2)

    block_position = block.position()
    if block_position <= cursor_position < block_position + block.length():
        return cursor_position - block_position
    return -1


def font_point_size(font: QFont) -> float:
    # Imported HTML can specify CSS pixels. QFont then reports -1 points,
    # while QTextCharFormat.fontPointSize() reports zero as for inherited sizes.
    points = font.pointSizeF()
    return points if points > 0 else px2pt(font.pixelSize())


class CharFontFormat:
    def __init__(
        self,
        fcmt: QTextCharFormat,
        letter_spacing_fallback: float = 1.0,
    ) -> None:
        font = fcmt.font()
        self.font = font
        self.font_metrics = QFontMetricsF(font)
        self.letter_spacing = letter_spacing_value(
            fcmt,
            letter_spacing_fallback,
        )

    @cached_property
    def br(self) -> QRectF:
        # return get_punc_rect('啊', self.family, self.size, self.weight, self.font.italic())[1]
        _, br1 = get_punc_rect('啊', self.family, self.size, self.weight, self.font.italic())
        _, br2 = get_punc_rect('木', self.family, self.size, self.weight, self.font.italic())
        return QRectF(min(br1.left(), br2.left()), br2.top(), max(br1.right(), br2.right()) - min(br1.left(), br2.left()), br2.height())

    @cached_property
    def tbr(self) -> QRectF:
        # return get_punc_rect('啊', self.family, self.size, self.weight, self.font.italic())[0]
        br1, _ = get_punc_rect('啊', self.family, self.size, self.weight, self.font.italic())
        br2, _ = get_punc_rect('木', self.family, self.size, self.weight, self.font.italic())
        return QRectF(min(br1.left(), br2.left()), br2.top(), max(br1.right(), br2.right()) - min(br1.left(), br2.left()), br2.height())

    @cached_property
    def space_width(self) -> int:
        return get_char_width(' ', self.family, self.size, self.weight, self.font.italic())

    def punc_rect(self, punc: str, family: str = None) -> List[QRectF]:
        if family is None:
            family = self.family
        return get_punc_rect(punc, family, self.size, self.weight, self.font.italic())

    @property
    def family(self) -> str:
        return self.font.family()

    @property
    def weight(self) -> float:
        return self.font.weight()

    @property
    def size(self) -> float:
        return font_point_size(self.font)

    @property
    def em_px(self) -> float:
        """The face's em in layout pixels at the format's current point size."""
        return float(pt2px(self.size))

    def koharu_metrics(self) -> Optional[KoharuFontMetrics]:
        """Return the unhinted metrics used by Koharu's vertical arrangement."""
        return get_koharu_font_metrics(
            self.family, self.size, self.weight, self.font.italic(),
        )

    def koharu_glyph_metrics(self, char: str, glyph_id: int = 0) -> Optional[KoharuGlyphMetrics]:
        return get_koharu_glyph_metrics(
            char, self.family, self.size, self.weight, self.font.italic(), glyph_id,
        )

    def vertical_glyph(self, char: str) -> int:
        """A drawable vertical alternate in this face, or 0 for the base glyph."""
        return _vertical_glyph(char, self.family, self.weight, self.font.italic())


class DocumentFontSizes:
    """Original point sizes at Qt document positions, including blank paragraphs.

    An automatic fit can apply many ratios to a clone without accumulating
    rounding error or losing a range when Qt coalesces adjacent fragments.

    >>> callable(DocumentFontSizes.apply)
    True
    """

    def __init__(self, document: QTextDocument) -> None:
        self.ranges: list[tuple[int, int, float]] = []
        self.blocks: list[tuple[int, float]] = []
        block = document.firstBlock()
        while block.isValid():
            fmt = block.charFormat()
            if block.length() == 1 or fmt.fontPointSize() > 0 or fmt.hasProperty(QTextFormat.Property.FontPixelSize):
                self.blocks.append((block.position(), font_point_size(fmt.font())))
            iterator = block.begin()
            while not iterator.atEnd():
                fragment = iterator.fragment()
                size = font_point_size(fragment.charFormat().font())
                start = fragment.position()
                self.ranges.append((start, start + fragment.length(), size))
                iterator += 1
            block = block.next()

    def apply(self, cursor: QTextCursor, ratio: float) -> None:
        # Snapshotting above also avoids editing through a live Qt iterator.
        fmt = QTextCharFormat()
        for start, end, size in self.ranges:
            cursor.setPosition(start)
            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            fmt.setFontPointSize(round(size * ratio, 2))
            cursor.mergeCharFormat(fmt)
        for position, size in self.blocks:
            cursor.setPosition(position)
            fmt.setFontPointSize(round(size * ratio, 2))
            cursor.mergeBlockCharFormat(fmt)


class SceneTextLayout(QAbstractTextDocumentLayout):
    size_enlarged = Signal()
    def __init__(self, doc: QTextDocument, fontformat: FontFormat) -> None:
        super().__init__(doc)
        self.max_height = 0
        self.max_width = 0
        self.available_width = 0
        self.available_height = 0
        self.flow_profile = None
        self.flow_margin: Optional[float] = None
        self.koharu_box = False
        self.koharu_active = False
        self.allow_frame_growth = True
        self.koharu_plan = None
        self.koharu_plan_override = None
        self.flow_slots: List[QRectF] = []
        self.flow_line = 0
        self.flow_overflow = False
        self.flow_vertical = False
        self.flow_axis = 0.
        self.flow_step = 1.
        self.flow_ink: Optional[QRectF] = None
        self.flow_breaks: Optional[List[int]] = None
        self.flow_actual_ends: List[int] = []
        self.line_spacing = fontformat.line_spacing
        self.letter_spacing = fontformat.letter_spacing
        self.linespacing_type = fontformat.line_spacing_type
        self.fontformat = fontformat
        self.render_delegate = None
        self.layout_generation = 0
        self.render_failure_handler = None
        self.defer_cursor_paint = False
        self.deferred_cursor_position = -1
        # Installed only for one native paint call while effects capture Qt's
        # authoritative selection/IME context; the renderer clears it in
        # finally before returning to the event loop.
        self.paint_context_observer: Optional[
            Callable[[QAbstractTextDocumentLayout.PaintContext], None]
        ] = None
        self.publishing_size_enlargement = False
        # QWidgetTextControl routes its mouse and drag hit tests through this
        # layout.  Nonlinear visual effects can therefore restore source
        # coordinates here without replacing Qt's editing state machine.
        self.input_point_mapper = None

        self.x_offset_lst = []
        self.y_offset_lst = []

        self.block_charfmt_lst = []
        self.block_qcharfmt_lst = []
        self.block_ideal_width = []
        self.need_ideal_width = False
        self.block_ideal_height = []
        self.need_ideal_height = False
        self._block_fragment_ends: List[List[int]] = []
        self._max_font_size = -1

        self.foreground_pixmap: QPixmap = None
        self.relayout_on_changed = True

        # Effect padding is derived layout state, not rich-text content.
        # QTextDocument margins create undo entries in supported Qt bindings.
        self._effect_padding = max(0.0, float(doc.documentMargin()))

        # relative bottom/right
        self.shrink_height = 0 
        self.shrink_width = 0

        # The upstream vertical-stroke renderer clones a document and reuses
        # the already-computed draw offsets.  Keep that neutral-state path
        # intact; feature rendering only replaces it while Glyph Slant is
        # active.
        self._is_painting_stroke = False
        self._draw_offset = []
        self.text_padding = 0

    def _observe_paint_context(
        self,
        context: QAbstractTextDocumentLayout.PaintContext,
    ) -> None:
        observer = self.paint_context_observer
        if observer is not None:
            observer(context)

    def layout_letter_spacing(self) -> float:
        """Return semantic tracking as seen by the active layout mode."""
        return 1.0 if self.koharu_active else self.letter_spacing

    @property
    def has_flow(self) -> bool:
        """Box placement uses slots without turning on the bubble editing tools."""
        return self.flow_profile is not None or self.koharu_plan is not None

    def koharu_margin(self) -> float:
        from ballontranslator.utils.config import pcfg

        if self.koharu_box:
            return 0.
        return self.flow_margin if self.flow_margin is not None else pcfg.bubble_margin_ratio

    def set_block_flow(self, block: 'TextBlock', profile: Optional['BubbleProfile']) -> None:
        """Bind the current room, including a transient contour while dragging."""
        from .koharu_layout import koharu_box

        self.flow_profile = profile
        self.flow_margin = block.bubble_margin if profile is not None else None
        self.koharu_box = koharu_box(block)

    def copy_flow_from(self, source: 'SceneTextLayout') -> None:
        """Effect clones use the live slots and the same tracking and margin rules."""
        self.flow_profile = source.flow_profile
        self.flow_margin = source.flow_margin
        self.koharu_box = source.koharu_box
        self.koharu_plan_override = source.koharu_plan
        self._draw_offset = source._draw_offset
        self.setMaxSize(source.max_width, source.max_height, False)

    def uses_koharu(self) -> bool:
        from .koharu_layout import koharu_eligible

        return (self.flow_profile is not None or self.koharu_box) and koharu_eligible(self.document())

    def _prepare_koharu_letter_spacing_formats(
        self,
        block: QTextBlock,
    ) -> None:
        """Neutralize native Qt tracking without editing document formats."""
        layout = block.layout()
        previous = layout.formats()
        formats = [
            entry for entry in previous
            if not bool(entry.format.property(
                KOHARU_LETTER_SPACING_FORMAT_PROPERTY
            ))
        ]
        changed = len(formats) != len(previous)
        if not self.koharu_active:
            if changed:
                layout.setFormats(formats)
            return
        block_number = block.blockNumber()
        ends = self._block_fragment_ends[block_number]
        source_formats = self.block_qcharfmt_lst[block_number]
        vertical = bool(self.fontformat.vertical)
        start = 0
        for end, source in zip(ends, source_formats):
            length = end - start
            if length <= 0:
                continue
            neutral = QTextCharFormat()
            neutral.setProperty(AnnotationProperty.LETTER_SPACING, 1.0)
            if source.hasProperty(
                AnnotationProperty.FONT_VARIANT_LIGATURES
            ):
                neutral.setProperty(
                    AnnotationProperty.FONT_VARIANT_LIGATURES,
                    source.property(
                        AnnotationProperty.FONT_VARIANT_LIGATURES
                    ),
                )
            if FONT_FEATURES_AVAILABLE:
                features = source.fontFeatures()
                if features:
                    neutral.setFontFeatures(features)
            sync_native_ligature_shaping(neutral, vertical=vertical)
            # Clearing a property on an overlay exposes the authored value
            # beneath it. Override it explicitly, including horizontal text.
            neutral.setFontLetterSpacingType(QFont.SpacingType.PercentageSpacing)
            neutral.setFontLetterSpacing(100.)
            neutral.setProperty(
                KOHARU_LETTER_SPACING_FORMAT_PROPERTY, True
            )
            entry = QTextLayout.FormatRange()
            entry.start = start
            entry.length = length
            entry.format = neutral
            formats.append(entry)
            start = end
            changed = True
        if changed:
            layout.setFormats(formats)

    def source_cursor_rect(self, cursor_position: int):
        """Return a layout-owned caret rectangle, or defer to Qt.

        Horizontal layout uses Qt's native cursor geometry. Vertical layout
        overrides this because its caret is horizontal.

        >>> SceneTextLayout.source_cursor_rect(None, 0) is None
        True
        """
        return None

    def annotation_ink_bounds(self) -> QRectF:
        """Return annotation paint overflow without changing layout bounds."""
        return QRectF()

    def base_ink_bounds(self) -> QRectF:
        """Return layout-owned base-text paint overflow, when required."""
        return QRectF()

    def _begin_layout_generation(self):
        self.layout_generation += 1

    def _emit_size_enlarged(self) -> None:
        """Publish a resize without exposing half-settled paint geometry."""
        self.publishing_size_enlargement = True
        try:
            self.size_enlarged.emit()
        finally:
            self.publishing_size_enlargement = False

    def map_input_point(self, point: QPointF) -> QPointF:
        mapper = self.input_point_mapper
        return QPointF(point) if mapper is None else mapper(QPointF(point))

    def _report_render_failure(self, error, effect_pass=False):
        handler = self.render_failure_handler
        if handler is not None:
            handler(error, effect_pass)

    def profile_for_shape(self, shape: Optional[BubbleShape]) -> Optional['BubbleProfile']:
        from .bubble_layout import BubbleProfile

        if shape is None:
            return None
        if self.flow_profile is not None and self.flow_profile.shape == shape:
            return self.flow_profile
        return BubbleProfile(shape)

    def flow_layout_passes(self, vertical: bool = False) -> Iterator[None]:
        """Try contour bands until Qt consumes the document inside them.

        >>> callable(SceneTextLayout.flow_layout_passes)
        True
        """
        from .bubble_layout import BubbleFlow, measure_flow_units
        from .koharu_layout import koharu_flow_plan

        self.flow_overflow = False
        self.flow_breaks = None
        self.flow_ink = None
        self.flow_vertical = vertical
        self.koharu_plan = plan = koharu_flow_plan(self, vertical)
        if plan is not None:
            self.flow_slots = plan.slots
            self.flow_axis = plan.axis
            self.flow_breaks = plan.breaks
            self.flow_line = 0
            self.flow_actual_ends = []
            self.flow_overflow = plan.overflowed
            self.flow_step = plan.pitch or 1.0
            yield
            return
        if self.flow_profile is None:
            self.flow_slots = []
            self.flow_actual_ends = []
            yield
            return
        if not vertical:
            ink = QRectF()
            block = self.document().firstBlock()
            while block.isValid():
                fragments = block.begin()
                for cfmt in self.block_charfmt_lst[block.blockNumber()]:
                    ink = ink.united(cfmt.font_metrics.tightBoundingRect(fragments.fragment().text()))
                    fragments += 1
                block = block.next()
            if not ink.isEmpty():
                self.flow_ink = ink
        # Match layoutBlock's tight column ink; ordinary font bounds can be
        # narrower on CoreText and falsely reject every candidate font size.
        metrics = self.block_ideal_height
        if vertical:
            metrics = [fmt.tbr.width() for formats in self.block_charfmt_lst for fmt in formats]
        elif self.flow_ink is not None:
            metrics = [self.flow_ink.height()]
        extent = max(max(metrics, default=self.max_font_size(to_px=True)), 1.) + .5
        formats = [fmt for block_formats in self.block_qcharfmt_lst for fmt in block_formats]
        if any(fmt.hasProperty(AnnotationProperty.RUBY_TEXT) for fmt in formats):
            extent += self.max_font_size(to_px=True) * .75 + 2.
        if any(emphasis_values(fmt)[0] != 'none' for fmt in formats):
            extent += self.max_font_size(to_px=True) * .5
        # Ink, not the interline leading, is constrained by the bubble edge.
        block = self.document().firstBlock()
        step = extent
        while block.isValid():
            spacing, kind = self.block_line_spacing(block)
            step = max(step, self.calculate_line_spacing(extent, spacing, kind))
            block = block.next()
        self.flow_step = step
        flow = BubbleFlow(self, extent)
        # The first Qt pass both handles single lines and shapes the units for
        # all later plans. Keep an editable band even if no margin can fit.
        self.flow_slots, self.flow_axis = flow.bands(1)
        self.flow_line = 0
        self.flow_actual_ends = []
        self.flow_overflow = flow.remaining < 0
        yield
        if not self.flow_overflow and self.flow_line == 1:
            return
        if flow.maximum == 1 or self.document().isEmpty():
            self.flow_overflow = True
            return

        units = measure_flow_units(self, vertical)
        # Native Qt widths can differ from summed advances. Check the best
        # measured plan first and try alternatives if shaping disagrees.
        for plan in flow.ranked_plans(units, self.flow_axis):
            self.flow_slots, self.flow_axis, self.flow_breaks = plan.slots, plan.axis, plan.ends
            self.flow_line = 0
            self.flow_actual_ends = []
            self.flow_overflow = False
            yield
            if not self.flow_overflow and self.flow_actual_ends == self.flow_breaks:
                return

        # Keep native shaping for Ruby/bidi, long documents and continuation
        # rows. If Qt rejects every measured plan, retain an editable wrap.
        self.flow_breaks = None
        for count in range(2, flow.maximum + 1):
            self.flow_slots, self.flow_axis = flow.bands(count)
            self.flow_line = 0
            self.flow_actual_ends = []
            self.flow_overflow = False
            yield
            if not self.flow_overflow and self.flow_line == count:
                if units:
                    legal = {unit.end for unit in units if unit.breakable}
                    self.flow_overflow = not legal.issuperset(self.flow_actual_ends)
                return
        self.flow_overflow = True

    def _flow_anchor(self, used: Sequence[float]) -> float:
        from .bubble_layout import flow_anchor

        vertical = self.flow_vertical
        alignment = TextAlignment(self.fontformat.vertical_alignment if vertical else self.fontformat.alignment)
        anchor, overflow = flow_anchor(self.flow_slots, self.flow_axis, used, vertical, alignment)
        self.flow_overflow |= overflow
        return anchor + self._effect_padding

    def flow_rect(self, index: int) -> QRectF:
        if index >= len(self.flow_slots):
            self.flow_overflow = True
            # Overset remains editable in successive rows/columns, rather
            # than stacking every exhausted line at the frame origin.
            last = self.flow_slots[-1]
            distance = (index - len(self.flow_slots) + 1) * self.flow_step
            if self.flow_vertical:
                return QRectF(last.left() - distance, 0, last.width(), max(1., self.available_height))
            if last.width() >= 1.:
                return last.translated(0., distance)
            return QRectF(0, last.top() + distance, max(1., self.available_width), last.height())
        rect = self.flow_slots[index]
        if rect.width() < 1 or rect.height() < 1:
            self.flow_overflow = True
        return rect

    def setMaxSize(self, max_width: int, max_height: int, relayout=True):
        self.max_height = max_height
        self.max_width = max_width
        doc_margin = self._effect_padding * 2
        self.available_width = max(max_width -  doc_margin, 0)
        self.available_height = max(max_height - doc_margin, 0)
        if relayout:
            self.reLayoutForResize()

    def reLayoutForResize(self):
        self.reLayout()

    def block_line_spacing(
        self,
        block: QTextBlock,
    ) -> tuple[float, LineSpacingType]:
        return line_spacing_values(
            block.blockFormat(),
            self.line_spacing,
            self.linespacing_type,
        )

    def calculate_line_spacing(
        self,
        size: float,
        line_spacing: float = 1,
        linespacing_type: Optional[LineSpacingType] = None,
    ) -> float:
        if linespacing_type is None:
            linespacing_type = self.linespacing_type
        if linespacing_type == LineSpacingType.Proportional:
            return line_spacing * size
        elif linespacing_type == LineSpacingType.Distance:
            return line_spacing * 10 + size
        else:
            raise Exception(f'Invalid line spacing type: {linespacing_type}')

    def identity_linespacing(
        self,
        linespacing_type: Optional[LineSpacingType] = None,
    ) -> float:
        if linespacing_type is None:
            linespacing_type = self.linespacing_type
        if linespacing_type == LineSpacingType.Proportional:
            return 1.
        elif linespacing_type == LineSpacingType.Distance:
            return 0.
        else:
            raise Exception(f'Invalid line spacing type: {linespacing_type}')

    def blockBoundingRect(self, block: QTextBlock) -> QRectF:
        if not block.isValid():
            return QRectF()
        br = block.layout().boundingRect()
        rect = QRectF(0, 0, br.width(), br.height())
        return rect

    def setEffectPadding(self, padding):
        self._effect_padding = max(0.0, float(padding))
        doubled_margin = self._effect_padding * 2
        self.max_height = doubled_margin + self.available_height
        self.max_width = doubled_margin + self.available_width

    def effectPadding(self) -> float:
        return self._effect_padding

    def documentSize(self) -> QSizeF:
        return QSizeF(self.max_width, self.max_height)

    def pageCount(self) -> int:
        return 1

    def frameBoundingRect(self, frame: QTextFrame) -> QRectF:
        return QRectF(
            0,
            0,
            max(self.document().pageSize().width(), self.max_width),
            2147483647,
        )

    def documentChanged(self, position: int, charsRemoved: int, charsAdded: int) -> None:
        if not self.relayout_on_changed:
            return
        self.reLayoutEverything()
        
    def reLayoutEverything(self) -> None:
        """Rebuild format metrics and their UTF-16 index before placing text.

        >>> callable(SceneTextLayout.reLayoutEverything)
        True
        """
        self._max_font_size = -1
        block = self.document().firstBlock()
        self.block_charfmt_lst = []
        self.block_qcharfmt_lst = []
        self.block_ideal_width = []
        self.block_ideal_height = []
        self._block_fragment_ends = []
        # Qt interns formats within a document. Reuse their read-only metrics
        # only in this rebuild, so font and layout changes cannot leave stale
        # measurements behind across generations.
        format_metrics = {}
        self.koharu_active = self.uses_koharu()
        vertical = bool(self.fontformat.vertical)
        while block.isValid():
            charfmt_lst, qcharfmt_lst, ideal_width, char_idx = [], [], -1, 0
            ideal_height = 0
            fragment_ends = []
            it = block.begin()
            while not it.atEnd():
                fragment = it.fragment()
                format_index = fragment.charFormatIndex()
                metrics = format_metrics.get(format_index)
                if metrics is None:
                    fcmt = fragment.charFormat()
                    if self.koharu_active:
                        fcmt = normalized_koharu_char_format(
                            fcmt, vertical=vertical
                        )
                    cfmt = CharFontFormat(
                        fcmt,
                        self.layout_letter_spacing(),
                    )
                    width = cfmt.br.width() if self.need_ideal_width else -1
                    height = (
                        cfmt.punc_rect('木fg')[0].height()
                        if self.need_ideal_height else 0
                    )
                    metrics = cfmt, QTextCharFormat(fcmt), cfmt.size, width, height
                    format_metrics[format_index] = metrics
                cfmt, qfmt, size, width, height = metrics
                charfmt_lst.append(cfmt)
                qcharfmt_lst.append(qfmt)
                if size > self._max_font_size:
                    self._max_font_size = size

                if self.need_ideal_width:
                    if ideal_width < width:
                        ideal_width = width

                if self.need_ideal_height:
                    if ideal_height < height:
                        ideal_height = height

                # Qt fragment lengths are UTF-16 units, not Python characters.
                # Store one exclusive end per format run, not one dict entry
                # per unit. Rebuild with the metrics for this generation.
                char_idx += fragment.length()
                fragment_ends.append(char_idx)
                it += 1

            self.block_charfmt_lst.append(charfmt_lst)
            self.block_qcharfmt_lst.append(qcharfmt_lst)
            self.block_ideal_width.append(ideal_width)
            self.block_ideal_height.append(ideal_height)
            self._block_fragment_ends.append(fragment_ends)
            block = block.next()
        self.reLayout()

    def max_font_size(self, to_px=False) -> float:
        fs = self._max_font_size if self._max_font_size > 0 else font_point_size(self.document().defaultFont())
        if to_px:
            fs = pt2px(fs)
        return fs

    def minSize(self):
        return (self.shrink_height + self.text_padding, self.shrink_width + self.text_padding)
    
    def get_char_fontfmt(
        self, block_number: int, char_idx: int
    ) -> Optional[CharFontFormat]:
        ends = self._block_fragment_ends[block_number]
        if not ends or ends[-1] == 0:
            return None
        if char_idx < 0 or char_idx >= ends[-1]:
            # Preserve the existing last-character fallback during IME preedit.
            char_idx = ends[-1] - 1
        frag_idx = bisect_right(ends, char_idx)
        return self.block_charfmt_lst[block_number][frag_idx]

    def largest_font_format(
        self, block_number: int, start: int, end: int
    ) -> Optional[CharFontFormat]:
        """Find the first largest font in a line without visiting each unit.

        Seed the unclipped start so IME fallback wins equal-size ties. The strict
        size comparison also preserves the fallback for fonts without point sizes.

        >>> callable(SceneTextLayout.largest_font_format)
        True
        """
        if end <= start:
            return None
        first = self.get_char_fontfmt(block_number, start)
        if first is None:
            return None
        best = None
        best_size = -1
        first_size = first.size
        if first_size > best_size:
            best, best_size = first, first_size
        ends = self._block_fragment_ends[block_number]
        position = max(0, start)
        limit = min(end, ends[-1])
        index = bisect_right(ends, position)
        formats = self.block_charfmt_lst[block_number]
        while position < limit:
            run_end = ends[index]
            if run_end > position:
                candidate = formats[index]
                size = candidate.size
                if size > best_size:
                    best, best_size = candidate, size
                position = run_end
            index += 1
        return best

    def fragment_format_ranges(
        self,
        block_number: int,
        start: int,
        end: int,
    ) -> Tuple[Tuple[int, int, QTextCharFormat], ...]:
        """Return intersecting formats by run, independent of character count.

        Lookup takes O(log F + K) for F runs and K overlapping runs.

        >>> callable(SceneTextLayout.fragment_format_ranges)
        True
        """
        ends = self._block_fragment_ends[block_number]
        if not ends or end <= start:
            return ()
        start = max(0, start)
        end = min(end, ends[-1])
        if end <= start:
            return ()
        ranges = []
        fragment_index = bisect_right(ends, start)
        formats = self.block_qcharfmt_lst[block_number]
        while ends[fragment_index] < end:
            run_end = ends[fragment_index]
            if run_end > start:
                ranges.append((start, run_end, formats[fragment_index]))
                start = run_end
            fragment_index += 1
        ranges.append((start, end, formats[fragment_index]))
        return tuple(ranges)
