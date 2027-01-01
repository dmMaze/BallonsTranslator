from bisect import bisect_right
from functools import cached_property, lru_cache
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple, TYPE_CHECKING

from qtpy.QtCore import QPointF, QRectF, Signal, QSizeF, Qt
from qtpy.QtGui import (
    QAbstractTextDocumentLayout,
    QFont,
    QFontMetricsF,
    QPainterPath,
    QPixmap,
    QRawFont,
    QTextBlock,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextFrame,
)

from ballontranslator.utils.fontformat import FontFormat, LineSpacingType, TextAlignment, pt2px, px2pt
from ballontranslator.utils.bubble_shape import BubbleShape
from .font_family import qfont_with_family
from .annotations import AnnotationProperty, emphasis_values, letter_spacing_value, line_spacing_values

if TYPE_CHECKING:
    from .bubble_layout import BubbleProfile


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


def clear_font_metrics_cache() -> None:
    """Discard metrics that may have been measured using a fallback font."""
    get_char_width.cache_clear()
    get_punc_rect.cache_clear()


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
    overhang_changing = Signal()

    def __init__(self, doc: QTextDocument, fontformat: FontFormat) -> None:
        super().__init__(doc)
        self.max_height = 0
        self.max_width = 0
        self.available_width = 0
        self.available_height = 0
        self.flow_profile = None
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
        self.native_ink = QPainterPath()
        self.base_ink = QPainterPath()
        self._base_ink_bounds = QRectF()
        self.annotation_ink = QPainterPath()
        self._annotation_ink_bounds = QRectF()
        self._ink_change_prepared = False
        self._emphasis_blocks: set[int] = set()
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
        self.native_mouse_input = False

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
        """Return the cached bounds of base lines with non-native orientation."""
        return QRectF(self._base_ink_bounds)

    def prepare_ink_change(self) -> None:
        """Invalidate the old scene bounds once, before replacing either ink cache."""
        if not self._ink_change_prepared:
            self._ink_change_prepared = True
            self.overhang_changing.emit()

    @staticmethod
    def _ink_path(areas: Iterable[QRectF]) -> QPainterPath:
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)
        for ink in areas:
            if not ink.isEmpty():
                path.addRect(ink)
        return path

    def _set_annotation_ink(self, areas: Iterable[QRectF]) -> None:
        self.annotation_ink = self._ink_path(areas)
        self._annotation_ink_bounds = self.annotation_ink.boundingRect()

    def _set_native_ink(
        self,
        areas: Iterable[QRectF],
        base: Optional[Iterable[QRectF]] = None,
    ) -> None:
        """Track native ink by line so gaps between rows stay transparent to clicks.

        >>> callable(SceneTextLayout._set_native_ink)
        True
        """
        path = self._ink_path(areas)
        base_path = (
            None
            if base is None
            else self._ink_path((base,) if isinstance(base, QRectF) else base)
        )
        previous, current = self.native_ink.boundingRect(), path.boundingRect()
        if base_path is not None:
            base_bounds = base_path.boundingRect()
            previous = previous.united(self._base_ink_bounds)
            current = current.united(base_bounds)
        if previous != current:
            # Match the geometry controller: the raster guard is only added
            # after ink crosses the logical frame.
            frame = QRectF(
                self._effect_padding, self._effect_padding,
                self.available_width, self.available_height,
            )
            if not frame.contains(previous.united(current)):
                self.prepare_ink_change()
        if base_path is not None:
            self.base_ink = base_path
            self._base_ink_bounds = base_bounds
        self.native_ink = path
        self._ink_change_prepared = False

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

        self._emphasis_blocks.clear()
        self.flow_overflow = False
        self.flow_breaks = None
        self.flow_ink = None
        if self.flow_profile is None:
            self.flow_slots = []
            yield
            return
        self.flow_vertical = vertical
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

        limit = flow.inline - 2 * flow.inset if vertical else float('inf')
        units = measure_flow_units(self, vertical, limit)
        # Native Qt widths can differ from summed advances. Check the best
        # measured plan first and try alternatives if shaping disagrees.
        for plan in flow.ranked_plans(units, self.flow_axis):
            self.flow_slots, self.flow_axis, self.flow_breaks = plan.slots, plan.axis, plan.ends
            self.flow_line = 0
            self.flow_actual_ends = []
            self.flow_overflow = False
            yield
            if not self.flow_overflow and self.flow_actual_ends == self.flow_breaks:
                self.flow_overflow = any(unit.split_word for unit in units)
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
                    cfmt = CharFontFormat(fcmt, self.letter_spacing)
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
