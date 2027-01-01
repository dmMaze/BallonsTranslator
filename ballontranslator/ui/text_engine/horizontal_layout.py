from typing import Iterator, List, NamedTuple, Optional, Tuple

from qtpy.QtCore import QPointF, QRectF, QSizeF, Qt
from qtpy.QtGui import (
    QAbstractTextDocumentLayout,
    QFont,
    QPainter,
    QPalette,
    QTextBlock,
    QTextDocument,
    QTextLayout,
    QTextLine,
    QTextOption,
    QTextFormat,
    QTransform,
)

from ballontranslator.utils import shared as C
from ballontranslator.utils.fontformat import FontFormat, LineSpacingType, TextAlignment
from .layout import (
    SceneTextLayout,
    _block_cursor_position,
    get_punc_rect,
    paint_context_without_selection_ranges,
    selection_segments_excluding,
)
from .rendering.emphasis import (
    draw_emphasis_marks,
    emphasis_ink_bounds,
    emphasis_margins,
)
from .rendering.indexing import (
    _document_offset,
    visible_formats,
    _grapheme_ranges,
    _utf16_length,
    _utf16_slice,
)
from .rendering.glyph import draw_slanted_line
from .rendering.native_document import line_glyph_bounds
from .rendering.native_paint import draw_native_layout
from .rendering.ruby import (
    RubyBlockMetrics,
    RubyPlacement,
    RubyUnitMetrics,
    draw_ruby_placement,
    prepare_horizontal_ruby_layout,
    protect_horizontal_ruby_wrap,
    ruby_placement,
    ruby_side_margins,
)


class _PlainLineLayout(NamedTuple):
    """Retain placement inputs, never a QTextLine that Qt may invalidate."""

    key: tuple
    height: float
    dy: float
    advance: float
    width: float
    ink: QRectF


class HorizontalTextDocumentLayout(SceneTextLayout):

    def __init__(self, doc: QTextDocument, fontformat: FontFormat):
        super().__init__(doc, fontformat)
        self.need_ideal_height = True
        # QTextLayout hangs overflowing trailing spaces on their preceding
        # line. Keep their document positions, but give only those spaces
        # derived continuation-row geometry for editing and box growth.
        self._space_rows = []
        self._relocated_spaces = []
        # Overrides for relocated spaces and clamped glyph edges only.
        self._caret_rects: dict[int, QRectF] = {}
        self._cursor_update_rect = QRectF()
        self._ruby_metrics: List[RubyBlockMetrics] = []
        self._preedit_block: Optional[int] = None
        self._annotation_ink_bounds = QRectF()
        self._plain_line_cache: dict[int, _PlainLineLayout] = {}
        self._plain_line_context: Optional[tuple] = None

    def _plain_line_key(self, block: QTextBlock, text: str) -> tuple:
        number = block.blockNumber()
        return (
            QTextBlock(block), block.revision(), text,
            block.blockFormat(), block.charFormat(),
            QFont(block.layout().font()),
            tuple(self.block_qcharfmt_lst[number]),
            tuple(self._block_fragment_ends[number]),
        )

    def invalidate_native_metrics(self) -> None:
        """Discard placement retained before a native font metric change."""
        self._plain_line_cache.clear()
        self.reLayoutEverything()

    def _reuse_plain_line(
        self, block: QTextBlock, text: str, text_length: int,
    ) -> bool:
        """Reposition an unchanged native line with the original arithmetic.

        >>> callable(HorizontalTextDocumentLayout._reuse_plain_line)
        True
        """
        cached = self._plain_line_cache.get(block.blockNumber())
        if cached is None or self.render_delegate is not None or self.flow_profile is not None:
            return False
        layout = block.layout()
        if (
            layout.lineCount() != 1 or layout.preeditAreaText()
            or layout.formats() or cached.key != self._plain_line_key(block, text)
        ):
            return False
        line = layout.lineAt(0)
        if not line.isValid() or line.textStart() != 0 or line.textLength() != text_length:
            return False

        self._ruby_metrics.append(RubyBlockMetrics.empty())
        self._space_rows.append([])
        self._relocated_spaces.append({})
        margin = self._effect_padding
        if block == self.document().firstBlock():
            self.x_offset_lst = []
            self.y_offset_lst = []
            y_offset = margin
        else:
            y_offset = self.y_offset_lst[-1]
            if self._last_row_advance is not None:
                y_offset += cached.advance - self._last_row_advance
        # Do not translate the previous position: repeated fractional offsets
        # would accumulate Qt's fixed-point rounding across document changes.
        line.setPosition(QPointF(margin, y_offset + cached.dy))
        self.shrink_height = max(
            cached.height + y_offset - margin, self.shrink_height,
        )
        if block.blockNumber() == self.document().blockCount() - 1:
            self.text_padding = max(self.text_padding, cached.height / 2)
        self.y_offset_lst.append(y_offset + cached.advance)
        self._last_row_advance = cached.advance
        self.shrink_width = max(cached.width, self.shrink_width)
        return True

    @staticmethod
    def _cursor_x(line: QTextLine, position: int) -> float:
        value = line.cursorToX(position)
        if isinstance(value, (tuple, list)):
            value = value[0]
        return float(value)

    @classmethod
    def _cursor_span(
        cls,
        line: QTextLine,
        start: int,
        end: int,
    ) -> Tuple[float, float]:
        positions = [
            cls._cursor_x(line, position)
            for position in range(start, end + 1)
        ]
        if not positions:
            return 0.0, 0.0
        return min(positions), max(positions)

    @staticmethod
    def _row_left(
        content_left: float,
        available_width: float,
        row_width: float,
        alignment: Qt.AlignmentFlag,
    ) -> float:
        if alignment & Qt.AlignmentFlag.AlignHCenter:
            return content_left + (available_width - row_width) / 2
        if alignment & Qt.AlignmentFlag.AlignRight:
            return content_left + available_width - row_width
        return content_left

    @staticmethod
    def _line_space_alignment_shift(
        space_width: float,
        alignment: Qt.AlignmentFlag,
        right_to_left: bool,
    ) -> float:
        if alignment & Qt.AlignmentFlag.AlignHCenter:
            return space_width / 2 if right_to_left else -space_width / 2
        if alignment & Qt.AlignmentFlag.AlignRight:
            return 0.0 if right_to_left else -space_width
        return space_width if right_to_left else 0.0

    def _trailing_space_layout(
        self,
        block: QTextBlock,
        line: QTextLine,
        text: str,
    ) -> Tuple[int, List[Tuple[int, float]], Optional[float]]:
        """Return the content end, relocated spaces and any pre-suffix advance.

        Qt preserves the positions of hanging spaces but clamps their cursor
        advances to the line edge. Normal single U+0020 soft-wrap separators
        keep Qt's native geometry. Overflowing multiple or terminal U+0020
        spaces receive derived continuation-row geometry.

        >>> callable(HorizontalTextDocumentLayout._trailing_space_layout)
        True
        """
        line_start = line.textStart()
        line_length = line.textLength()
        line_end = line_start + line_length

        text_layout = block.layout()
        preedit_text = text_layout.preeditAreaText()
        preedit_start = text_layout.preeditAreaPosition()

        # A line extending past preedit_start can contain transient UTF-16
        # units absent from the committed block text and format tables.
        # Equality is safe: that line ends immediately before the insertion.
        if preedit_text and line_end > preedit_start:
            return line_end, [], None

        # Keep a final safety net for transient layout positions even when
        # the binding does not expose matching preedit metadata.
        if line_end > _utf16_length(text):
            return line_end, [], None

        line_text = _utf16_slice(text, line_start, line_length)
        suffix_length = len(line_text) - len(line_text.rstrip(' '))
        if suffix_length == 0 or self.available_width <= 0:
            return line_end, [], None

        line_content = line_text[:-suffix_length]
        suffix_start = line_start + _utf16_length(line_content)
        # At an exact insertion boundary, preedit is visually next even
        # though it has not been committed to block.text().
        next_character = (
            _utf16_slice(preedit_text, 0, 1)
            if preedit_text and line_end == preedit_start
            else _utf16_slice(text, line_end, 1)
        )
        if (
            suffix_length == 1
            and bool(line_content)
            and not line_content[-1].isspace()
            and bool(next_character)
            and not next_character.isspace()
        ):
            # This is a normal word separator retained by Qt at a soft wrap,
            # not overflowing trailing whitespace that needs relocation.
            # An inherited synthetic row can still merge into this line;
            # suffix_start keeps the hanging separator out of its width.
            return suffix_start, [], None

        cursor_left, cursor_right = self._cursor_span(
            line, line_start, suffix_start
        )
        base_advance = cursor_right - cursor_left

        spaces = []
        fitted_width = 0.0
        fit_count = 0
        overflow_started = False
        block_number = block.blockNumber()
        for position in range(suffix_start, suffix_start + suffix_length):
            char_format = self.get_char_fontfmt(block_number, position)
            if char_format is None:
                break
            width = max(
                0.0,
                float(char_format.font_metrics.horizontalAdvance(' ')),
            )
            spaces.append((position, width))
            if (
                not overflow_started
                and base_advance + fitted_width + width
                <= line.width() + 1e-6
            ):
                fitted_width += width
                fit_count += 1
            else:
                overflow_started = True

        if not spaces:
            return suffix_start, [], None

        alignment = text_layout.textOption().alignment()

        # Qt sometimes includes fitting terminal spaces in naturalTextWidth(),
        # but excludes the identical suffix when another word follows. Shift
        # only the width Qt did not already use for paragraph alignment.
        native_space_width = min(
            fitted_width,
            max(0.0, line.naturalTextWidth() - base_advance),
        )
        extra_aligned_width = max(0.0, fitted_width - native_space_width)
        # A trailing separator does not lengthen a bubble line. Keep its Qt
        # cells attached when aligning the preceding visible content.
        hanging = self.flow_profile is not None and bool(line_content)
        if hanging:
            extra_aligned_width = -native_space_width
        if abs(extra_aligned_width) > 1e-6:
            position = line.position()
            position.setX(
                position.x()
                + self._line_space_alignment_shift(
                    extra_aligned_width,
                    alignment,
                    block.textDirection() == Qt.LayoutDirection.RightToLeft,
                )
            )
            line.setPosition(position)
        return suffix_start + fit_count, spaces[fit_count:], base_advance if hanging else None

    def _append_space_rows(
        self,
        block: QTextBlock,
        spaces: List[Tuple[int, float]],
        y_offset: float,
        fallback_height: float,
        line_spacing: float,
        line_spacing_type: LineSpacingType,
    ) -> Tuple[
        float,
        Optional[Tuple[QRectF, List[Tuple[int, QRectF]], bool]],
    ]:
        if not spaces:
            return y_offset, None

        block_number = block.blockNumber()
        alignment = block.layout().textOption().alignment()
        right_to_left = (
            block.textDirection() == Qt.LayoutDirection.RightToLeft
        )
        block_rows = self._space_rows[block_number]
        start = 0
        while start < len(spaces):
            content_left = self._effect_padding
            available_width = self.available_width
            if self.flow_profile is not None:
                slot = self.flow_rect(self.flow_line)
                content_left += slot.left()
                available_width = slot.width()
                y_offset = self._effect_padding + slot.top()
            end = start + 1
            row_width = spaces[start][1]
            while end < len(spaces) and row_width + spaces[end][1] <= available_width + 1e-6:
                row_width += spaces[end][1]
                end += 1
            row_spaces = spaces[start:end]
            start = end
            if self.flow_profile is not None:
                self._flow_widths.append(row_width)
                self.flow_line += 1
            # The native line height already uses the largest fragment in its
            # complete text range, including the relocated suffix.
            row_height = fallback_height
            row_left = self._row_left(
                content_left,
                available_width,
                row_width,
                alignment,
            )
            row_rect = QRectF(
                content_left,
                y_offset,
                available_width,
                row_height,
            )
            cells = []
            cursor_x = row_left + row_width if right_to_left else row_left
            self._caret_rects[
                block.position() + row_spaces[0][0]
            ] = QRectF(cursor_x - 0.5, y_offset, 1.0, row_height)
            for position, width in row_spaces:
                if right_to_left:
                    cursor_x -= width
                    cell_left = cursor_x
                    caret_x = cursor_x
                else:
                    cell_left = cursor_x
                    cursor_x += width
                    caret_x = cursor_x
                cell_rect = QRectF(
                    cell_left,
                    y_offset,
                    width,
                    row_height,
                )
                cells.append((position, cell_rect))
                self._caret_rects[
                    block.position() + position + 1
                ] = QRectF(caret_x - 0.5, y_offset, 1.0, row_height)
            block_rows.append((row_rect, cells, right_to_left))
            self.shrink_width = max(self.shrink_width, row_width)
            self.shrink_height = max(
                self.shrink_height,
                y_offset + row_height - self._effect_padding,
            )
            y_offset += self.calculate_line_spacing(
                row_height, line_spacing, line_spacing_type
            )
        return y_offset, block_rows[-1]

    def _line_can_share_space_row(
        self,
        line: QTextLine,
        row: Tuple[QRectF, List[Tuple[int, QRectF]], bool],
    ) -> bool:
        _row_rect, cells, right_to_left = row
        if not cells:
            return False
        remaining_width = _row_rect.width() - sum(
            cell.width() for _position, cell in cells
        )
        if remaining_width <= 1e-6:
            return False
        line.setLineWidth(remaining_width)
        start = line.textStart()
        end = start + line.textLength()
        cursor_left, cursor_right = self._cursor_span(line, start, end)
        logical_start = self._cursor_x(line, start)
        expected_start = cursor_right if right_to_left else cursor_left
        return (
            line.naturalTextWidth() <= remaining_width + 1e-6
            and cursor_right - cursor_left <= remaining_width + 1e-6
            and abs(logical_start - expected_start) <= 1e-6
        )

    def _merge_line_into_space_row(
        self,
        block: QTextBlock,
        line: QTextLine,
        row: Tuple[QRectF, List[Tuple[int, QRectF]], bool],
        line_content_end: int,
    ) -> None:
        _row_rect, cells, right_to_left = row
        space_width = sum(cell.width() for _position, cell in cells)
        cursor_left, cursor_right = self._cursor_span(
            line, line.textStart(), line_content_end
        )
        line_width = cursor_right - cursor_left
        combined_width = space_width + line_width
        self.shrink_width = max(self.shrink_width, combined_width)
        target_left = self._row_left(
            _row_rect.left(),
            _row_rect.width(),
            combined_width,
            block.layout().textOption().alignment(),
        )

        cells_left = min(cell.left() for _position, cell in cells)
        target_cells_left = (
            target_left + line_width if right_to_left else target_left
        )
        cells_shift = target_cells_left - cells_left
        if abs(cells_shift) > 1e-9:
            # Each space owns its leading caret. Qt owns the final boundary
            # at the start of the following text on this shared row.
            for position, cell in cells:
                cell.translate(cells_shift, 0.0)
                caret = self._caret_rects[block.position() + position]
                caret.translate(cells_shift, 0.0)
        _row_rect.setLeft(min(cell.left() for _position, cell in cells))
        _row_rect.setRight(max(cell.right() for _position, cell in cells))

        target_line_start = (
            target_left + line_width
            if right_to_left
            else target_left + space_width
        )
        line_shift = target_line_start - self._cursor_x(
            line, line.textStart()
        )
        if abs(line_shift) > 1e-9:
            position = line.position()
            position.setX(position.x() + line_shift)
            line.setPosition(position)

    def _translate_rows(self, dx: float, dy: float) -> None:
        """Keep Qt lines and derived whitespace geometry on the same anchor."""
        if abs(dx) <= 1e-9 and abs(dy) <= 1e-9:
            return
        block = self.document().firstBlock()
        while block.isValid():
            layout = block.layout()
            for number in range(layout.lineCount()):
                line = layout.lineAt(number)
                line.setPosition(QPointF(line.x() + dx, line.y() + dy))
            block = block.next()
        for block_rows in self._space_rows:
            for row_rect, cells, _right_to_left in block_rows:
                row_rect.translate(dx, dy)
                for _position, cell_rect in cells:
                    cell_rect.translate(dx, dy)
        for cursor_rect in self._caret_rects.values():
            cursor_rect.translate(dx, dy)

    def source_cursor_rect(
        self, cursor_position: int
    ) -> Optional[QRectF]:
        rect = self._caret_rects.get(cursor_position)
        if rect is not None:
            return QRectF(rect)
        if cursor_position < -1:
            if self._preedit_block is None:
                return None
            block = self.document().findBlockByNumber(self._preedit_block)
        else:
            block = self.document().findBlock(cursor_position)
        if not block.isValid() or block.blockNumber() >= len(self._ruby_metrics):
            return None
        local_position = _block_cursor_position(block, cursor_position)
        if local_position < 0:
            return None
        block_metrics = self._ruby_metrics[block.blockNumber()]
        if not block_metrics:
            return None
        line = block.layout().lineForTextPosition(local_position)
        if not line.isValid() and local_position > 0:
            line = block.layout().lineForTextPosition(local_position - 1)
        if not line.isValid():
            return None
        absolute = block.position() + local_position
        line_start = block.position() + line.textStart()
        shift = (
            block_metrics.base_gap_before(absolute)
            - block_metrics.base_gap_before(line_start)
        )
        metric = block_metrics.containing(absolute)
        if metric is not None and absolute < metric.unit.end:
            shift = (
                block_metrics.base_gap_before(metric.unit.start)
                - block_metrics.base_gap_before(line_start)
                + metric.base_gap / 2
            )
            cell = self._ruby_unit_cell(block, line, metric)
            top, height = cell.top(), cell.height()
        else:
            top, height = line.y(), line.height()
        x = self._cursor_x(line, local_position) + shift
        return QRectF(x - 0.5, top, 1.0, height)

    def _ruby_unit_cell(
        self,
        block: QTextBlock,
        line: QTextLine,
        metric: RubyUnitMetrics,
    ) -> QRectF:
        start = metric.unit.start - block.position()
        end = metric.unit.end - block.position()
        left, right = self._cursor_span(line, start, end)
        block_metrics = self._ruby_metrics[block.blockNumber()]
        shift = (
            block_metrics.base_gap_before(metric.unit.start)
            - block_metrics.base_gap_before(
                block.position() + line.textStart()
            )
        )
        return QRectF(
            left + shift,
            line.y(),
            right - left + metric.base_gap,
            line.height(),
        )

    def _settle_horizontal_ruby_wrap(
        self,
        block: QTextBlock,
        line: QTextLine,
        metrics: RubyBlockMetrics,
        text: Optional[str] = None,
    ) -> None:
        """Fit complete Ruby cells without retrying QTextLine widths."""
        if not metrics:
            return
        if text is None:
            text = block.text()
        line_start = line.textStart()
        line_end = min(
            line_start + line.textLength(), _utf16_length(text)
        )
        line_metrics = metrics.overlapping(
            block.position() + line_start,
            block.position() + line_end,
        )
        if line_end <= line_start or not line_metrics:
            return
        candidate_ends = tuple(
            line_start + end
            for _start, end in _grapheme_ranges(_utf16_slice(
                text, line_start, line_end - line_start
            ))
        )
        left = right = self._cursor_x(line, line_start)
        first_allowed = None
        last_fit = None
        metric_index = 0
        edge_gap = 0.0
        for position in candidate_ends:
            cursor_x = self._cursor_x(line, position)
            left = min(left, cursor_x)
            right = max(right, cursor_x)
            absolute = block.position() + position
            while (
                metric_index < len(line_metrics)
                and line_metrics[metric_index].unit.end <= absolute
            ):
                edge_gap += line_metrics[metric_index].base_gap
                metric_index += 1
            splits_unit = (
                metric_index < len(line_metrics)
                and line_metrics[metric_index].unit.start < absolute
                < line_metrics[metric_index].unit.end
            )
            if splits_unit:
                continue
            if first_allowed is None:
                first_allowed = position
            if right - left + edge_gap <= line.width() + 1e-6:
                last_fit = position
        target = last_fit if last_fit is not None else first_allowed
        if target is not None and target < line_end:
            line.setNumColumns(target - line_start)

    def _ruby_line_placements(
        self,
        block: QTextBlock,
        line: QTextLine,
        context: Optional[QAbstractTextDocumentLayout.PaintContext] = None,
    ) -> Tuple[RubyPlacement, ...]:
        if block.blockNumber() >= len(self._ruby_metrics):
            return ()
        line_start = line.textStart()
        line_end = line_start + line.textLength()
        angle = float(getattr(self.render_delegate, 'glyph_slant_angle', 0.0))
        placements = []
        block_metrics = self._ruby_metrics[block.blockNumber()]
        for metric in block_metrics.contained(
            block.position() + line_start,
            block.position() + line_end,
        ):
            placements.append(ruby_placement(
                block,
                metric.container,
                metric.unit,
                self._ruby_unit_cell(block, line, metric),
                vertical=False,
                context=context,
                glyph_slant_angle=angle,
                format_index=block_metrics.format_index,
            ))
        return tuple(placements)

    def _ruby_line_segments(
        self,
        block: QTextBlock,
        line: QTextLine,
    ) -> Tuple[Tuple[int, int, float, QRectF], ...]:
        line_start = line.textStart()
        line_end = line_start + line.textLength()
        metrics = []
        if block.blockNumber() < len(self._ruby_metrics):
            metrics = self._ruby_metrics[block.blockNumber()].contained(
                block.position() + line_start,
                block.position() + line_end,
            )
        segments = []
        position = line_start
        shift = 0.0
        for metric in metrics:
            start = metric.unit.start - block.position()
            end = metric.unit.end - block.position()
            if start > position:
                left, right = self._cursor_span(line, position, start)
                segments.append((position, start, shift, QRectF(
                    left + shift,
                    line.y(),
                    right - left,
                    line.height(),
                )))
            cell = self._ruby_unit_cell(block, line, metric)
            segments.append((
                start, end, shift + metric.base_gap / 2, cell
            ))
            shift += metric.base_gap
            position = end
        if position < line_end:
            left, right = self._cursor_span(line, position, line_end)
            segments.append((position, line_end, shift, QRectF(
                left + shift,
                line.y(),
                right - left,
                line.height(),
            )))
        return tuple(segments)

    def _draw_ruby_base_line(
        self,
        painter: QPainter,
        block: QTextBlock,
        line_number: int,
        context: QAbstractTextDocumentLayout.PaintContext,
    ) -> None:
        line = block.layout().lineAt(line_number)
        segments = self._ruby_line_segments(block, line)
        if not segments:
            return
        shifts = tuple(
            (start, end, shift) for start, end, shift, _clip in segments
        )
        painter.save()
        if context.clip.isValid():
            painter.setClipRect(
                context.clip, Qt.ClipOperation.IntersectClip
            )
        try:
            self._draw_ruby_base_line_once(
                painter, block, line_number, context, shifts
            )
        finally:
            painter.restore()

    def _draw_ruby_base_line_once(
        self,
        painter: QPainter,
        block: QTextBlock,
        line_number: int,
        context: QAbstractTextDocumentLayout.PaintContext,
        shifts: Tuple[Tuple[int, int, float], ...],
    ) -> None:
        line = block.layout().lineAt(line_number)
        if self.render_delegate is None:
            draw_slanted_line(
                painter,
                block,
                line,
                QPointF(),
                QTransform(),
                0.0,
                context,
                self._report_render_failure,
                horizontal_shifts=shifts,
            )
        else:
            self.render_delegate.draw_horizontal_line(
                painter,
                block,
                line_number,
                context,
                horizontal_shifts=shifts,
            )

    def annotation_ink_bounds(self) -> QRectF:
        return QRectF(self._annotation_ink_bounds)

    def _place_overflow_caret(
        self, block: QTextBlock, line: QTextLine, ink: QRectF, shift: float = 0.0,
    ) -> None:
        """Keep clamped edge carets clickable inside an oversized glyph.

        >>> callable(HorizontalTextDocumentLayout._place_overflow_caret)
        True
        """
        if line.horizontalAdvance() <= line.width() or ink.width() < 2 or block.layout().preeditAreaText():
            return
        # Qt clamps cursorToX to the wrapping width. Probe one pixel inside
        # the glyph and leave shared wrap boundaries to the following row.
        edges = (line.textStart(), block.length() - 1)
        for x in (ink.left() + 1.0, ink.right() - 1.0):
            pos = line.xToCursor(x)
            if pos in edges and line.xToCursor(self._cursor_x(line, pos)) != pos:
                self._caret_rects.setdefault(
                    block.position() + pos,
                    QRectF(x + shift - 0.5, ink.top(), 1.0, ink.height()),
                )

    def _line_ink(self) -> Iterator[QRectF]:
        block = self.document().firstBlock()
        while block.isValid():
            layout = block.layout()
            number = block.blockNumber()
            cached = self._plain_line_cache.get(number)
            has_background = any(
                fmt.hasProperty(QTextFormat.Property.BackgroundBrush)
                for fmt in self.block_qcharfmt_lst[number]
            )
            for index in range(layout.lineCount()):
                line = layout.lineAt(index)
                if self._ruby_metrics[number]:
                    for start, end, shift, _ in self._ruby_line_segments(block, line):
                        ink = line_glyph_bounds(line, start, end - start)
                        self._place_overflow_caret(block, line, ink, shift)
                        yield ink.translated(shift, 0)
                    continue
                ink = cached.ink.translated(line.position()) if cached else line_glyph_bounds(line)
                self._place_overflow_caret(block, line, ink)
                yield ink
                if not has_background:
                    continue
                # Backgrounds use the full line height. cursorToX clamps to
                # the wrapping width, so use the actual run extents instead.
                start = line.textStart()
                ranges = visible_formats(block, start, start + line.textLength())
                for begin, end, fmt in ranges:
                    if fmt.background().style() == Qt.BrushStyle.NoBrush:
                        continue
                    for run in line.glyphRuns(begin, end - begin):
                        span = run.boundingRect()
                        rect = QRectF(span.x(), line.y(), span.width(), line.height())
                        yield QRectF(rect.toAlignedRect())
            block = block.next()

    def _refresh_annotation_ink_bounds(self) -> None:
        if not self._emphasis_blocks and not any(self._ruby_metrics):
            self._annotation_ink_bounds = QRectF()
            return
        bounds = QRectF()
        block = self.document().firstBlock()
        while block.isValid():
            layout = block.layout()
            for line_number in range(layout.lineCount()):
                line = layout.lineAt(line_number)
                ruby_margins = ruby_side_margins(
                    block,
                    line,
                    self._ruby_metrics[block.blockNumber()],
                    vertical=False,
                )
                candidates = [
                    emphasis_ink_bounds(
                        block,
                        line,
                        vertical=False,
                        side_offsets=ruby_margins,
                    )
                ]
                candidates.extend(
                    placement.ink_bounds
                    for placement in self._ruby_line_placements(block, line)
                )
                for candidate in candidates:
                    if candidate.isEmpty():
                        continue
                    bounds = (
                        QRectF(candidate)
                        if bounds.isEmpty()
                        else bounds.united(candidate)
                    )
            block = block.next()
        self._annotation_ink_bounds = bounds

    def _document_position(self, block: QTextBlock, offset: int) -> int:
        position = block.position() + offset
        # Qt removes the preedit offset itself when processing a mouse press.
        if self._preedit_block == block.blockNumber() and not self.native_mouse_input:
            index = self._ruby_metrics[self._preedit_block].format_index
            return _document_offset(position, index.preedit_start, index.preedit_length)
        return position

    def _ruby_hit_test(self, point: QPointF) -> Optional[int]:
        block = self.document().firstBlock()
        while block.isValid():
            if block.blockNumber() >= len(self._ruby_metrics):
                block = block.next()
                continue
            layout = block.layout()
            angle = float(getattr(
                self.render_delegate, 'glyph_slant_angle', 0.0
            ))
            block_metrics = self._ruby_metrics[block.blockNumber()]
            for metric in block_metrics:
                local_start = metric.unit.start - block.position()
                local_end = metric.unit.end - block.position()
                line = layout.lineForTextPosition(local_start)
                if not line.isValid():
                    continue
                cell = self._ruby_unit_cell(block, line, metric)
                placement = ruby_placement(
                    block,
                    metric.container,
                    metric.unit,
                    cell,
                    vertical=False,
                    glyph_slant_angle=angle,
                    format_index=block_metrics.format_index,
                )
                hit_rect = placement.cell.united(placement.ink_bounds)
                if not hit_rect.contains(point):
                    continue
                # Undo the leading half-opportunity before native cursor hit.
                line_start = block.position() + line.textStart()
                shift = (
                    block_metrics.base_gap_before(metric.unit.start)
                    - block_metrics.base_gap_before(line_start)
                    + metric.base_gap / 2
                )
                local = int(line.xToCursor(
                    point.x() - shift
                ))
                return self._document_position(
                    block, max(local_start, min(local, local_end))
                )
            block = block.next()
        return None

    def _ruby_base_hit_test(
        self,
        block: QTextBlock,
        line: QTextLine,
        point: QPointF,
    ) -> Optional[int]:
        for start, end, shift, cell in self._ruby_line_segments(block, line):
            if not cell.contains(point):
                continue
            local = int(line.xToCursor(point.x() - shift))
            return self._document_position(block, max(start, min(local, end)))
        return None

    def _paint_ruby_selection_backgrounds(
        self,
        painter: QPainter,
        block: QTextBlock,
        context: QAbstractTextDocumentLayout.PaintContext,
    ) -> None:
        if block.blockNumber() >= len(self._ruby_metrics):
            return
        for selection in context.selections:
            if not selection.cursor.hasSelection():
                continue
            brush = selection.format.background()
            if brush.style() == Qt.BrushStyle.NoBrush:
                continue
            for metric in self._ruby_metrics[block.blockNumber()].contained(
                selection.cursor.selectionStart(),
                selection.cursor.selectionEnd(),
            ):
                line = block.layout().lineForTextPosition(
                    metric.unit.start - block.position()
                )
                if line.isValid():
                    painter.fillRect(
                        self._ruby_unit_cell(block, line, metric), brush
                    )

    def _paint_space_selection(
        self,
        painter: QPainter,
        block: QTextBlock,
        context: QAbstractTextDocumentLayout.PaintContext,
    ) -> None:
        rows = self._space_rows[block.blockNumber()]
        if not rows:
            return
        for selection in context.selections:
            if not selection.cursor.hasSelection():
                continue
            selection_start = selection.cursor.selectionStart()
            selection_end = selection.cursor.selectionEnd()
            brush = selection.format.background()
            if brush.style() == Qt.BrushStyle.NoBrush:
                continue
            for _row_rect, cells, _right_to_left in rows:
                for position, cell_rect in cells:
                    absolute = block.position() + position
                    if selection_start <= absolute < selection_end:
                        painter.fillRect(cell_rect, brush)

    def reLayout(self) -> None:
        self._begin_layout_generation()
        doc = self.document()
        option = doc.defaultTextOption()
        device = self.paintDevice()
        device_metrics = (
            None if device is None else
            (device, device.logicalDpiX(), device.logicalDpiY(), device.devicePixelRatioF())
        )
        context = (
            doc.blockCount(), QFont(doc.defaultFont()), self.available_width,
            self.line_spacing, self.linespacing_type, self.letter_spacing,
            option.alignment(), option.textDirection(), option.flags(),
            option.useDesignMetrics(), option.tabStopDistance(),
            tuple((tab.position, tab.type, tab.delimiter) for tab in option.tabs()),
            device_metrics,
        )
        if context != self._plain_line_context:
            self._plain_line_cache.clear()
            self._plain_line_context = context
        doc_margin = self._effect_padding
        for _ in self.flow_layout_passes():
            self._flow_widths: List[float] = []
            self.text_padding = 0
            self.shrink_height = 0
            self.shrink_width = 0
            self._space_rows = []
            self._relocated_spaces = []
            self._caret_rects = {}
            self._ruby_metrics = []
            self._preedit_block = None
            self._annotation_ink_bounds = QRectF()
            self._last_row_advance = None
            block = doc.firstBlock()
            while block.isValid():
                self.layoutBlock(block)
                block = block.next()

        if len(self.y_offset_lst) > 0:
            new_height = self.shrink_height
        else:
            new_height = doc_margin
        # A temporarily wrapped Ruby line must not grow the saved frame.
        if (new_height > self.available_height and self.flow_profile is None
                and self._preedit_block is None):
            self.max_height = new_height + doc_margin * 2
            self.available_height = new_height
            self._emit_size_enlarged()

        if self.flow_profile is not None:
            alignment = self.fontformat.alignment
            if alignment != TextAlignment.Center:
                first = self.flow_slots[0]
                edge = first.left() if alignment == TextAlignment.Left else first.right()
                self._translate_rows(self._flow_anchor(self._flow_widths) - doc_margin - edge, 0.)
        elif doc.defaultTextOption().alignment() == Qt.AlignmentFlag.AlignCenter:
            self._translate_rows(0., (self.max_height - new_height) / 2 - doc_margin)

        self._refresh_annotation_ink_bounds()
        if not self._is_painting_stroke:
            self._set_native_ink(self._line_ink())

        self.documentSizeChanged.emit(QSizeF(self.max_width, self.max_height))

    def _space_hit_test(self, point: QPointF) -> Optional[int]:
        for block_number, rows in enumerate(self._space_rows):
            block = self.document().findBlockByNumber(block_number)
            for row_rect, cells, right_to_left in rows:
                if not row_rect.contains(point) or not cells:
                    continue
                for position, cell_rect in cells:
                    if cell_rect.contains(point):
                        after = (
                            point.x() < cell_rect.center().x()
                            if right_to_left
                            else point.x() >= cell_rect.center().x()
                        )
                        return block.position() + position + int(after)
                first_position = cells[0][0]
                last_position = cells[-1][0] + 1
                cells_left = min(cell.left() for _position, cell in cells)
                cells_right = max(cell.right() for _position, cell in cells)
                if right_to_left:
                    return (
                        block.position() + first_position
                        if point.x() > cells_right
                        else block.position() + last_position
                    )
                return (
                    block.position() + first_position
                    if point.x() < cells_left
                    else block.position() + last_position
                )
        return None

    def hitTest(self, point: QPointF, accuracy: Qt.HitTestAccuracy) -> int:
        point = self.map_input_point(point)
        ruby_hit = self._ruby_hit_test(point)
        if ruby_hit is not None:
            return ruby_hit
        space_hit = self._space_hit_test(point)
        if space_hit is not None:
            return space_hit
        blk = self.document().firstBlock()
        x, y = point.x(), point.y()
        off = 0
        while blk.isValid():
            layout = blk.layout()
            rect = layout.boundingRect()
            # Accents can paint above the first row's typographic bounds.
            if y < rect.top() and blk.blockNumber() == 0 and self.native_ink.contains(point):
                y = rect.top()
            if rect.top() <= y <= rect.bottom():
                for ii in range(layout.lineCount()):
                    line = layout.lineAt(ii)
                    ntr = line.naturalTextRect()
                    ruby_base_hit = None
                    if self._ruby_metrics[blk.blockNumber()]:
                        ruby_base_hit = self._ruby_base_hit_test(
                            blk, line, point
                        )
                    if ruby_base_hit is not None:
                        return ruby_base_hit
                    if ntr.top() <= y <= ntr.bottom():
                        off = line.xToCursor(point.x(), QTextLine.CursorBetweenCharacters)
                        relocated = self._relocated_spaces[
                            blk.blockNumber()
                        ].get(ii)
                        if relocated is not None:
                            off = min(off, relocated[0])
                        break
                    elif ntr.left() > x:
                        off = min(off, line.textStart())
                    else:
                        off = max(off, line.textStart() + line.textLength())
                break
            blk = blk.next()
        return self._document_position(blk, off)

    def layoutBlock(self, block: QTextBlock) -> int:
        doc = self.document()
        # A single immutable snapshot avoids copying/hashing the full Qt block
        # again for every wrapped line. It lives only for this layout pass.
        block_text = block.text()
        block_text_length = _utf16_length(block_text)
        if self._reuse_plain_line(block, block_text, block_text_length):
            return 1
        self._plain_line_cache.pop(block.blockNumber(), None)
        block.clearLayout()
        tl = block.layout()
        # Keep Qt's shaped runs between repaints until the next clearLayout().
        tl.setCacheEnabled(True)

        ruby_metrics = prepare_horizontal_ruby_layout(block)
        self._ruby_metrics.append(ruby_metrics)
        if ruby_metrics and ruby_metrics.format_index.preedit_length:
            self._preedit_block = block.blockNumber()
            block_text = ruby_metrics.format_index.text
            block_text_length = _utf16_length(block_text)

        option = doc.defaultTextOption()
        # maybe an option for it
        option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        tl.setTextOption(option)
        font = block.charFormat().font()

        # fm = QFontMetrics(font)
        doc_margin = self._effect_padding

        block_height = self.block_ideal_height[block.blockNumber()]
        if block_height == 0:
            tbr, br = get_punc_rect('木fg', font.family(), font.pointSizeF(), font.weight(), font.italic())
            block_height = tbr.height()
        block_line_spacing, block_line_spacing_type = (
            self.block_line_spacing(block)
        )
        if block == doc.firstBlock():
            self.x_offset_lst = []
            self.y_offset_lst = []
            # y_offset = -tbr.top() - fm.ascent() + doc_margin
            # y_offset = min(br.top() - tbr.top(), -tbr.top() - fm.ascent()) + doc_margin
            y_offset = doc_margin
        else:
            y_offset = self.y_offset_lst[-1]

        line_idx = 0
        tl.beginLayout()
        shrink_width = 0
        char_idx = 0
        blk_no = block.blockNumber()
        self._space_rows.append([])
        self._relocated_spaces.append({})
        is_last_block = blk_no == self.document().blockCount() - 1
        is_first_block = blk_no == 0
        text_padding = 0
        is_first_line = False
        pending_space_row = None
        replace_leading_advance = (
            block != doc.firstBlock()
            and self._last_row_advance is not None
        )
        last_row_advance = None

        while True:
            line = tl.createLine()
            if not line.isValid():
                break
            # line.setLeadingIncluded(False)
            shared_space_row = pending_space_row
            pending_space_row = None
            if (
                shared_space_row is None
                or not self._line_can_share_space_row(
                    line, shared_space_row
                )
            ):
                shared_space_row = None
                width = max(self.flow_rect(self.flow_line).width(), 1.) if self.flow_profile else self.available_width
                line.setLineWidth(width)
                if self.flow_breaks and self.flow_line < len(self.flow_breaks):
                    end = self.flow_breaks[self.flow_line] - block.position()
                    if line.textStart() < end <= block_text_length:
                        length = end - line.textStart()
                        columns = len(_grapheme_ranges(_utf16_slice(block_text, line.textStart(), length)))
                        low, high = 1, length
                        # Qt columns are shaped clusters, not UTF-16 offsets.
                        while low <= high:
                            line.setNumColumns(columns, width)
                            actual_end = line.textStart() + line.textLength()
                            if actual_end == end:
                                break
                            if actual_end < end:
                                low = columns + 1
                            else:
                                high = columns - 1
                            columns = (low + high) // 2
            elif self.flow_profile is not None:
                # This Qt line completes the last continuation band.
                self.flow_line -= 1
                self._flow_widths.pop()
            protect_horizontal_ruby_wrap(block, line, ruby_metrics)
            self._settle_horizontal_ruby_wrap(
                block, line, ruby_metrics, block_text
            )
            nchar = line.textLength()

            dy = 0
            idea_height = -1
            if self.flow_ink is not None:
                # Use the same actual-text ink band for contour planning and placement.
                idea_height = self.flow_ink.height()
                dy = -self.flow_ink.top() - line.ascent()
            elif nchar > 0:
                tgt_cfmt = self.largest_font_format(
                    blk_no, char_idx, char_idx + nchar
                )
                # An empty paragraph has no fragment until its IME text commits.
                if tgt_cfmt is not None:
                    font = tgt_cfmt.font
                tbr, _ = get_punc_rect('木fg', font.family(), font.pointSizeF(), font.weight(), font.italic())
                dy = -tbr.top() - line.ascent()
                idea_height = tbr.height()

            if idea_height == -1:
                idea_height = block_height

            emphasis_over, emphasis_under = emphasis_margins(
                block, line, vertical=False
            )
            if emphasis_over or emphasis_under:
                self._emphasis_blocks.add(blk_no)
            ruby_over, ruby_under = ruby_side_margins(
                block, line, ruby_metrics, vertical=False
            )
            over_margin = emphasis_over + ruby_over
            under_margin = emphasis_under + ruby_under
            line_advance = self.calculate_line_spacing(
                idea_height,
                block_line_spacing,
                block_line_spacing_type,
            )
            if replace_leading_advance:
                y_offset += line_advance - self._last_row_advance
                replace_leading_advance = False
            line_y_offset = (
                shared_space_row[0].top()
                if shared_space_row is not None
                else y_offset
            )
            line_y_offset += over_margin
            line_x_offset = doc_margin
            if self.flow_profile is not None:
                slot = self.flow_rect(self.flow_line)
                line_x_offset += slot.left()
                line_y_offset = doc_margin + slot.top() + over_margin
                if idea_height + over_margin + under_margin > slot.height() + .1:
                    self.flow_overflow = True
                self.flow_line += 1
                self.flow_actual_ends.append(block.position() + line.textStart() + line.textLength())
            line.setPosition(QPointF(line_x_offset, line_y_offset + dy))
            relocated_start, relocated_spaces, content_width = self._trailing_space_layout(
                block, line, block_text
            )
            if shared_space_row is not None:
                self._merge_line_into_space_row(
                    block,
                    line,
                    shared_space_row,
                    relocated_start,
                )
            if relocated_spaces:
                relocated_end = relocated_spaces[-1][0] + 1
                self._relocated_spaces[blk_no][line_idx] = (
                    relocated_start,
                    relocated_end,
                )
            if content_width is not None:
                tw = content_width
            elif relocated_spaces:
                cursor_left, cursor_right = self._cursor_span(
                    line, line.textStart(), relocated_start
                )
                tw = cursor_right - cursor_left
            else:
                tw = line.naturalTextWidth()
            if ruby_metrics and not relocated_spaces:
                ruby_gap = sum(
                    metric.base_gap
                    for metric in ruby_metrics.contained(
                        block.position() + line.textStart(),
                        block.position() + line.textStart() + nchar,
                    )
                )
                tw += ruby_gap
                if self.flow_profile is not None and ruby_gap:
                    # Ruby adds space to the right of the shaped base line.
                    line.setPosition(QPointF(line.x() - ruby_gap * int(self.fontformat.alignment) / 2, line.y()))
            if self.flow_profile is not None:
                if shared_space_row is not None:
                    tw += shared_space_row[0].width()
                self._flow_widths.append(tw)
                if tw > slot.width() + .1:
                    self.flow_overflow = True
            shrink_width = max(tw, shrink_width)
            self.shrink_height = max(
                idea_height + line_y_offset - doc_margin + under_margin,
                self.shrink_height,
            )
            line_next_y = line_y_offset + (
                line_advance + under_margin
            )
            y_offset = (
                max(y_offset, line_next_y)
                if shared_space_row is not None
                else line_next_y
            )
            y_offset, pending_space_row = (
                self._append_space_rows(
                    block,
                    relocated_spaces,
                    y_offset,
                    idea_height,
                    block_line_spacing,
                    block_line_spacing_type,
                )
            )
            last_row_advance = line_advance
            if (
                relocated_spaces
                and char_idx + nchar < block_text_length
            ):
                # At a soft-wrap boundary Qt owns the shared cursor position
                # before the following visible glyph. Intermediate spaces and
                # terminal spaces retain layout-owned caret rectangles.
                self._caret_rects.pop(
                    block.position() + relocated_spaces[-1][0] + 1,
                    None,
                )
            line_idx += 1
            char_idx += nchar
            if is_first_block and is_first_line:
                text_padding = max(
                    text_padding,
                    idea_height + over_margin + under_margin,
                )
            elif is_last_block:
                text_padding = idea_height + over_margin + under_margin
            is_first_line = False

        tl.endLayout()

        if is_first_block or is_last_block:
            self.text_padding = max(self.text_padding, text_padding / 2)
        self.y_offset_lst.append(y_offset)
        self._last_row_advance = last_row_advance
        self.shrink_width = max(shrink_width, self.shrink_width)
        if (
            self.render_delegate is None and self.flow_profile is None and block_text
            and not block_text[-1].isspace()
            and tl.lineCount() == 1 and not tl.preeditAreaText()
            and not tl.formats() and not ruby_metrics
            and emphasis_over == 0.0 and emphasis_under == 0.0
            and not relocated_spaces
            and not self._is_painting_stroke
            and tl.lineAt(0).textStart() == 0
            and tl.lineAt(0).textLength() == block_text_length
        ):
            line = tl.lineAt(0)
            self._plain_line_cache[blk_no] = _PlainLineLayout(
                self._plain_line_key(block, block_text),
                idea_height, dy, line_advance, shrink_width,
                line_glyph_bounds(line).translated(-line.position()),
            )
        return 1

    def draw(self, painter: QPainter, context: QAbstractTextDocumentLayout.PaintContext) -> None:
        doc = self.document()
        self._observe_paint_context(context)
        cursor_position = context.cursorPosition
        self.deferred_cursor_position = cursor_position
        painter.save()
        painter.setPen(context.palette.color(QPalette.ColorRole.Text))
        block = doc.firstBlock()
        cursor_block = None
        render_delegate = self.render_delegate
        selected = context.selections
        clip = context.clip if context.clip.isValid() else QRectF()
        clip_delegate = render_delegate is not None and clip.isValid()
        while block.isValid():
            layout = block.layout()
            number = block.blockNumber()
            ruby = self._ruby_metrics[number]
            if cursor_position != -1 and _block_cursor_position(block, cursor_position) >= 0:
                cursor_block = block
            if selected:
                self._paint_space_selection(painter, block, context)
                if ruby:
                    self._paint_ruby_selection_backgrounds(painter, block, context)
            if render_delegate is None and not ruby:
                blpos = block.position()
                bllen = block.length()
                selections = []
                for sel in selected:
                    selStart = sel.cursor.selectionStart() - blpos
                    selEnd = sel.cursor.selectionEnd() - blpos
                    if selStart < bllen and selEnd > 0 and selEnd > selStart:
                        first, last = max(0, selStart), min(bllen - 1, selEnd)
                        exclusions = self._relocated_spaces[number].values()
                        # QTextCursor omits the transient units that QTextLayout
                        # inserts before the suffix. Leave the IME ink visible.
                        insertion = layout.preeditAreaPosition()
                        if 0 <= insertion < last:
                            length = _utf16_length(layout.preeditAreaText())
                            last += length
                            if first >= insertion:
                                first += length
                            else:
                                exclusions = (*exclusions, (insertion, insertion + length))
                        for start, end in selection_segments_excluding(first, last, exclusions):
                            o = QTextLayout.FormatRange()
                            o.start = start
                            o.length = end - start
                            o.format = sel.format
                            selections.append(o)
                    elif not sel.cursor.hasSelection() \
                        and sel.format.hasProperty(QTextFormat.FullWidthSelection) \
                        and block.contains(sel.cursor.position()):
                        l = layout.lineForTextPosition(sel.cursor.position() - blpos)
                        for start, end in selection_segments_excluding(
                            l.textStart(),
                            l.textStart() + l.textLength(),
                            self._relocated_spaces[number].values(),
                        ):
                            o = QTextLayout.FormatRange()
                            o.start = start
                            o.length = end - start
                            o.format = sel.format
                            selections.append(o)
                native_outline = bllen >= 128 and (
                    self._is_painting_stroke
                    or any(
                        entry.format.textOutline().style() != Qt.PenStyle.NoPen
                        for entry in layout.formats()
                    )
                )
                # Only long, outlined lines benefit from the path engine.
                if native_outline and any(
                    layout.lineAt(index).textLength() >= 128 for index in range(layout.lineCount())
                ):
                    draw_native_layout(layout, painter, selections, clip)
                else:
                    layout.draw(painter, QPointF(), selections, clip)
            else:
                if clip_delegate:
                    painter.save()
                    painter.setClipRect(clip, Qt.ClipOperation.IntersectClip)
                try:
                    delegated_context = paint_context_without_selection_ranges(
                        doc, block, context, self._relocated_spaces[number].values(),
                    )
                    if ruby:
                        for line_number in range(layout.lineCount()):
                            self._draw_ruby_base_line(
                                painter,
                                block,
                                line_number,
                                delegated_context,
                            )
                    else:
                        render_delegate.draw_horizontal_block(
                            painter, block, delegated_context
                        )
                finally:
                    if clip_delegate:
                        painter.restore()
            # Layout already identified annotated blocks. Avoid resolving rich
            # text spans again on every repaint of ordinary text.
            if ruby or number in self._emphasis_blocks:
                for line_number in range(layout.lineCount()):
                    line = layout.lineAt(line_number)
                    if line.isValid() and line.textLength() > 0:
                        for placement in self._ruby_line_placements(block, line, context):
                            draw_ruby_placement(painter, placement)
                        draw_emphasis_marks(
                            painter, block, line, context, vertical=False,
                            side_offsets=ruby_side_margins(block, line, ruby, vertical=False),
                        )
            block = block.next()

        if self.foreground_pixmap is not None:
            painter.drawPixmap(0, 0, self.foreground_pixmap)

        if not self.defer_cursor_paint:
            cursor_rect = self.source_cursor_rect(cursor_position)
            if cursor_rect is not None and not cursor_rect.isEmpty():
                painter.setCompositionMode(
                    QPainter.CompositionMode.RasterOp_NotDestination
                )
                painter.fillRect(cursor_rect, painter.pen().brush())
            elif cursor_block is not None:
                block = cursor_block
                layout = block.layout()
                cpos = _block_cursor_position(block, cursor_position)
                if cpos >= 0:
                    layout.drawCursor(painter, QPointF(0, 0), cpos, 1)

            dirty_rect = QRectF()
            current_cursor_rect = (
                QRectF(cursor_rect)
                if cursor_rect is not None else QRectF()
            )
            if current_cursor_rect != self._cursor_update_rect:
                dirty_rect = current_cursor_rect.united(
                    self._cursor_update_rect
                )
            self._cursor_update_rect = current_cursor_rect
            if not dirty_rect.isEmpty():
                if C.USE_PYSIDE6:
                    self.update.emit()
                else:
                    self.update.emit(dirty_rect)
        painter.restore()
