import os
import unittest
from itertools import product
from typing import List
from unittest.mock import Mock, patch


os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QEvent, QPointF, QRectF, Qt
from qtpy.QtGui import (
    QAbstractTextDocumentLayout,
    QColor,
    QImage,
    QInputMethodEvent,
    QKeyEvent,
    QPainter,
    QTextCharFormat,
    QTextCursor,
)
from qtpy.QtWidgets import QApplication, QGraphicsScene, QGraphicsView

from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.fontformat import TextTransformStack
from ballontranslator.utils.textblock import TextBlock


class VerticalInteractionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    @staticmethod
    def _make_item(
        text: str,
        *,
        letter_spacing: float = 1.0,
        height: int = 300,
        standard_vertical_roman_alignment: bool = True,
    ) -> TextBlkItem:
        bounds = [0, 0, 220, height]
        block = TextBlock(bounds)
        block._bounding_rect = list(bounds)
        block.translation = text
        block.fontformat.vertical = True
        block.fontformat.font_family = 'Noto Sans CJK SC'
        block.fontformat.font_size = 40
        block.fontformat.letter_spacing = letter_spacing
        block.fontformat.standard_vertical_roman_alignment = (
            standard_vertical_roman_alignment
        )
        return TextBlkItem(block, 0)

    @staticmethod
    def _selection_context(
        item: TextBlkItem,
        start: int,
        end: int,
    ) -> QAbstractTextDocumentLayout.PaintContext:
        cursor = QTextCursor(item.document())
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        selection = QAbstractTextDocumentLayout.Selection()
        selection.cursor = cursor
        selection.format = QTextCharFormat()
        selection.format.setBackground(Qt.GlobalColor.red)
        context = QAbstractTextDocumentLayout.PaintContext()
        context.cursorPosition = -1
        context.selections = [selection]
        return context

    def test_empty_vertical_item_paints_a_visible_caret(self) -> None:
        item = self._make_item('')
        scene = QGraphicsScene()
        scene.addItem(item)
        event = Mock()
        event.pos.return_value = item.rect().center()
        with patch.object(
            item,
            '_update_nonlinear_editing_ui',
            wraps=item._update_nonlinear_editing_ui,
        ) as update_editing_ui:
            item.mouseDoubleClickEvent(event)
        self.assertEqual(update_editing_ui.call_count, 1)

        caret = item.layout.source_cursor_rect(
            item.textCursor().position()
        )
        self.assertFalse(caret.isEmpty())
        self.assertGreater(caret.width(), caret.height())
        self.assertEqual(
            QRectF(item.inputMethodQuery(
                Qt.InputMethodQuery.ImCursorRectangle
            )),
            caret,
        )

        context = QAbstractTextDocumentLayout.PaintContext()
        context.cursorPosition = item.textCursor().position()
        image = QImage(
            240,
            320,
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        try:
            item.layout.draw(painter, context)
        finally:
            painter.end()
        self.assertNotEqual(
            image.pixelColor(
                round(caret.center().x()),
                round(caret.center().y()),
            ),
            Qt.GlobalColor.white,
        )

    def _start_editor(self, text: str) -> TextBlkItem:
        item = self._make_item(text)
        scene = QGraphicsScene()
        scene.addItem(item)
        view = QGraphicsView(scene)
        self.addCleanup(scene.deleteLater)
        self.addCleanup(view.close)
        view.show()
        view.setFocus()
        item.startEdit()
        self.app.processEvents()
        self.assertTrue(item.hasFocus())
        return item

    @patch.object(pcfg, 'compact_vertical_punctuation_spacing', True)
    def test_preedit_with_unsettled_punctuation_width_can_commit_and_undo(self) -> None:
        # Native line lengths include preedit even though the document does not.
        for text, start, end, preedit, committed in (
            ('（😀', 3, 3, ' ', '（😀字'),
            ('前\n（abcA😀', 3, 6, 'n', '前\n（字A😀'),
        ):
            with self.subTest(text=text):
                item = self._start_editor(text)
                cursor = item.textCursor()
                cursor.setPosition(start)
                cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
                item.setTextCursor(cursor)
                item.inputMethodEvent(QInputMethodEvent(preedit, []))
                self.assertEqual(item.textCursor().block().layout().preeditAreaText(), preedit)
                commit = QInputMethodEvent()
                commit.setCommitString('字')
                item.inputMethodEvent(commit)
                self.assertEqual(item.toPlainText(), committed)
                item.undo()
                self.assertEqual(item.toPlainText(), text)
                item.endEdit(keep_focus=False)

    def test_hangul_preedit_occupies_its_committed_vertical_cell(self) -> None:
        for text, position, syllable in (('', 0, '한'), ('한', 1, '글'), ('😀한!', 3, '글')):
            with self.subTest(text=text):
                item = self._start_editor(text)
                cursor = item.textCursor()
                cursor.setPosition(position)
                item.setTextCursor(cursor)
                steps = item.document().availableUndoSteps()
                item.inputMethodEvent(QInputMethodEvent(syllable, []))
                self.assertEqual(item.toPlainText(), text)
                self.assertEqual(item.document().availableUndoSteps(), steps)
                block = cursor.block()
                cell = block.layout().lineForTextPosition(position).position()
                # Qt encodes the cursor after one preedit unit as -(1 + 2).
                caret = item.layout.source_cursor_rect(-3)
                commit = QInputMethodEvent()
                commit.setCommitString(syllable)
                item.inputMethodEvent(commit)
                self.assertEqual(cell, block.layout().lineForTextPosition(position).position())
                self.assertEqual(caret, item.layout.source_cursor_rect(position + 1))
                item.endEdit(keep_focus=False)

    def test_cancelling_preedit_preserves_wrapped_vertical_frame(self) -> None:
        item = self._start_editor('木木木A😀')
        item.set_size(100, 60, set_layout_maxsize=True)
        cursor = item.textCursor()
        cursor.setPosition(1)
        item.setTextCursor(cursor)
        frame = item.logical_unpadded_rect()
        item.inputMethodEvent(QInputMethodEvent('n', []))
        self.assertEqual(cursor.block().layout().preeditAreaText(), 'n')
        item.inputMethodEvent(QInputMethodEvent())
        self.assertEqual(cursor.block().layout().preeditAreaText(), '')
        self.assertEqual(item.toPlainText(), '木木木A😀')
        self.assertEqual(item.logical_unpadded_rect(), frame)
        item.endEdit(keep_focus=False)

    def test_joined_punctuation_shares_caret_and_hit_cells(self):
        item = self._make_item('——')
        block = item.document().firstBlock()
        line = block.layout().lineAt(0)
        cells = item.layout._vertical_line_cells(block, 0)

        self.assertEqual([(cell[0], cell[1]) for cell in cells], [
            (0, 1),
            (1, 2),
        ])
        caret_positions = [
            item.layout.source_cursor_rect(position).top()
            for position in range(3)
        ]
        self.assertEqual(caret_positions, [
            cells[0][2],
            cells[0][3],
            cells[1][3],
        ])

        x = line.x() + 1.0
        for start, end, top, bottom, _is_space in cells:
            height = bottom - top
            self.assertEqual(
                item.layout.hitTest(
                    QPointF(x, top + height / 4),
                    Qt.HitTestAccuracy.FuzzyHit,
                ),
                start,
            )
            self.assertEqual(
                item.layout.hitTest(
                    QPointF(x, bottom - height / 4),
                    Qt.HitTestAccuracy.FuzzyHit,
                ),
                end,
            )

        item.startEdit()
        cursor = item.textCursor()
        cursor.setPosition(1)
        item.setTextCursor(cursor)
        queried = item.inputMethodQuery(
            Qt.InputMethodQuery.ImCursorRectangle
        )
        self.assertEqual(
            QRectF(queried), item.layout.source_cursor_rect(1)
        )

    def test_surrogate_pair_never_exposes_an_internal_hit_cell(self):
        item = self._make_item('😀木')
        block = item.document().firstBlock()
        line = block.layout().lineAt(0)
        cells = item.layout._vertical_line_cells(block, 0)

        self.assertEqual([(cells[0][0], cells[0][1])], [(0, 2)])
        _start, _end, top, bottom, _is_space = cells[0]
        x = line.x() + 1.0
        self.assertEqual(
            item.layout.hitTest(
                QPointF(x, top + (bottom - top) / 4),
                Qt.HitTestAccuracy.FuzzyHit,
            ),
            0,
        )
        self.assertEqual(
            item.layout.hitTest(
                QPointF(x, bottom - (bottom - top) / 4),
                Qt.HitTestAccuracy.FuzzyHit,
            ),
            2,
        )
        self.assertEqual(
            item.layout.source_cursor_rect(1),
            item.layout.source_cursor_rect(2),
        )

    def test_positive_joined_spacing_remains_a_trailing_run_advance(self):
        for roman_alignment in (False, True):
            for text in ('——', '――', '……', '‥‥', '⋯⋯'):
                with self.subTest(
                    roman_alignment=roman_alignment,
                    text=text,
                ):
                    source = f'木{text}水'
                    normal = self._make_item(
                        source,
                        standard_vertical_roman_alignment=roman_alignment,
                    )
                    spaced = self._make_item(
                        source,
                        letter_spacing=1.5,
                        standard_vertical_roman_alignment=roman_alignment,
                    )
                    normal_block = normal.document().firstBlock()
                    spaced_block = spaced.document().firstBlock()
                    normal_line = normal_block.layout().lineForTextPosition(1)
                    spaced_line = spaced_block.layout().lineForTextPosition(1)

                    self.assertEqual(
                        (normal_line.textStart(), normal_line.textLength()),
                        (1, 2),
                    )
                    self.assertEqual(
                        (spaced_line.textStart(), spaced_line.textLength()),
                        (1, 2),
                    )
                    self.assertEqual(
                        spaced_block.layout().lineForTextPosition(
                            3
                        ).textStart(),
                        3,
                    )
                    normal_cells = normal.layout._vertical_line_cells(
                        normal_block, normal_line.lineNumber()
                    )
                    spaced_cells = spaced.layout._vertical_line_cells(
                        spaced_block, spaced_line.lineNumber()
                    )

                    self.assertEqual(len(normal_cells), 2)
                    self.assertEqual(len(spaced_cells), 2)
                    self.assertEqual(
                        spaced_cells[0][3] - spaced_cells[0][2],
                        normal_cells[0][3] - normal_cells[0][2],
                    )
                    self.assertGreater(
                        spaced_cells[-1][3] - spaced_cells[0][2],
                        normal_cells[-1][3] - normal_cells[0][2],
                    )

    def test_joined_punctuation_uses_widest_fragment_column(self):
        for large_position in (0, 1):
            with self.subTest(large_position=large_position):
                item = self._make_item('……', letter_spacing=1.5)
                cursor = QTextCursor(item.document())
                cursor.setPosition(large_position)
                cursor.setPosition(
                    large_position + 1,
                    QTextCursor.MoveMode.KeepAnchor,
                )
                char_format = QTextCharFormat()
                char_format.setFontPointSize(80.0)
                cursor.mergeCharFormat(char_format)
                self.app.processEvents()

                block = item.document().firstBlock()
                line = block.layout().lineAt(0)
                widths = [
                    item.layout.get_char_fontfmt(0, position).tbr.width()
                    for position in range(2)
                ]
                self.assertEqual(
                    (line.textStart(), line.textLength()), (0, 2)
                )
                self.assertAlmostEqual(
                    item.layout._line_record(block, 0)['base_width'],
                    max(widths),
                )

    def test_joined_punctuation_stops_at_tate_chu_yoko_boundary(self):
        item = self._make_item('……', letter_spacing=1.5)
        item.startEdit()
        cursor = item.textCursor()
        cursor.setPosition(1)
        cursor.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
        item.setTextCursor(cursor)
        item.setTateChuYoko(True)
        self.app.processEvents()

        block = item.document().firstBlock()
        layout = block.layout()
        self.assertEqual(
            (layout.lineAt(0).textStart(), layout.lineAt(0).textLength()),
            (0, 1),
        )
        self.assertIsNotNone(item.layout.tate_chu_yoko_cell_rect(block, 1))

    def test_leading_spaces_keep_following_punctuation_joined(self):
        item = self._make_item('  ……水', letter_spacing=1.5)
        block = item.document().firstBlock()
        layout = block.layout()

        self.assertEqual(
            (layout.lineAt(0).textStart(), layout.lineAt(0).textLength()),
            (0, 4),
        )
        self.assertEqual(layout.lineForTextPosition(4).textStart(), 4)

    def test_selection_uses_vertical_glyph_and_space_cells(self):
        for glyph_slant_angle, selection_case in product(
            (0.0, 15.0),
            (
                ('——', 0, 1, 0, 0),
                ('木   水', 2, 3, 0, 2),
            ),
        ):
            text, start, end, line_number, selected_cell = selection_case
            with self.subTest(
                text=text, glyph_slant_angle=glyph_slant_angle
            ):
                item = self._make_item(text)
                item.set_text_transform(TextTransformStack(
                    glyph_slant_angle=glyph_slant_angle
                ))
                block = item.document().firstBlock()
                line = block.layout().lineAt(line_number)
                cells = item.layout._vertical_line_cells(
                    block, line_number
                )
                context = self._selection_context(item, start, end)
                image = QImage(
                    240,
                    320,
                    QImage.Format.Format_ARGB32_Premultiplied,
                )
                image.fill(Qt.GlobalColor.transparent)
                painter = QPainter(image)
                try:
                    item.layout.draw(painter, context)
                finally:
                    painter.end()

                width = item.layout._vertical_line_width(
                    block, line_number
                )
                sample_x = round(line.x() + width - 1.0)
                selected = cells[selected_cell]
                selected_y = round((selected[2] + selected[3]) / 2)
                self.assertEqual(
                    image.pixelColor(sample_x, selected_y),
                    Qt.GlobalColor.red,
                )
                unselected = cells[
                    selected_cell + 1
                    if selected_cell + 1 < len(cells)
                    else selected_cell - 1
                ]
                unselected_y = round(
                    (unselected[2] + unselected[3]) / 2
                )
                self.assertNotEqual(
                    image.pixelColor(sample_x, unselected_y),
                    Qt.GlobalColor.red,
                )

    def test_selection_background_overlays_inline_background(self):
        item = self._make_item('木水')
        cursor = QTextCursor(item.document())
        cursor.setPosition(0)
        cursor.setPosition(1, QTextCursor.MoveMode.KeepAnchor)
        inline_format = QTextCharFormat()
        inline_format.setBackground(QColor('blue'))
        cursor.mergeCharFormat(inline_format)

        context = self._selection_context(item, 0, 1)
        block = item.document().firstBlock()
        line = block.layout().lineAt(0)
        cell = item.layout._vertical_line_cells(block, 0)[0]
        width = item.layout._vertical_line_width(block, 0)
        image = QImage(
            240,
            320,
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            item.layout.draw(painter, context)
        finally:
            painter.end()

        y = round((cell[2] + cell[3]) / 2)
        for x in (
            round(line.x() + 1.0),
            round(line.x() + width - 1.0),
        ):
            self.assertEqual(
                image.pixelColor(x, y), Qt.GlobalColor.red
            )

    def test_selected_glyph_geometry_is_reused_until_relayout(self):
        item = self._make_item('木火水')
        context = self._selection_context(item, 0, 3)
        image = QImage(
            240,
            320,
            QImage.Format.Format_ARGB32_Premultiplied,
        )

        def draw() -> None:
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            try:
                item.layout.draw(painter, context)
            finally:
                painter.end()

        draw()
        cache_size = len(item.layout._selection_geometry_cache)
        self.assertGreater(cache_size, 0)
        draw()
        self.assertEqual(
            len(item.layout._selection_geometry_cache), cache_size
        )

        item.layout.reLayout()
        self.assertEqual(item.layout._selection_geometry_cache, {})

    def test_left_right_moves_between_vertical_columns(self):
        probe = self._make_item('A' * 40, height=180)

        def column_positions(item: TextBlkItem) -> List[List[int]]:
            block = item.document().firstBlock()
            layout = block.layout()
            columns = {}
            for line_number in range(layout.lineCount()):
                line = layout.lineAt(line_number)
                columns.setdefault(float(line.x()), []).append(
                    block.position() + line.textStart()
                )
            return [columns[x] for x in sorted(columns, reverse=True)]

        capacity = max(map(len, column_positions(probe)))
        item = self._make_item('A' * (capacity * 3 + 1), height=180)
        columns = column_positions(item)
        self.assertEqual([len(column) for column in columns], [
            capacity,
            capacity,
            capacity,
            1,
        ])

        scene = QGraphicsScene()
        scene.addItem(item)
        item.startEdit()
        original_text = item.toPlainText()
        item.document().clearUndoRedoStacks()
        item.updateUndoSteps()

        def set_position(position: int) -> None:
            cursor = item.textCursor()
            cursor.setPosition(position)
            item.setTextCursor(cursor)

        def press(
            key: Qt.Key,
            modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
        ) -> None:
            item.keyPressEvent(QKeyEvent(
                QEvent.Type.KeyPress,
                key,
                modifiers,
            ))

        start = columns[1][1]
        set_position(start)
        press(Qt.Key.Key_Left)
        self.assertEqual(item.textCursor().position(), columns[2][1])
        press(Qt.Key.Key_Right)
        self.assertEqual(item.textCursor().position(), start)

        set_position(start)
        press(Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(
            (item.textCursor().position(), item.textCursor().anchor()),
            (columns[2][1], start),
        )

        # A short column clamps the first move, but the original visual row is
        # retained when moving back into a taller neighboring column.
        sticky_start = columns[2][-1]
        set_position(sticky_start)
        press(Qt.Key.Key_Left)
        self.assertEqual(item.textCursor().position(), len(original_text))
        press(Qt.Key.Key_Right)
        self.assertEqual(item.textCursor().position(), sticky_start)

        self.assertEqual(item.toPlainText(), original_text)
        self.assertEqual(item.document().availableUndoSteps(), 0)

    def test_up_down_moves_between_each_vertical_character_stop(self) -> None:
        item = self._make_item('t   est')
        scene = QGraphicsScene()
        scene.addItem(item)
        item.startEdit()
        original_text = item.toPlainText()
        item.document().clearUndoRedoStacks()
        item.updateUndoSteps()

        def set_position(position: int) -> None:
            cursor = item.textCursor()
            cursor.setPosition(position)
            item.setTextCursor(cursor)

        def press(
            key: Qt.Key,
            modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
        ) -> None:
            item.keyPressEvent(QKeyEvent(
                QEvent.Type.KeyPress,
                key,
                modifiers,
            ))

        set_position(0)
        for expected in range(1, len(original_text) + 1):
            press(Qt.Key.Key_Down)
            self.assertEqual(item.textCursor().position(), expected)
        press(Qt.Key.Key_Down)
        self.assertEqual(item.textCursor().position(), len(original_text))

        for expected in range(len(original_text) - 1, -1, -1):
            press(Qt.Key.Key_Up)
            self.assertEqual(item.textCursor().position(), expected)
        press(Qt.Key.Key_Up)
        self.assertEqual(item.textCursor().position(), 0)

        set_position(2)
        press(Qt.Key.Key_Down)
        self.assertEqual(item.textCursor().position(), 3)
        press(Qt.Key.Key_Up)
        self.assertEqual(item.textCursor().position(), 2)
        press(Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(
            (item.textCursor().position(), item.textCursor().anchor()),
            (3, 2),
        )
        press(Qt.Key.Key_Down)
        self.assertEqual(
            (item.textCursor().position(), item.textCursor().anchor()),
            (3, 3),
        )

        set_position(3)
        press(Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(
            (item.textCursor().position(), item.textCursor().anchor()),
            (2, 3),
        )
        press(Qt.Key.Key_Up)
        self.assertEqual(
            (item.textCursor().position(), item.textCursor().anchor()),
            (2, 2),
        )

        self.assertEqual(item.toPlainText(), original_text)
        self.assertEqual(item.document().availableUndoSteps(), 0)

    def test_vertical_up_down_preserves_unicode_character_boundaries(
        self,
    ) -> None:
        item = self._make_item('\U0001f600e\u0301\u6728')
        scene = QGraphicsScene()
        scene.addItem(item)
        item.startEdit()

        cursor = item.textCursor()
        cursor.setPosition(0)
        item.setTextCursor(cursor)
        positions = [0]
        while positions[-1] < 5:
            item.keyPressEvent(QKeyEvent(
                QEvent.Type.KeyPress,
                Qt.Key.Key_Down,
                Qt.KeyboardModifier.NoModifier,
            ))
            next_position = item.textCursor().position()
            self.assertNotEqual(next_position, positions[-1])
            positions.append(next_position)

        self.assertEqual(positions, [0, 2, 4, 5])


if __name__ == '__main__':
    unittest.main()
