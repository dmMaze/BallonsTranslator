import os
import sys
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from qtpy.QtGui import QCursor, QMouseEvent
from qtpy.QtWidgets import (
    QApplication,
    QGraphicsRectItem,
    QGraphicsView,
    QHBoxLayout,
    QStackedWidget,
    QWidget,
)
from qtpy.QtTest import QSignalSpy, QTest

from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.drawingpanel import DrawingPanel


def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


_APP = qapp()


class InitialCanvasCursorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = Canvas()
        self.view = self.canvas.gv
        # Place the view under the pointer without sending it a mouse move.
        self.view.resize(400, 400)
        self.view.move(QCursor.pos() - QPoint(150, 150))
        self.view.show()
        _APP.processEvents()
        self.view.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.canvas.set_canvas_cursor(Qt.CursorShape.CrossCursor)

    def tearDown(self) -> None:
        self.view.close()
        self.view.deleteLater()
        self.canvas.deleteLater()
        _APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def _leave_paint_mode(self) -> None:
        # Some headless Qt plugins omit the initial enter event. Exercise
        # cursor restoration under the pointer even on those platforms.
        self.view.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, True)
        self.assertIs(self.view.itemAt(self.view.mapFromGlobal(QCursor.pos())), self.canvas.baseLayer)
        self.canvas.setPaintMode(False)
        self.assertFalse(self.canvas.baseLayer.hasCursor())
        self.assertTrue(self.view.underMouse())
        self.assertEqual(self.view.viewport().cursor().shape(), Qt.CursorShape.OpenHandCursor)

    def test_leave_paint_mode_before_first_mouse_move(self) -> None:
        self._leave_paint_mode()

    def test_ignored_mouse_move_does_not_enable_native_cursor_restore(self) -> None:
        viewport = self.view.viewport()
        pos = QCursor.pos()
        move = QMouseEvent(
            QEvent.Type.MouseMove, QPointF(viewport.mapFromGlobal(pos)), QPointF(pos),
            Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
        self.view.setEnabled(False)
        _APP.sendEvent(viewport, move)
        self.view.setEnabled(True)
        self._leave_paint_mode()


class CanvasCursorLifecycleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.canvas = Canvas()
        cls.panel = DrawingPanel(cls.canvas)
        cls.text_panel = QWidget()
        cls.stack = QStackedWidget()
        cls.stack.addWidget(cls.panel)
        cls.stack.addWidget(cls.text_panel)

        cls.window = QWidget()
        layout = QHBoxLayout(cls.window)
        layout.addWidget(cls.canvas.gv)
        layout.addWidget(cls.stack)
        cls.window.resize(700, 400)
        cls.canvas.setSceneRect(0, 0, 300, 300)
        cls.canvas.baseLayer.setRect(QRectF(0, 0, 300, 300))

        cls.text_cursor_item = QGraphicsRectItem(
            QRectF(80, 80, 120, 120),
            cls.canvas.textLayer,
        )
        cls.text_cursor_item.setAcceptHoverEvents(True)
        cls.text_cursor_item.setCursor(Qt.CursorShape.IBeamCursor)

        cls.window.show()
        _APP.processEvents()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.window.close()
        _APP.processEvents()

    def setUp(self) -> None:
        self.canvas.clearToolStates()
        self.canvas.clear_states()
        self.stack.setCurrentIndex(0)
        self.canvas.editor_index = 0
        self.canvas.textLayer.show()
        self.panel.penTool.setChecked(True)
        self.panel.on_use_pentool()
        _APP.processEvents()

    def _move_to_scene(self, x: float, y: float) -> None:
        QTest.mouseMove(
            self.canvas.gv.viewport(),
            self.canvas.gv.mapFromScene(QPointF(x, y)),
        )
        _APP.processEvents()

    def test_drawing_cursor_survives_hidden_text_item_hover_leave(self) -> None:
        self.stack.setCurrentIndex(1)
        self.canvas.editor_index = 1
        self.canvas.setPaintMode(False)
        self.canvas.textLayer.show()
        self._move_to_scene(250, 250)
        self._move_to_scene(120, 120)
        self.assertEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.IBeamCursor,
        )

        self.stack.setCurrentIndex(0)
        self.canvas.editor_index = 0
        self.canvas.setPaintMode(True)
        self.canvas.textLayer.hide()
        self._move_to_scene(250, 250)

        cursor = self.canvas.gv.viewport().cursor()
        self.assertEqual(cursor.shape(), Qt.CursorShape.BitmapCursor)
        self.assertFalse(cursor.pixmap().isNull())

        self.panel.on_use_handtool()
        self._move_to_scene(250, 250)
        self.assertEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.OpenHandCursor,
        )

    def test_text_block_creation_crosshair_is_released(self) -> None:
        self.stack.setCurrentIndex(1)
        self.canvas.editor_index = 1
        self.canvas.setPaintMode(False)
        self.canvas.textLayer.show()
        self._move_to_scene(250, 250)

        self.canvas.startCreateTextblock(QPointF(40, 40))
        self.canvas.txtblkShapeControl.hide()
        self.canvas.gv.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        self._move_to_scene(251, 250)
        self.assertEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.CrossCursor,
        )

        self.canvas.endCreateTextblock()
        self.assertNotEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.CrossCursor,
        )

        self.canvas.startCreateTextblock(QPointF(40, 40))
        self.canvas.editor_index = 0
        self.canvas.setPaintMode(True)
        self.assertNotEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.CrossCursor,
        )
        self.assertFalse(self.canvas.txtblkShapeControl.isVisible())

    def test_rect_and_scale_cursor_return_to_the_active_tool(self) -> None:
        self._move_to_scene(250, 250)
        self.panel.on_use_recttool()
        rect_cursor = QCursor(self.canvas.gv.viewport().cursor())
        self.canvas.startCreateTextblock(QPointF(40, 40), hide_control=True)
        self.canvas.clear_states()
        self.assertEqual(self.canvas.gv.viewport().cursor(), rect_cursor)

        self.panel.on_use_pentool()
        self.panel.setPenToolWidth(30)
        self._move_to_scene(100, 100)
        self.panel.on_begin_scale_tool(QPointF(100, 100))
        self._move_to_scene(101, 100)
        scale_cursor = QCursor(self.canvas.gv.viewport().cursor())
        self.assertIsNotNone(self.panel.scale_tool_pos)
        self.assertEqual(scale_cursor, self.panel.scale_circle.cursor())

        self.canvas.on_activation_changed()
        self._move_to_scene(100, 100)
        self.assertIsNone(self.panel.scale_tool_pos)
        self.assertNotEqual(self.canvas.gv.viewport().cursor(), scale_cursor)

    def test_inpaint_cursor_uses_the_same_scene_owner(self) -> None:
        self._move_to_scene(250, 250)
        self.panel.on_use_pentool()
        pen_cursor = QCursor(self.canvas.gv.viewport().cursor())

        self.panel.on_use_inpainttool()
        inpaint_cursor = QCursor(self.canvas.gv.viewport().cursor())
        self.assertEqual(inpaint_cursor.shape(), Qt.CursorShape.BitmapCursor)
        self.assertNotEqual(inpaint_cursor, pen_cursor)

        self._move_to_scene(120, 120)
        self.assertEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.IBeamCursor,
        )
        self.canvas.textLayer.hide()
        self._move_to_scene(250, 250)
        self.assertEqual(self.canvas.gv.viewport().cursor(), inpaint_cursor)

    def test_brush_thickness_controls_commit_once_and_stay_synchronized(
        self,
    ) -> None:
        original_pen_width = self.panel.pentool_pen.widthF()
        original_inpaint_width = self.panel.inpaint_pen.widthF()
        try:
            pen_spinbox = self.panel.penConfigPanel.thicknessSpinBox
            pen_slider = self.panel.penConfigPanel.thicknessSlider
            pen_changes = QSignalSpy(
                self.panel.penConfigPanel.thicknessChanged
            )
            previous_slider_value = pen_slider.value()
            pen_spinbox.setFocus()
            pen_spinbox.selectAll()
            QTest.keyClicks(pen_spinbox, '22')
            _APP.processEvents()
            self.assertEqual(pen_slider.value(), previous_slider_value)
            self.assertEqual(len(pen_changes), 0)
            self.assertEqual(
                self.panel.pentool_pen.widthF(), original_pen_width
            )

            QTest.keyClick(pen_spinbox, Qt.Key.Key_Tab)
            _APP.processEvents()
            self.assertEqual(pen_slider.value(), 22)
            self.assertEqual(self.panel.pentool_pen.widthF(), 22)
            self.assertEqual(len(pen_changes), 1)
            self.assertEqual(pen_changes[0][0], 22)

            pen_slider.setFocus()
            pen_slider.setValue(35)
            _APP.processEvents()
            self.assertEqual(pen_spinbox.value(), 35)
            self.assertEqual(self.panel.pentool_pen.widthF(), 35)
            self.assertEqual(len(pen_changes), 2)
            self.assertEqual(pen_changes[1][0], 35)

            self.panel.on_use_inpainttool()
            inpaint_spinbox = self.panel.inpaintConfigPanel.thicknessSpinBox
            inpaint_changes = QSignalSpy(
                self.panel.inpaintConfigPanel.thicknessChanged
            )
            inpaint_spinbox.setFocus()
            inpaint_spinbox.setValue(48)
            _APP.processEvents()
            self.assertEqual(
                self.panel.inpaintConfigPanel.thicknessSlider.value(), 48
            )
            self.assertEqual(self.panel.inpaint_pen.widthF(), 48)
            self.assertEqual(len(inpaint_changes), 1)
            self.assertEqual(inpaint_changes[0][0], 48)
        finally:
            self.panel.penConfigPanel.thicknessSpinBox.clearFocus()
            self.panel.inpaintConfigPanel.thicknessSpinBox.clearFocus()
            self.panel.setPenToolWidth(original_pen_width)
            self.panel.penConfigPanel.thicknessSlider.setValue(
                int(original_pen_width)
            )
            self.panel.setInpaintToolWidth(original_inpaint_width)
            self.panel.inpaintConfigPanel.thicknessSlider.setValue(
                int(original_inpaint_width)
            )
            self.panel.on_use_pentool()

    def test_brush_thickness_slider_uses_logarithmic_track(self) -> None:
        slider = self.panel.penConfigPanel.thicknessSlider
        original_pen_width = self.panel.pentool_pen.widthF()
        try:
            slider.setFocus()
            midpoint = QPoint(
                slider.handle.width() // 2 + slider.grooveLength // 2,
                slider.height() // 2,
            )
            QTest.mouseClick(
                slider,
                Qt.MouseButton.LeftButton,
                pos=midpoint,
            )
            _APP.processEvents()

            self.assertIn(slider.value(), range(30, 34))
            self.assertEqual(
                self.panel.penConfigPanel.thicknessSpinBox.value(),
                slider.value(),
            )
            self.assertEqual(
                self.panel.pentool_pen.widthF(), slider.value()
            )

            slider.setValue(100)
            self.assertGreater(slider.handle.x(), slider.grooveLength // 2)
        finally:
            slider.clearFocus()
            self.panel.setPenToolWidth(original_pen_width)
            slider.setValue(int(original_pen_width))

    def test_native_and_item_cursors_return_after_canvas_cursor_release(self) -> None:
        self.panel.on_use_handtool()
        self.canvas.setPaintMode(False)
        self.canvas.setPaintMode(False)
        self.assertEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.OpenHandCursor,
        )

        self.stack.setCurrentIndex(1)
        self.canvas.editor_index = 1
        self.canvas.textLayer.show()
        self.canvas.startCreateTextblock(QPointF(40, 40))
        self.canvas.clear_states()
        self.assertEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.OpenHandCursor,
        )

        self._move_to_scene(250, 250)
        self._move_to_scene(120, 120)
        self.assertEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.IBeamCursor,
        )

    def test_hidden_drawing_tool_cannot_claim_text_cursor(self) -> None:
        self.stack.setCurrentIndex(1)
        self.canvas.editor_index = 1
        self.canvas.setPaintMode(False)
        self.canvas.textLayer.show()
        self._move_to_scene(250, 250)
        self._move_to_scene(120, 120)

        self.panel.setPenCursor()
        self._move_to_scene(120, 120)
        self.assertEqual(
            self.canvas.gv.viewport().cursor().shape(),
            Qt.CursorShape.IBeamCursor,
        )


if __name__ == '__main__':
    unittest.main()
