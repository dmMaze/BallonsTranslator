import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent, QRect
from qtpy.QtWidgets import QApplication, QVBoxLayout, QWidget

from ballontranslator.ui import shared_widget as SW
from ballontranslator.ui.adaptive_wrap_layout import unwrapped_minimum_width
from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.drawingpanel import DrawingPanel
from ballontranslator.ui.llm_context_editor import LLMContextEditor
from ballontranslator.ui.mainwindow import SidePanelStack
from ballontranslator.ui.misc import parse_stylesheet
from ballontranslator.ui.text_engine.formatting.panel import FontFormatPanel
from ballontranslator.utils import config as C, shared
from ballontranslator.utils.fontformat import FontFormat
from ballontranslator.utils.proj_imgtrans import ProjImgTrans

FORMAT_CONTROLS = (
    'colorPicker', 'familybox', 'reloadFontsButton', 'fontWeightBox',
    'fontsizebox', 'letterSpacingLabel', 'letterSpacingBox',
    'lineSpacingLabel', 'lineSpacingBox', 'bubbleShapeChecker',
    'alignBtnGroup', 'formatBtnGroup', 'verticalChecker',
    'tateChuYokoChecker', 'romanAlignmentChecker', 'foldTextBtn',
    'sourceBtn', 'transBtn',
)
DRAWING_CONTROLS = (
    'handTool', 'inpaintTool', 'penTool', 'rectTool', 'shapeTool',
    'maskTransperancySlider',
)


def _places(panel, names):
    places = {}
    for name in names:
        widget = getattr(panel, name, None)
        if widget is not None and widget.isVisible():
            places[name] = QRect(widget.mapTo(panel, widget.rect().topLeft()), widget.size())
    return places


def _overlaps(places):
    names = list(places)
    return [
        (first, second)
        for index, first in enumerate(names)
        for second in names[index + 1:]
        if places[first].intersects(places[second])
    ]


class SidePanelWidthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.canvas = Canvas()
        canvas_patch = patch.object(SW, 'canvas', self.canvas)
        canvas_patch.start()
        self.addCleanup(canvas_patch.stop)
        self.addCleanup(setattr, C, 'active_format', C.active_format)
        self.addCleanup(QCoreApplication.sendPostedEvents, None, QEvent.Type.DeferredDelete)
        self.addCleanup(self.canvas.deleteLater)
        self.addCleanup(self.canvas.gv.deleteLater)

    def _format_panel(self) -> FontFormatPanel:
        with patch.object(shared, 'register_view_widget', lambda *_: None, create=True):
            panel = FontFormatPanel(self.app)
        panel.global_format = FontFormat()
        panel.set_active_format(panel.global_format)
        return panel

    def _hosted(self, panel: QWidget) -> QWidget:
        """Put a panel in a child widget, as the window's side panel holds it, with room below.

        The window carries the app's stylesheet, as the main window does:
        it sets the controls' real sizes.
        """
        window = QWidget()
        window.setStyleSheet(parse_stylesheet('eva-light'))
        host = QWidget(window)
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        layout.addStretch()
        window.resize(1200, 900)
        window.show()
        self.addCleanup(window.deleteLater)
        return host

    def _resize(self, host: QWidget, width: int) -> None:
        host.setGeometry(0, 0, width, 900)
        for _ in range(3):
            QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
            self.app.processEvents()

    def test_the_text_panel_wraps_its_rows_instead_of_overlapping_them(self):
        panel = self._format_panel()
        host = self._hosted(panel)
        single_row = unwrapped_minimum_width(panel)
        least = panel.minimumSizeHint().width()
        self.assertLess(least, single_row, 'the panel can be narrower than one row of controls')

        self._resize(host, 900)
        wide_height = panel.height()
        self._resize(host, single_row)
        self.assertEqual(panel.height(), wide_height, 'no row wraps at the single-row width')
        self.assertEqual(_overlaps(_places(panel, FORMAT_CONTROLS)), [])

        for width in ((single_row + least) // 2, least):
            self._resize(host, width)
            self.assertEqual(_overlaps(_places(panel, FORMAT_CONTROLS)), [], f'at {width} pixels')
            self.assertGreater(panel.height(), wide_height, f'rows wrapped at {width} pixels')

    def test_an_open_section_is_not_cut_off_at_the_panels_narrowest(self):
        panel = self._format_panel()
        host = self._hosted(panel)
        area = panel.texteffect_panel
        area.set_expend_area(True, set_config=False)
        self._resize(host, panel.minimumSizeHint().width())
        # Horizontal scrolling is off, so content wider than the view is cut.
        self.assertGreaterEqual(
            area.viewport().width(),
            area.scrollContent.minimumSizeHint().width(),
        )

    def test_the_drawing_tools_wrap_without_running_into_the_rows_below(self):
        panel = DrawingPanel(self.canvas)
        host = self._hosted(panel)
        # The hand tool has no settings below the tools, so the tool row is
        # what holds the panel's width.
        if not panel.handTool.isChecked():
            panel.handTool.click()
        self._resize(host, 900)
        single_row = unwrapped_minimum_width(panel)
        least = panel.minimumSizeHint().width()
        self.assertLess(least, single_row)

        for width in (single_row, least):
            self._resize(host, width)
            self.assertEqual(_overlaps(_places(panel, DRAWING_CONTROLS)), [], f'at {width} pixels')

    def test_side_panels_open_at_their_former_widths_and_can_be_narrower(self):
        editor = LLMContextEditor(QWidget(), ProjImgTrans())
        self.addCleanup(editor.deleteLater)
        self.assertEqual(editor.sizeHint().width(), 300)
        self.assertLess(editor.minimumWidth(), 300)

        stack = SidePanelStack()
        drawing = DrawingPanel(self.canvas)
        text = self._format_panel()
        stack.addWidget(drawing)
        stack.addWidget(text)
        self._hosted(stack)
        opening = max(unwrapped_minimum_width(drawing), unwrapped_minimum_width(text))
        self.assertEqual(stack.sizeHint().width(), opening)
        self.assertLess(stack.minimumSizeHint().width(), opening)

    def test_the_right_panel_is_as_narrow_as_the_panel_on_show_allows(self):
        stack = SidePanelStack()
        drawing = DrawingPanel(self.canvas)
        text = self._format_panel()
        stack.addWidget(drawing)
        stack.addWidget(text)
        self._hosted(stack)
        # A drawing tool with settings makes the drawing panel the wider one.
        if not drawing.penTool.isChecked():
            drawing.penTool.click()
        self.assertGreater(drawing.minimumSizeHint().width(), text.minimumSizeHint().width())

        stack.setCurrentWidget(text)
        self.assertEqual(stack.minimumSizeHint().width(), text.minimumSizeHint().width())
        stack.setCurrentWidget(drawing)
        self.assertEqual(stack.minimumSizeHint().width(), drawing.minimumSizeHint().width())

        # The hand tool has no settings, so the drawing panel alone could be
        # narrower than the panel's least width.
        drawing.handTool.click()
        self.assertLess(drawing.minimumSizeHint().width(), SidePanelStack.LEAST_WIDTH)
        self.assertEqual(stack.minimumSizeHint().width(), SidePanelStack.LEAST_WIDTH)


if __name__ == '__main__':
    unittest.main()
