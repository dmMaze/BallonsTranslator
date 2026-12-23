import json
import os
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QColor, QWheelEvent
from qtpy.QtWidgets import QApplication, QHBoxLayout, QWidget

from ballontranslator.ui import original_view
from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.original_view import OriginalPageView, SideBySideSplitter
from ballontranslator.utils.config import ProgramConfig
from ballontranslator.utils.proj_imgtrans import ProjImgTrans

ORIGINAL = (200, 40, 40)
CLEANED = (240, 240, 240)


def page(color, width: int = 600, height: int = 900) -> np.ndarray:
    return np.full((height, width, 3), color, np.uint8)


class OriginalViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.canvas = Canvas()
        self.project = ProjImgTrans()
        self.project.img_array = page(ORIGINAL)
        self.project.inpainted_array = page(CLEANED)
        self.canvas.imgtrans_proj = self.project
        self.view = OriginalPageView(self.canvas)
        self.split = SideBySideSplitter(self.canvas.gv, self.view)
        self.window = QWidget()
        layout = QHBoxLayout(self.window)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.split)
        self.window.resize(1000, 600)
        self.window.show()
        self.canvas.updateCanvas()
        self.settle()

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        self.canvas.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def settle(self) -> None:
        for _ in range(3):
            QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
            self.app.processEvents()

    def shown_color(self) -> QColor:
        picture = self.view.scene().items()[0].pixmap().toImage()
        return picture.pixelColor(picture.width() // 2, picture.height() // 2)

    def original_share(self) -> float:
        sizes = self.split.sizes()
        return sizes[self.split.indexOf(self.view)] / sum(sizes)

    def test_hidden_until_asked_then_shows_the_page_as_it_came(self):
        self.assertFalse(self.view.isVisible())
        self.split.setOriginalSide('left')
        self.settle()
        self.assertTrue(self.view.isVisible())
        self.assertEqual(self.split.widget(0), self.view)
        self.assertEqual(self.shown_color().getRgb()[:3], ORIGINAL)

        self.split.setOriginalSide('right')
        self.settle()
        self.assertEqual(self.split.widget(1), self.view)
        self.split.setOriginalSide('off')
        self.settle()
        self.assertFalse(self.view.isVisible())
        self.assertEqual(self.split.sizes()[self.split.indexOf(self.canvas.gv)], sum(self.split.sizes()))

    def test_follows_the_editors_zoom_and_scrolling_both_ways(self):
        self.split.setOriginalSide('left')
        self.settle()
        self.canvas.scaleImage(2.0)
        self.settle()
        self.assertEqual(self.view.scene().items()[0].scale(), self.canvas.scale_factor)
        self.assertEqual(self.view.sceneRect(), self.canvas.sceneRect())

        editor = self.canvas.gv.verticalScrollBar()
        mine = self.view.verticalScrollBar()
        editor.setValue(editor.maximum() // 2)
        self.assertEqual(mine.value(), editor.value())
        mine.setValue(mine.value() - 50)
        self.assertEqual(editor.value(), mine.value())

    def test_ctrl_and_the_wheel_over_the_original_zoom_the_editor(self):
        self.split.setOriginalSide('left')
        self.settle()
        before = self.canvas.scale_factor
        event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, 120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        self.view.wheelEvent(event)
        self.settle()
        self.assertGreater(self.canvas.scale_factor, before)
        self.assertEqual(self.view.scene().items()[0].scale(), self.canvas.scale_factor)

    def test_a_page_changed_while_hidden_is_shown_when_it_comes_back(self):
        self.split.setOriginalSide('left')
        self.settle()
        self.split.setOriginalSide('off')
        self.project.img_array = page((30, 90, 200))
        self.canvas.updateCanvas()
        self.split.setOriginalSide('left')
        self.settle()
        self.assertEqual(self.shown_color().getRgb()[:3], (30, 90, 200))

    def test_the_share_starts_even_holds_on_resize_and_snaps_with_shift(self):
        self.split.setOriginalSide('left')
        self.settle()
        self.assertAlmostEqual(self.original_share(), 0.5, delta=0.01)

        total = sum(self.split.sizes())
        self.split.moveSplitter(total // 4, 1)
        self.settle()
        self.assertAlmostEqual(self.original_share(), 0.25, delta=0.01)
        self.window.resize(700, 600)
        self.settle()
        self.assertAlmostEqual(self.original_share(), 0.25, delta=0.01)

        with patch.object(original_view.QApplication, 'keyboardModifiers',
                          return_value=Qt.KeyboardModifier.ShiftModifier):
            self.split.moveSplitter(round(sum(self.split.sizes()) * 0.37), 1)
            self.settle()
        self.assertAlmostEqual(self.original_share(), 1 / 3, delta=0.01)

        # Shown again, it starts even again.
        self.split.setOriginalSide('off')
        self.split.setOriginalSide('right')
        self.settle()
        self.assertAlmostEqual(self.original_share(), 0.5, delta=0.01)

    def test_an_invalid_saved_side_is_discarded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'config.json')
            with open(path, 'w', encoding='utf8') as f:
                json.dump({'original_side_by_side': 'above'}, f)
            with self.assertLogs('BallonTranslator', level='WARNING'):
                config = ProgramConfig.load(path)
        self.assertEqual(config.original_side_by_side, 'off')
        self.assertEqual(ProgramConfig().original_side_by_side, 'off')


if __name__ == '__main__':
    unittest.main()
