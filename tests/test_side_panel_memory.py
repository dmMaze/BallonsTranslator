import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtTest import QSignalSpy
from qtpy.QtWidgets import QApplication, QSplitter, QWidget

from ballontranslator.ui.llm_context_editor import LLMContextEditor
from ballontranslator.ui.mainwindow import MainWindow, SidePanelStack
from ballontranslator.utils.config import ProgramConfig, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class SidePanelMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        for name in ('left_panel_width', 'right_panel_width'):
            patcher = patch.object(pcfg, name, 0)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(QCoreApplication.sendPostedEvents, None, QEvent.Type.DeferredDelete)

    def _load(self, saved: dict) -> ProgramConfig:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'config.json')
            with open(path, 'w', encoding='utf8') as f:
                json.dump(saved, f)
            return ProgramConfig.load(path)

    def test_saved_widths_load_and_invalid_ones_are_discarded(self):
        config = self._load({})
        self.assertEqual((config.left_panel_width, config.right_panel_width), (0, 0))

        config = self._load({'left_panel_width': 180, 'right_panel_width': 290})
        self.assertEqual((config.left_panel_width, config.right_panel_width), (180, 290))

        with self.assertLogs('BallonTranslator', level='WARNING') as logs:
            config = self._load({'left_panel_width': 'wide', 'right_panel_width': -5})
        self.assertEqual((config.left_panel_width, config.right_panel_width), (0, 0))
        self.assertTrue(any('left_panel_width' in line for line in logs.output))
        self.assertTrue(any('right_panel_width' in line for line in logs.output))

    def test_side_panels_open_at_their_remembered_widths(self):
        editor = LLMContextEditor(QWidget(), ProjImgTrans())
        self.addCleanup(editor.deleteLater)
        self.assertEqual(editor.sizeHint().width(), 300)
        pcfg.left_panel_width = 180
        self.assertEqual(editor.sizeHint().width(), 180)

        stack = SidePanelStack()
        self.addCleanup(stack.deleteLater)
        page = QWidget()
        page.setMinimumWidth(SidePanelStack.LEAST_WIDTH + 20)
        stack.addWidget(page)
        pcfg.right_panel_width = 290
        self.assertEqual(stack.sizeHint().width(), 290)

    def test_a_remembered_width_below_the_pages_minimum_returns_once_it_fits(self):
        pcfg.right_panel_width = SidePanelStack.LEAST_WIDTH + 10
        window = QWidget()
        self.addCleanup(window.deleteLater)
        splitter = QSplitter(Qt.Orientation.Horizontal, window)
        splitter.addWidget(QWidget())
        stack = SidePanelStack()
        page = QWidget()
        page.setMinimumWidth(SidePanelStack.LEAST_WIDTH + 60)
        stack.addWidget(page)
        splitter.addWidget(stack)
        splitter.setStretchFactor(0, 10)
        splitter.setStretchFactor(1, 0)
        splitter.resize(1000, 400)
        window.resize(1000, 400)
        window.show()
        self.app.processEvents()
        # The page needs more room than was remembered, so it gets it.
        self.assertEqual(splitter.sizes()[1], SidePanelStack.LEAST_WIDTH + 60)

        page.setMinimumWidth(0)
        for _ in range(3):
            QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
            self.app.processEvents()
        self.assertEqual(splitter.sizes()[1], SidePanelStack.LEAST_WIDTH + 10)

    def test_only_dragging_a_panels_own_divider_remembers_its_width(self):
        window = QWidget()
        self.addCleanup(window.deleteLater)
        splitter = QSplitter(Qt.Orientation.Horizontal, window)
        editor = LLMContextEditor(QWidget(), ProjImgTrans())
        stack = SidePanelStack()
        stack.addWidget(QWidget())
        splitter.addWidget(editor)
        splitter.addWidget(QWidget())
        splitter.addWidget(stack)
        splitter.resize(1200, 600)
        window.resize(1200, 600)
        window.show()
        self.app.processEvents()
        # The window's own slot, given the parts of the window it reads.
        owner = SimpleNamespace(
            comicTransSplitter=splitter,
            llmContextEditor=editor,
            rightComicTransStackPanel=stack,
        )
        moves = QSignalSpy(splitter.splitterMoved)

        def drag(position: int, handle: int) -> None:
            before = len(moves)
            splitter.moveSplitter(position, handle)
            self.app.processEvents()
            self.assertEqual(len(moves), before + 1)
            MainWindow.on_side_panel_dragged(owner, *moves[-1])

        drag(180, 1)
        self.assertEqual((pcfg.left_panel_width, pcfg.right_panel_width), (180, 0))
        right_edge = splitter.width() - 260 - splitter.handleWidth()
        drag(right_edge, 2)
        self.assertEqual(pcfg.right_panel_width, splitter.sizes()[2])
        self.assertEqual(pcfg.left_panel_width, 180)

        # Dragged shut, the left panel keeps the width it had.
        drag(0, 1)
        self.assertEqual(splitter.sizes()[0], 0)
        self.assertEqual(pcfg.left_panel_width, 180)

        # Sizes set by code are not drags and are not remembered.
        remembered = (pcfg.left_panel_width, pcfg.right_panel_width)
        before = len(moves)
        splitter.setSizes([250, 650, 300])
        self.app.processEvents()
        self.assertEqual(len(moves), before)
        self.assertEqual((pcfg.left_panel_width, pcfg.right_panel_width), remembered)


if __name__ == '__main__':
    unittest.main()
