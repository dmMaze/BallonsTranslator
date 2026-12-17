import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtTest import QSignalSpy
from qtpy.QtWidgets import QApplication, QMessageBox, QWidget

from ballontranslator.ui import mainwindow as window_module
from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.global_search_widget import GlobalSearchWidget
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.mainwindowbars import TitleBar
from ballontranslator.utils.config import ProgramConfig, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class CloseProjectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        patcher = patch.object(pcfg, 'last_project_closed', False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(QCoreApplication.sendPostedEvents, None, QEvent.Type.DeferredDelete)

    def open_project(self) -> ProjImgTrans:
        project = ProjImgTrans()
        project.directory = '/unused/project'
        project.pages = {'001.png': []}
        project.current_img = '001.png'
        project.img_array = np.full((60, 40, 3), 200, np.uint8)
        project.inpainted_array = np.full((60, 40, 3), 230, np.uint8)
        project.mask_array = np.zeros((60, 40), np.uint8)
        return project

    def window(self, project: ProjImgTrans, unsaved: bool = False, busy: bool = False) -> SimpleNamespace:
        """The parts of the main window that closeProject reads, as stand-ins."""
        module_manager = MagicMock()
        module_manager.imgtrans_thread.isRunning.return_value = busy
        module_manager.inpainterBusy.return_value = False
        owner = SimpleNamespace(
            imgtrans_proj=project,
            module_manager=module_manager,
            auto_tate_chu_yoko_thread=MagicMock(**{'isRunning.return_value': False}),
            st_manager=MagicMock(),
            canvas=MagicMock(projstate_unsaved=unsaved),
            _llm_context_dirty=False,
            conditional_save=MagicMock(),
            imsave_thread=MagicMock(**{'wait_for_saves.return_value': True}),
            updatePageList=MagicMock(),
            global_search_widget=MagicMock(),
            titleBar=MagicMock(),
            tr=lambda text: text,
        )
        return owner

    def test_close_returns_the_project_to_the_empty_state_of_a_new_one(self):
        project = self.open_project()
        identity = project.load_identity
        project.close()
        fresh = ProjImgTrans()
        for name in ('directory', 'proj_path', 'current_img', 'img_array', 'mask_array', 'inpainted_array'):
            self.assertEqual(getattr(project, name), getattr(fresh, name), name)
        self.assertTrue(project.is_empty)
        self.assertIsNot(project.load_identity, identity)

    def test_the_canvas_shows_no_page_once_the_project_is_closed(self):
        canvas = Canvas()
        self.addCleanup(canvas.deleteLater)
        self.addCleanup(canvas.gv.deleteLater)
        canvas.imgtrans_proj = self.open_project()
        canvas.updateCanvas()
        self.assertFalse(canvas.inpaintLayer.pixmap().isNull())
        updated = QSignalSpy(canvas.image_layers_updated)

        canvas.imgtrans_proj.close()
        canvas.updateCanvas()
        self.assertTrue(canvas.inpaintLayer.pixmap().isNull())
        self.assertTrue(canvas.textLayer.pixmap().isNull())
        self.assertTrue(canvas.baseLayer.rect().isEmpty())
        self.assertEqual(len(updated), 1)

    def test_unsaved_changes_ask_and_cancel_keeps_the_project_open(self):
        owner = self.window(self.open_project(), unsaved=True)
        with patch.object(window_module.QMessageBox, 'question',
                          return_value=QMessageBox.StandardButton.Cancel) as question:
            MainWindow.closeProject(owner)
        question.assert_called_once()
        self.assertIsNotNone(owner.imgtrans_proj.directory)
        owner.conditional_save.assert_not_called()
        self.assertFalse(pcfg.last_project_closed)

    def test_save_or_discard_then_close(self):
        for answer, saved in ((QMessageBox.StandardButton.Save, True),
                              (QMessageBox.StandardButton.Discard, False)):
            with self.subTest(answer=answer):
                pcfg.last_project_closed = False
                owner = self.window(self.open_project(), unsaved=True)
                with patch.object(window_module.QMessageBox, 'question', return_value=answer), \
                        patch.object(window_module, 'save_config') as save_config:
                    MainWindow.closeProject(owner)
                self.assertEqual(owner.conditional_save.called, saved)
                owner.imsave_thread.wait_for_saves.assert_called_once()
                self.assertIsNone(owner.imgtrans_proj.directory)
                owner.canvas.updateCanvas.assert_called_once()
                owner.updatePageList.assert_called_once()
                owner.global_search_widget.clearResults.assert_called_once()
                self.assertTrue(pcfg.last_project_closed)
                save_config.assert_called_once()

    def test_nothing_unsaved_closes_without_asking(self):
        owner = self.window(self.open_project())
        with patch.object(window_module.QMessageBox, 'question') as question, \
                patch.object(window_module, 'save_config'):
            MainWindow.closeProject(owner)
        question.assert_not_called()
        self.assertIsNone(owner.imgtrans_proj.directory)

    def test_a_running_job_keeps_the_project_open(self):
        owner = self.window(self.open_project(), busy=True)
        with patch.object(window_module, 'create_info_dialog') as info:
            MainWindow.closeProject(owner)
        info.assert_called_once()
        self.assertIsNotNone(owner.imgtrans_proj.directory)
        self.assertFalse(pcfg.last_project_closed)

    def _load(self, saved: dict) -> ProgramConfig:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'config.json')
            with open(path, 'w', encoding='utf8') as f:
                json.dump(saved, f)
            return ProgramConfig.load(path)

    def test_the_closed_flag_loads_and_an_invalid_one_is_discarded(self):
        self.assertFalse(ProgramConfig().last_project_closed)
        self.assertFalse(self._load({}).last_project_closed)
        self.assertTrue(self._load({'last_project_closed': True}).last_project_closed)
        with self.assertLogs('BallonTranslator', level='WARNING'):
            config = self._load({'last_project_closed': 'yes'})
        self.assertFalse(config.last_project_closed)

    def test_the_title_without_a_project_is_the_apps(self):
        host = QWidget()
        self.addCleanup(host.deleteLater)
        title_bar = TitleBar(host)
        title_bar.setTitleContent('chapter', 'page.png', '')
        self.assertEqual(title_bar.titleLabel.text(), 'chapter - page.png')
        title_bar.setTitleContent('', '', '')
        self.assertEqual(title_bar.titleLabel.text(), TitleBar.APP_TITLE)

    def test_search_results_are_cleared(self):
        widget = GlobalSearchWidget()
        self.addCleanup(widget.deleteLater)
        widget.search_tree.addPage('001.png', 2, {})
        widget.counter_sum = 2
        widget.clearResults()
        self.assertEqual(widget.search_tree.rowCount(), 0)
        self.assertEqual(widget.counter_sum, 0)
        self.assertEqual(widget.result_label.text(), widget.no_result_str)


if __name__ == '__main__':
    unittest.main()
