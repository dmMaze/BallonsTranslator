import gc
import os
import tempfile
import threading
import unittest
import weakref
from itertools import product
from types import MethodType
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image
from qtpy.QtCore import QCoreApplication, QEvent, QMimeData, QPoint, QPointF, QRectF, Qt, QTimer
from qtpy.QtGui import QColor, QDragEnterEvent, QDropEvent, QImage, QInputMethodEvent, QMouseEvent, QTextCursor
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QHBoxLayout, QListWidget, QStackedWidget, QTextEdit, QWidget

from ballontranslator.ui import shared_widget as SW
from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.drawing_commands import InpaintUndoCommand, RunBlkTransCommand, StrokeItemUndoCommand
from ballontranslator.ui.custom_widget import ProgressMessageBox
from ballontranslator.ui.io_thread import ImgSaveThread
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.mainwindowbars import BottomBar
from ballontranslator.ui.misc import pixmap2ndarray
from ballontranslator.ui.module_manager import ModuleManager
from ballontranslator.ui.text_engine.editing.manager import (
    PasteSrcItemsCommand, SceneTextManager, SceneTextReplacementReason, TextPanel,
)
from ballontranslator.ui.text_engine.editing.widgets import SourceTextEdit
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.ui.text_engine.annotations import (
    apply_ruby, apply_text_combine_upright, ruby_containers,
    text_combine_upright_ranges,
)
from ballontranslator.ui.text_engine.transforms import grid_control
from ballontranslator.ui.text_engine.transforms.controls import TransformParameterPanel
from ballontranslator.utils import config as C, shared
from ballontranslator.utils.fontformat import FontFormat
from ballontranslator.utils.io_utils import imread, imwrite
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock
from ballontranslator.utils.bubble_shape import BubbleShape


class CanvasSaveStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        for name in ('01.png', '02.png'):
            Image.new('RGB', (400, 200), 'white').save(
                os.path.join(self.directory.name, name)
            )
        self.project = ProjImgTrans(self.directory.name)
        self.project.set_current_img('01.png')
        self.host = QWidget()
        self.canvas = Canvas(self.host)
        self.canvas.editor_index = 1
        self.canvas.imgtrans_proj = self.project
        canvas_patch = patch.object(SW, 'canvas', self.canvas)
        canvas_patch.start()
        self.addCleanup(canvas_patch.stop)
        self.addCleanup(setattr, C, 'active_format', C.active_format)
        with patch.object(shared, 'register_view_widget', create=True):
            self.panel = TextPanel(self.app, self.host)
        self.panel.formatpanel.global_format = FontFormat()
        self.manager = SceneTextManager(
            self.app, self.host, self.canvas, self.panel, parent=self.host,
        )
        block = TextBlock(
            [0, 0, 300, 120], _bounding_rect=[0, 0, 300, 120],
            translation='Hello\nworld', text=['source'],
            fontformat=FontFormat(font_family='DejaVu Sans', font_size=24),
        )
        self.project.pages['01.png'] = [block]
        self.item = self.manager.addTextBlock(block)
        self.item.setSelected(True)
        self.manager._update_selection_panels([self.item])
        layout = QHBoxLayout(self.host)
        layout.addWidget(self.canvas.gv)
        layout.addWidget(self.panel)
        self.host.show()
        self.host.activateWindow()
        self.app.processEvents()
        self.host.canvas = self.canvas
        self.host.opening_dir = False
        self.host._llm_context_dirty = False
        # Exercise the actual page-change dirty check; isolate image rendering.
        self.host.saveCurrentPage = Mock(side_effect=self._save_page)
        self._save_page()

    def tearDown(self) -> None:
        self.canvas.clear_undostack(update_saved_step=True)
        self.manager.clearSceneTextitems()
        self.host.close()
        self.host.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_alignment_controls_switch_mode_and_follow_undo_and_save(self) -> None:
        panel = self.panel.formatpanel
        group = panel.alignBtnGroup
        self.assertTrue(group.alignLeftChecker.isVisible())
        self.assertFalse(group.alignTopChecker.isVisible())
        group.alignRightChecker.click()
        panel.verticalChecker.click()
        self.assertTrue(self.item.fontformat.vertical)
        self.assertTrue(group.alignTopChecker.isVisible())
        self.assertTrue(group.alignTopChecker.isChecked())
        self.assertFalse(group.alignRightChecker.isVisible())
        commands = self.canvas.text_undo_stack.count()
        document_steps = self.item.document().availableUndoSteps()
        group.alignBottomChecker.click()
        self.assertEqual(self.item.fontformat.vertical_alignment, 2)
        self.assertEqual(self.item.fontformat.alignment, 2)
        self.assertEqual(self.canvas.text_undo_stack.count(), commands + 1)
        self.assertEqual(self.item.document().availableUndoSteps(), document_steps)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.fontformat.vertical_alignment, 0)
        self.assertTrue(group.alignTopChecker.isChecked())
        self.canvas.redo_textedit()
        self.assertTrue(group.alignBottomChecker.isChecked())
        panel.verticalChecker.click()
        self.assertTrue(group.alignRightChecker.isVisible())
        self.assertTrue(group.alignRightChecker.isChecked())
        self.assertFalse(group.alignBottomChecker.isVisible())
        self.canvas.undo_textedit()
        self.assertTrue(panel.verticalChecker.isChecked())
        self.assertTrue(group.alignBottomChecker.isVisible())
        self._save_page()
        loaded = ProjImgTrans(self.directory.name).pages['01.png'][0]
        self.assertTrue(loaded.vertical)
        self.assertEqual(loaded.fontformat.vertical_alignment, 2)
        self.assertEqual(loaded.alignment, 2)
        self.assertEqual(loaded.translation, 'Hello\nworld')

    def test_alignment_controls_switch_global_defaults_without_selection(self) -> None:
        self.item.setSelected(False)
        self.manager._update_selection_panels([])
        panel = self.panel.formatpanel
        self.assertTrue(panel.global_mode())
        panel.verticalChecker.click()
        panel.alignBtnGroup.alignMiddleChecker.click()
        self.assertTrue(panel.global_format.vertical)
        self.assertEqual(panel.global_format.vertical_alignment, 1)
        self.assertFalse(self.item.fontformat.vertical)
        panel.verticalChecker.click()
        self.assertTrue(panel.alignBtnGroup.alignLeftChecker.isVisible())
        panel.verticalChecker.click()
        self.assertTrue(panel.alignBtnGroup.alignMiddleChecker.isChecked())

    def _save_page(
        self, update_scene_text: bool = True, save_proj: bool = True, **kwargs,
    ) -> None:
        if update_scene_text:
            self.manager.updateTextBlkList()
        if save_proj:
            self.project.save()
        self.canvas.update_saved_undostep()
        self.canvas.setProjSaveState(False)

    def _revisit_page(self) -> None:
        MainWindow.conditional_save(self.host)
        self.host.saveCurrentPage.assert_called_once()
        self.manager.clearSceneTextitems(SceneTextReplacementReason.PAGE_CHANGE)
        self.project.set_current_img('02.png')
        self.canvas.clear_undostack(update_saved_step=True)
        self.manager.populateSceneTextitems()
        self.manager.clearSceneTextitems(SceneTextReplacementReason.PAGE_CHANGE)
        self.project.set_current_img('01.png')
        self.canvas.clear_undostack(update_saved_step=True)
        self.manager.populateSceneTextitems()
        self.item = self.manager.textblk_item_list[0]

    def _edit(self, source: bool = False) -> SourceTextEdit:
        pair = self.manager.pairwidget_list[0]
        edit = pair.e_source if source else pair.e_trans
        edit.setFocus()
        self.app.processEvents()
        return edit

    def _add_transform(self, kind: str) -> TransformParameterPanel:
        self.panel.formatpanel.text_transform_session.add_transform(kind)
        panel = self.panel.formatpanel.texttransform_panel
        panel.set_expend_area(True, set_config=False)
        self.host.resize(1200, 900)
        self.app.processEvents()
        return panel.transform_panels[0]

    def _drag_canvas(self, start: QPoint, end: QPoint) -> None:
        viewport = self.canvas.gv.viewport()
        QTest.mousePress(viewport, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, start)
        # Qt 5's offscreen QTest move can omit the held mouse button.
        move = QMouseEvent(QEvent.Type.MouseMove, QPointF(end), QPointF(viewport.mapToGlobal(end)),
                           Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(viewport, move)
        QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier, end)
        self.app.processEvents()

    def test_koharu_auto_layout_is_one_undoable_canvas_action(self) -> None:
        self.item.blk.det_model = 'koharu'
        self.item.blk.bubble_shape = BubbleShape((0, 0, 300, 120), (
            (0, 0, 0, 0, 0, 0), (1, 0, 1, 0, 1, 0),
            (1, 1, 1, 1, 1, 1), (0, 1, 0, 1, 0, 1),
        ))
        self.item.set_bubble_shape(self.item.blk.bubble_shape, True, self.item.absBoundingRect(qrect=True))
        self.item.setVertical(True)
        old_html = self.item.toHtml()
        old_rect = self.item.absBoundingRect(qrect=True)
        count = self.canvas.text_undo_stack.count()
        with patch.object(C.pcfg, 'let_fntsize_flag', 0):
            self.manager.onAutoLayoutTextblks()
        self.app.processEvents()
        self.assertEqual(self.canvas.text_undo_stack.count(), count + 1)
        self.assertTrue(self.item.blk.bubble_layout)
        self.assertEqual(self.manager.pairwidget_list[0].e_trans.toPlainText(), 'Hello\nworld')
        self.canvas.text_undo_stack.undo()
        self.assertEqual(self.item.toHtml(), old_html)
        self.assertEqual(self.item.absBoundingRect(qrect=True), old_rect)
        self.assertTrue(self.item.blk.bubble_layout)
        self.canvas.text_undo_stack.redo()
        self.assertTrue(self.item.blk.bubble_layout)
        self._save_page()
        reloaded = ProjImgTrans(self.directory.name)
        self.assertTrue(reloaded.pages['01.png'][0].bubble_layout)
        self.assertEqual(reloaded.pages['01.png'][0].translation, 'Hello\nworld')

    @patch.multiple(C.pcfg, let_fntsize_flag=0, bubble_margin_ratio=.75)
    def test_sparse_dialogue_selection_and_page_agree_after_undo_and_reload(self) -> None:
        self.item.setSelected(False)
        items = []
        for frame in [(0, 0, 110, 65), (0, 80, 110, 65), (120, 0, 275, 195)]:
            item = self.manager.addTextBlock(TextBlock(
                _bounding_rect=list(frame), det_model='koharu', translation='Hi',
                bubble_layout=True, bubble_shape=BubbleShape.rectangle(frame),
                fontformat=FontFormat(font_family='DejaVu Sans', font_size=9, alignment=1),
            ))
            item.setSelected(True)
            items.append(item)
        before = [item.toHtml() for item in items]
        history = self.canvas.text_undo_stack.index()
        self.manager.onAutoLayoutTextblks()
        self.assertEqual(self.canvas.text_undo_stack.index(), history + 1)
        sizes = [item.layout.max_font_size(to_px=True) for item in items]
        self.assertGreater(sizes[0], 9)
        self.assertGreater(sizes[-1], sizes[0])
        self.canvas.undo_textedit()
        self.assertEqual([item.toHtml() for item in items], before)
        self.canvas.redo_textedit()
        self._save_page()
        # A single-block refit can grow further. Undo it, then repeat the
        # page-sized selection without discarding the pending redo.
        for item in items[:-1]:
            item.setSelected(False)
        cursor = items[-1].textCursor()
        cursor.setPosition(1)
        items[-1].setTextCursor(cursor)
        self.manager.onAutoLayoutTextblks()
        single_size = items[-1].layout.max_font_size(to_px=True)
        self.assertGreater(single_size, sizes[-1])
        self.assertEqual(items[-1].textCursor().position(), 1)
        self.assertAlmostEqual(C.active_format.font_size, single_size)
        self.canvas.undo_textedit()
        self.assertAlmostEqual(C.active_format.font_size, sizes[-1])
        for item in items[:-1]:
            item.setSelected(True)
        self.manager.onAutoLayoutTextblks()
        self.assertEqual(self.canvas.text_undo_stack.index(), history + 1)
        self.assertFalse(self.canvas.text_change_unsaved())
        self.canvas.redo_textedit()
        self.assertAlmostEqual(items[-1].layout.max_font_size(to_px=True), single_size)
        reloaded = ProjImgTrans(self.directory.name)
        for block, size in zip(reloaded.pages['01.png'][1:], sizes):
            self.assertAlmostEqual(block.font_size, size, delta=.1)
        self.project.pages['01.png'] = reloaded.pages['01.png'][1:]
        self.manager.auto_textlayout_flag = True
        self.manager.updateSceneTextitems()
        self.manager.auto_textlayout_flag = False
        for item, size in zip(self.manager.textblk_item_list, sizes):
            self.assertAlmostEqual(item.layout.max_font_size(to_px=True), size, delta=.1)
            self.assertEqual(item.toPlainText(), 'Hi')

    def test_koharu_pipeline_fit_keeps_source_frame_and_obeys_auto_flag(self) -> None:
        block = TextBlock(
            [20, 20, 160, 80], _bounding_rect=[20, 20, 140, 60],
            det_model='koharu', translation='A long translation that initially grows beyond the source frame.',
            fontformat=FontFormat(font_family='Arial', font_size=24),
        )
        self.manager.auto_textlayout_flag = True
        with patch.object(C.pcfg, 'let_fntsize_flag', 0):
            item = self.manager.addTextBlock(block)
        self.assertEqual(item.absBoundingRect(qrect=True), QRectF(20, 20, 140, 60))
        self.assertEqual(item.toPlainText(), block.translation)
        self.manager.auto_textlayout_flag = False
        with patch('ballontranslator.ui.text_engine.editing.manager.fit_text_in_shape') as fitter:
            self.manager.addTextBlock(TextBlock(
                _bounding_rect=[0, 0, 100, 100], det_model='koharu', translation='Untouched',
            ))
        fitter.assert_not_called()

    def test_auto_layout_preserves_earlier_typing_and_paired_history(self) -> None:
        self.item.blk.set_lines_by_xywh([0, 0, 300, 120])
        original = self.item.toPlainText()
        editor = self.manager.pairwidget_list[0].e_trans
        for detector, size_flag, outside in (
            ('koharu', 0, False), ('koharu', 1, False),
            ('ctd', 0, False), ('ctd', 0, True),
        ):
            with self.subTest(detector=detector, size_flag=size_flag, outside=outside), \
                    patch.object(C.pcfg, 'let_fntsize_flag', size_flag), \
                    patch.object(C.pcfg.module, 'translate_target', '日本語'):
                self.item.blk.det_model = detector
                if outside:
                    self.item.setRect([500, 300, 300, 120])
                editor.setFocus()
                editor.insertPlainText('Added text. ')
                edited = self.item.toPlainText()
                self.assertNotEqual(original, edited)
                self.canvas.gv.setFocus()
                self.manager.onAutoLayoutTextblks()
                fitted = self.item.toHtml()
                fitted_text = self.item.toPlainText()
                self.canvas.undo_textedit()
                self.assertEqual(self.item.toPlainText(), edited)
                self.canvas.undo_textedit()
                self.assertEqual(self.item.toPlainText(), original)
                self.assertEqual(editor.toPlainText(), original)
                self.canvas.redo_textedit()
                self.canvas.redo_textedit()
                self.assertEqual(self.item.toHtml(), fitted)
                self.assertEqual(editor.toPlainText(), fitted_text)
                self.canvas.undo_textedit()
                self.canvas.undo_textedit()

    def _select_long_translation(
        self, text: str = 'A little fox 🦊 stepped out into the sunlight and looked around the garden.',
    ) -> TextBlkItem:
        rect = [90, 45, 140, 105]
        item = self.manager.addTextBlock(TextBlock(
            [100, 55, 220, 140], _bounding_rect=rect, text=['Original source'],
            translation=text,
            fontformat=FontFormat(font_family='DejaVu Sans', font_size=20, alignment=1),
        ))
        self.item.setSelected(True)
        item.setSelected(True)
        return item

    def test_manual_reflow_preserves_words_formats_and_selection_history(self) -> None:
        item = self._select_long_translation()
        cursor = item.document().find('garden')
        fmt = cursor.charFormat()
        fmt.setForeground(QColor('red'))
        fmt.setFontPointSize(18)
        cursor.setCharFormat(fmt)
        pair = self.manager.pairwidget_list[item.idx]

        def state() -> list[tuple[str, QRectF, str]]:
            return [(i.toHtml(), i.absBoundingRect(qrect=True), p.e_trans.toPlainText())
                    for i, p in zip(self.manager.textblk_item_list, self.manager.pairwidget_list)]

        before = state()
        count = self.canvas.text_undo_stack.count()
        with patch.object(C.pcfg.module, 'translate_target', 'English'):
            self.manager.onAutoLayoutTextblks()
        after = state()
        self.assertGreater(item.document().blockCount(), 1)
        self.assertEqual(item.toPlainText().split(), before[1][2].split())
        self.assertEqual(pair.e_trans.toPlainText(), item.toPlainText())
        self.assertEqual(pair.e_source.toPlainText(), 'Original source')
        cursor = item.document().find('garden')
        self.assertEqual(cursor.charFormat().foreground().color(), QColor('red'))
        self.assertEqual(cursor.charFormat().fontPointSize(), 18)
        self.assertEqual(self.canvas.text_undo_stack.count(), count + 1)
        self.canvas.undo_textedit()
        self.assertEqual(state(), before)
        self.canvas.redo_textedit()
        self.assertEqual(state(), after)

    def test_manual_reflow_writes_normalized_fitter_output_to_both_editors(self) -> None:
        text = '😀测试A。这是Ｂ，最后  结束。'
        item = self._select_long_translation(text)
        self.item.setSelected(False)
        pair = self.manager.pairwidget_list[item.idx].e_trans
        cursor = item.document().find('最后')
        fmt = cursor.charFormat()
        fmt.setFontUnderline(True)
        cursor.setCharFormat(fmt)
        original = item.toHtml()
        # Model the Chinese segmenter's width conversion without needing its model files.
        words = ['😀', '测试', 'A.', '这是', 'B,', '最后 结束.']
        with patch.object(C.pcfg.module, 'translate_target', '简体中文'), patch(
            'ballontranslator.ui.text_engine.editing.manager.seg_text', return_value=(words, '')
        ):
            self.manager.onAutoLayoutTextblks()
        fitted = item.toPlainText()
        self.assertIn('\n', fitted)
        self.assertEqual(fitted.replace('\n', ''), '😀测试A.这是B,最后 结束.')
        self.assertEqual(pair.toPlainText(), fitted)
        self.assertTrue(item.document().find('最后').charFormat().fontUnderline())
        self.canvas.undo_textedit()
        self.assertEqual(item.toHtml(), original)
        self.assertEqual(pair.toPlainText(), text)
        self.canvas.redo_textedit()
        self.assertEqual(item.toPlainText(), fitted)
        self.assertEqual(pair.toPlainText(), fitted)

    def test_manual_reflow_skips_off_page_block_in_selection(self) -> None:
        item = self._select_long_translation()
        self.item.setRect([500, 300, 300, 120])
        outside_frame = self.item.absBoundingRect(qrect=True)
        outside_html = self.item.toHtml()
        original_html = item.toHtml()
        with patch.object(C.pcfg.module, 'translate_target', 'English'):
            self.canvas.layout_textblks.emit()
        self.assertGreater(item.document().blockCount(), 1)
        self.assertEqual(self.item.toHtml(), outside_html)
        self.assertEqual(self.item.absBoundingRect(qrect=True), outside_frame)
        self.canvas.undo_textedit()
        self.assertEqual(item.toHtml(), original_html)

    def test_manual_layout_keeps_overflow_result_and_fits_other_selected_blocks(self) -> None:
        frame = (50, 10, 22, 30)
        source = [52, 12, 62, 22]
        text = 'x' * 100
        item = self.manager.addTextBlock(TextBlock(
            source.copy(), _bounding_rect=list(frame), translation=text,
            bubble_layout=True, bubble_shape=BubbleShape.rectangle(frame),
            fontformat=FontFormat(font_family='DejaVu Sans', font_size=18, alignment=1),
        ))
        self.item.setSelected(True)
        item.setSelected(True)
        original_frame = self.item.absBoundingRect(qrect=True)
        original_size = item.layout.max_font_size(to_px=True)
        history = self.canvas.text_undo_stack.index()
        for size_flag, expected_size in ((1, original_size), (0, 9.0)):
            with self.subTest(size_flag=size_flag), patch.object(C.pcfg, 'let_fntsize_flag', size_flag), patch.object(
                C.pcfg.module, 'translate_target', 'English'
            ), patch('ballontranslator.ui.text_engine.bubble_layout.LOGGER.warning') as warning:
                self.canvas.layout_textblks.emit()
                warning.assert_called_once()
                self.assertNotEqual(self.item.absBoundingRect(qrect=True), original_frame)
                self.assertEqual(item.absBoundingRect(qrect=True), QRectF(*frame))
                self.assertAlmostEqual(item.layout.max_font_size(to_px=True), expected_size, delta=.1)
                self.assertEqual(item.toPlainText(), text)
                self.assertEqual(self.manager.pairwidget_list[item.idx].e_trans.toPlainText(), text)
                fitted_box = list(item.blk.xyxy)
                self.assertEqual(fitted_box, [50, 10, 72, 40])
                self.assertEqual(self.canvas.text_undo_stack.index(), history + 1)
                self.canvas.undo_textedit()
                self.assertEqual(self.item.absBoundingRect(qrect=True), original_frame)
                self.assertEqual(item.blk.xyxy, fitted_box)
                self.assertAlmostEqual(item.layout.max_font_size(to_px=True), original_size)
                self.canvas.redo_textedit()
                self.assertEqual(item.blk.xyxy, fitted_box)
                self.assertAlmostEqual(item.layout.max_font_size(to_px=True), expected_size, delta=.1)
                self.canvas.undo_textedit()

    def test_render_only_preserves_ordinary_block_paragraphs(self) -> None:
        self.item.setPlainText('One paragraph.\n\nAnother paragraph.')
        self.manager.updateTextBlkList()
        before = self.item.toPlainText()
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        self.host._render_global_format = self.panel.formatpanel.global_format
        with patch.object(C.pcfg, 'let_autolayout_flag', True), \
                patch.object(self.manager, 'layout_textblk', wraps=self.manager.layout_textblk) as layout:
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.item = self.manager.textblk_item_list[0]
        layout.assert_not_called()
        self.assertEqual(self.item.toPlainText(), before)

    def test_pipeline_fit_does_not_leak_into_later_scene_reloads(self) -> None:
        self.item.blk.det_model = 'koharu'
        self.manager.updateTextBlkList()
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        self.host._render_global_format = self.panel.formatpanel.global_format
        with patch.multiple(C.pcfg, let_autolayout_flag=True, let_fntsize_flag=0):
            self.host.on_pagtrans_finished(0)  # A selected-page run can end before the last page.
        self.assertTrue(writer.wait(10000))
        item = self.manager.textblk_item_list[0]
        item.setFontSize(10)
        manual_size = item.layout.max_font_size(to_px=True)
        self.manager.updateTextBlkList()
        with patch('ballontranslator.ui.text_engine.editing.manager.fit_text_in_shape') as fitter:
            self.manager.updateSceneTextitems()
        fitter.assert_not_called()
        self.assertAlmostEqual(self.manager.textblk_item_list[0].layout.max_font_size(to_px=True), manual_size)
        with patch.object(C.pcfg, 'let_autolayout_flag', True), \
                patch.object(self.manager, 'updateSceneTextitems', side_effect=RuntimeError('reload failed')), \
                self.assertRaisesRegex(RuntimeError, 'reload failed'):
            self.host.on_pagtrans_finished(0)
        self.assertFalse(self.manager.auto_textlayout_flag)

    def test_pipeline_fixed_size_overrides_saved_rich_text_sizes(self) -> None:
        self.item.blk.det_model = 'koharu'
        self.item.setPlainText('東京12\n\nHello')
        self.item.setVertical(True)
        cursor = QTextCursor(self.item.document())
        cursor.setPosition(0)
        cursor.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
        apply_ruby(cursor, 'group', 'とうきょう')
        color = cursor.charFormat()
        color.setForeground(QColor('red'))
        cursor.mergeCharFormat(color)
        cursor.setPosition(2)
        cursor.setPosition(4, QTextCursor.MoveMode.KeepAnchor)
        apply_text_combine_upright(cursor, True)
        self.manager.updateTextBlkList()
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        self.host._render_global_format = FontFormat(font_family='DejaVu Sans', font_size=12, vertical=True)
        with patch.multiple(C.pcfg, let_autolayout_flag=True, let_fntsize_flag=1,
                            let_fntcolor_flag=0), \
                patch.object(C.pcfg.module, 'translate_target', '日本語'):
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.item = self.manager.textblk_item_list[0]
        self.assertAlmostEqual(self.item.layout.max_font_size(to_px=True), 12, delta=.1)
        self.assertEqual(self.item.toPlainText(), '東京12\n\nHello')
        self.assertEqual(len(ruby_containers(self.item.document())), 1)
        self.assertEqual(len(text_combine_upright_ranges(self.item.document().firstBlock())), 1)
        cursor = QTextCursor(self.item.document())
        cursor.setPosition(1)
        self.assertEqual(cursor.charFormat().foreground().color(), QColor('red'))

    def test_translation_only_pipeline_preserves_koharu_fit_area(self) -> None:
        writer = self._setup_render_pipeline()
        block = self.item.blk
        block.det_model = 'koharu'
        block.bubble_shape = BubbleShape((0, 0, 300, 120), (
            (0, 0, 0, 0, 0, 0), (1, 0, 1, 0, 1, 0),
            (1, 1, 1, 1, 1, 1), (0, 1, 0, 1, 0, 1),
        ))
        block.bubble_layout = True
        before = self.item.absBoundingRect(qrect=True)
        self.host._render_only = False
        self.host._render_global_format = FontFormat(font_family='Arial')
        self.host._run_imgtrans_wo_textstyle_update = False
        with patch.multiple(C.pcfg, let_autolayout_flag=True, let_fntsize_flag=0), \
                patch.multiple(C.pcfg.module, enable_detect=False, enable_ocr=False,
                               enable_translate=True, enable_inpaint=False):
            try:
                self.host.on_pagtrans_finished(0)
            finally:
                self.assertTrue(writer.wait(5000))
        item = self.manager.textblk_item_list[0]
        self.assertTrue(item.blk.bubble_layout)
        self.assertEqual(item.absBoundingRect(qrect=True), before)
        self.assertEqual(item.toPlainText(), 'Hello\nworld')

    def test_transform_enter_keeps_focus_and_both_controls(self) -> None:
        control = self._add_transform('projective').controls['rotation_x']
        initial = self.item.blk.fontformat.text_transform
        control.editor.setFocus()
        control.editor.selectAll()
        QTest.keyClicks(control.editor, '12')
        self.assertTrue(self.canvas.txtblkProjectiveControl.isVisible())
        self.assertEqual(self.item.blk.fontformat.text_transform, initial)
        QTest.keyClick(control.editor, Qt.Key.Key_Return)
        changed = self.item.blk.fontformat.text_transform
        self.assertEqual(changed[0].rotation_x, 12)
        self.assertTrue(control.editor.hasFocus())
        self.assertTrue(self.canvas.txtblkShapeControl.isVisible())
        self.assertTrue(self.canvas.txtblkProjectiveControl.isVisible())
        self.assertEqual(self.panel.formatpanel.text_transform_session.selected_index, 0)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.blk.fontformat.text_transform, initial)
        self.canvas.redo_textedit()
        self.assertEqual(self.item.blk.fontformat.text_transform, changed)
        control.editor.selectAll()
        QTest.keyClicks(control.editor, '15')
        self.assertTrue(self.canvas.txtblkProjectiveControl.isVisible())
        QTest.keyClick(control.editor, Qt.Key.Key_Escape)
        self.assertEqual(self.item.blk.fontformat.text_transform, changed)

    def test_transform_panel_drag_keeps_both_controls(self) -> None:
        control = self._add_transform('grid').controls['horizontal_divisions']
        initial = self.item.blk.fontformat.text_transform
        label = control.label
        QTest.mousePress(label, Qt.MouseButton.LeftButton)
        label.size_ctrl_changed.emit(8)
        self.assertTrue(self.canvas.txtblkGridControl.isVisible())
        self.assertEqual(self.item.blk.fontformat.text_transform, initial)
        QTest.mouseRelease(label, Qt.MouseButton.LeftButton)
        changed = self.item.blk.fontformat.text_transform
        self.assertNotEqual(changed, initial)
        self.assertTrue(self.canvas.txtblkGridControl.isVisible())
        self.assertTrue(self.canvas.txtblkShapeControl.isVisible())
        self.assertEqual(self.panel.formatpanel.text_transform_session.selected_index, 0)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.blk.fontformat.text_transform, initial)
        self.canvas.redo_textedit()
        self.assertEqual(self.item.blk.fontformat.text_transform, changed)

    def test_pending_transform_value_preserves_clicked_canvas_handle(self) -> None:
        session = self.panel.formatpanel.text_transform_session
        cases = (
            ('projective', 'rotation_x', '12'),
            ('projective', 'rotation_x', '0'),
            ('grid', 'horizontal_divisions', '2'),
            ('grid', 'horizontal_divisions', '1'),
        )
        for kind, parameter, value in cases:
            with self.subTest(kind=kind, value=value):
                control = self._add_transform(kind).controls[parameter]
                control.editor.setFocus()
                control.editor.selectAll()
                QTest.keyClicks(control.editor, value)
                self.app.processEvents()
                if kind == 'projective':
                    overlay = self.canvas.txtblkProjectiveControl
                    point = overlay.mapToScene(
                        overlay.rings['z'].path().pointAtPercent(0.0)
                    )
                else:
                    overlay = self.canvas.txtblkGridControl
                    point = overlay.handles[0].scenePos()
                view = self.canvas.gv
                view.centerOn(overlay)
                self.app.processEvents()
                start = view.mapFromScene(point)
                self.assertTrue(view.viewport().rect().contains(start))
                self.assertTrue(control.editor.hasFocus())
                before_position = QPointF(self.item.pos())
                before_angle = self.item.rotation()
                self._drag_canvas(start, start + QPoint(20, 20))
                self.assertEqual(self.item.pos(), before_position)
                self.assertEqual(self.item.rotation(), before_angle)
                transform = self.item.blk.fontformat.text_transform[0]
                self.assertEqual(getattr(transform, parameter), int(value))
                if kind == 'projective':
                    self.assertNotEqual(transform.rotation_z, 0)
                else:
                    self.assertNotEqual(transform.control_points[0], (0, 0))
                self.canvas.undo_textedit()
                transform = self.item.blk.fontformat.text_transform[0]
                self.assertEqual(getattr(transform, parameter), int(value))
                if kind == 'projective':
                    self.assertEqual(transform.rotation_z, 0)
                else:
                    self.assertEqual(transform.control_points[0], (0, 0))
                session.remove_transform(0)

    def test_text_editing_suspends_gizmo_without_deselecting_card(self) -> None:
        session = self.panel.formatpanel.text_transform_session
        for kind in ('projective', 'grid'):
            with self.subTest(kind=kind):
                self._add_transform(kind)
                overlay = self.canvas.active_text_transform_control()
                view = self.canvas.gv
                view.centerOn(overlay)
                self.app.processEvents()
                self.item.startEdit()
                self.app.processEvents()
                self.assertTrue(self.item.isEditing())
                self.assertEqual(session.selected_index, 0)
                self.assertFalse(overlay.isVisible())
                before = self.item.toPlainText()
                view.setFocus()
                QTest.keyClicks(view.viewport(), 'gsr')
                self.assertNotEqual(self.item.toPlainText(), before)
                self.assertFalse(overlay.isVisible())
                self.item.endEdit(keep_focus=False)
                self.assertEqual(session.selected_index, 0)
                self.assertTrue(overlay.isVisible())
                self.assertTrue(self.canvas.txtblkShapeControl.isVisible())
                self.assertTrue(all(handle.isVisible() for handle in
                                    self.canvas.txtblkShapeControl.ctrlblock_group))
                session.remove_transform(0)

    def test_rectangle_gestures_keep_selected_transform(self) -> None:
        session = self.panel.formatpanel.text_transform_session
        for kind in ('projective', 'grid'):
            self._add_transform(kind)
            overlay = self.canvas.active_text_transform_control()
            view = self.canvas.gv
            view.centerOn(overlay)
            self.app.processEvents()
            for gesture in ('resize', 'rotate'):
                with self.subTest(kind=kind, gesture=gesture):
                    shape = self.canvas.txtblkShapeControl
                    handle = shape.ctrlblock_group[1]
                    local = handle.visible_rect.center()
                    if gesture == 'rotate':
                        local.setX(handle.rect().right() - 2)
                    point = handle.mapToScene(local)
                    if kind == 'projective':
                        self.assertTrue(any(ring.contains(ring.mapFromScene(point))
                                            for ring in overlay.rings.values()))
                    start = view.mapFromScene(point)
                    initial = self.item.blk.fontformat.text_transform
                    before = (self.item.rotation(), tuple(self.item.absBoundingRect()))
                    self._drag_canvas(start, start + QPoint(20, -20))
                    after = (self.item.rotation(), tuple(self.item.absBoundingRect()))
                    self.assertNotEqual(after, before)
                    self.assertEqual(after[0] == before[0], gesture == 'resize')
                    self.assertEqual(self.item.blk.fontformat.text_transform, initial)
                    self.assertEqual(session.selected_index, 0)
                    self.assertTrue(overlay.isVisible())
                    self.assertTrue(shape.isVisible())
                    self.canvas.undo_textedit()
                    self.assertEqual((self.item.rotation(),
                                      tuple(self.item.absBoundingRect())), before)
            session.remove_transform(0)

    def test_save_preserves_text_editing_and_selected_eraser(self) -> None:
        self.project.inpainted_array = self.project.img_array.copy()
        self.canvas.updateCanvas()
        self.item.setSelected(True)
        self.manager._update_selection_panels([self.item])
        self.host.st_manager = self.manager
        self.host.imgtrans_proj = self.project
        self.host.rightComicTransStackPanel = Mock()
        self.host.rightComicTransStackPanel.isHidden.return_value = False
        self.host.imsave_thread = Mock()
        session = self.panel.formatpanel.text_transform_session
        eraser = self.panel.formatpanel.texteffect_panel.mask_brush_button
        for kind, erasing in product(('projective', 'grid'), (False, True)):
            with self.subTest(kind=kind, erasing=erasing):
                self._add_transform(kind)
                overlay = self.canvas.active_text_transform_control()
                self.item.startEdit()
                self.assertTrue(self.item.isEditing())
                if erasing:
                    eraser.click()
                    self.assertTrue(self.canvas.alpha_mask_edit_session.active)
                with (
                    patch.object(C.pcfg, 'imgtrans_textblock', False),
                    patch.object(grid_control, 'GridControlPointItem',
                                 wraps=grid_control.GridControlPointItem) as handles,
                ):
                    MainWindow.saveCurrentPage(self.host, restore_interface=True)
                    handles.assert_not_called()
                self.app.processEvents()
                self.assertTrue(self.item.isEditing())
                self.assertEqual(session.selected_index, 0)
                self.assertFalse(overlay.isVisible())
                self.assertEqual(self.canvas.alpha_mask_edit_session.active, erasing)
                self.item.endEdit()
                self.assertEqual(overlay.isVisible(), not erasing)
                self.canvas.alpha_mask_edit_session.deactivate()
                session.remove_transform(0)

    def _setup_render_pipeline(self) -> ImgSaveThread:
        self.host.imgtrans_proj = self.project
        self.host.st_manager = self.manager
        self.host.textPanel = self.panel
        self.host.backup_blkstyles = []
        self.host._run_imgtrans_wo_textstyle_update = True
        self.host.save_on_page_changed = True
        self.host.rightComicTransStackPanel = self.panel
        self.host.bottomBar = Mock()
        self.host.bottomBar.textblockChecker.isChecked.return_value = False
        self.host.llmContextEditor = Mock()
        self.host.titleBar = Mock()
        self.host.drawingPanel = Mock()
        self.host.pageList = QListWidget(self.host)
        self.host.pageList.addItems(self.project.pages)
        self.host.pageList.setCurrentRow(0)
        self.host.imsave_thread = writer = ImgSaveThread(self.host)
        self.host.module_manager = ModuleManager(self.project, self.host)
        self.host.module_manager.terminateRunningThread = Mock()
        self.host.module_manager.handle_page_changed = Mock()
        for name in (
            'saveCurrentPage', 'conditional_save', 'pageListCurrentItemChanged',
            'on_pagtrans_finished', 'postprocess_translations',
            '_save_before_render',
        ):
            setattr(self.host, name, MethodType(getattr(MainWindow, name), self.host))
        self.host.pageList.currentItemChanged.connect(self.host.pageListCurrentItemChanged)
        self.host.module_manager.page_trans_finished.connect(self.host.on_pagtrans_finished)
        return writer

    def _check_render_preserves_manual_edits(
        self, page: str, *, pending_save: bool = False, render_only: bool = True,
    ) -> None:
        writer = self._setup_render_pipeline()
        with patch.multiple(
            C.pcfg, intermediate_imgsave_ext='.png', imgsave_ext='.png',
            imgtrans_textblock=False,
        ), patch.multiple(
            C.pcfg.module, enable_detect=render_only, enable_ocr=render_only,
            enable_translate=render_only, enable_inpaint=render_only,
        ):
            if page != '01.png':
                self.project.pages[page] = [self.project.pages['01.png'].pop()]
                self.host.pageList.setCurrentRow(self.project.pagename2idx(page))
            self.item = self.manager.textblk_item_list[0]
            self.project.inpainted_array[:] = 210
            self.project.mask_array[:] = 255
            self.project.save_inpainted(page, self.project.inpainted_array)
            self.project.save_mask(page, self.project.mask_array)
            self.canvas.updateCanvas()
            # Restore one region, erase another, and paint a translucent stroke.
            for x, color, mask in ((10, 255, 0), (30, 90, 255)):
                self.canvas.push_draw_command(InpaintUndoCommand(
                    self.canvas, np.full((10, 10, 3), color, np.uint8),
                    np.full((10, 10), mask, np.uint8), [x, 150, x + 10, 160],
                ))
            stroke = QImage(10, 10, QImage.Format.Format_ARGB32_Premultiplied)
            stroke.fill(QColor(200, 30, 50, 128))
            self.canvas.push_draw_command(StrokeItemUndoCommand(
                self.canvas.drawingLayer, (50, 150, 10, 10), stroke,
            ))
            self.item.setPos(24, 16)
            self.item.setPlainText('Manually edited translation')
            expected_rect = self.item.absBoundingRect()
            expected_mask = self.project.mask_array.copy()
            expected = pixmap2ndarray(self.canvas.render_result_img(), keep_alpha=False)

            started = threading.Event()
            release = threading.Event()
            wait = writer.wait
            timer = QTimer(self.host)
            timer.setSingleShot(True)
            timer.timeout.connect(release.set)

            def delayed_write(*args, **kwargs) -> None:
                started.set()
                if not release.wait(5):
                    raise TimeoutError('Image save was not released')
                imwrite(*args, **kwargs)

            with patch('ballontranslator.ui.io_thread.imwrite', side_effect=delayed_write), \
                    patch.object(writer, 'saveImg', wraps=writer.saveImg) as enqueue:
                try:
                    if pending_save:
                        self.host.saveCurrentPage()
                        self.assertTrue(started.wait(5))
                        self.assertFalse(self.canvas.projstate_unsaved)
                        enqueue.reset_mock()
                    timer.start(10)
                    MainWindow.on_run_imgtrans(self.host, render_only=render_only)
                    self.assertTrue(release.is_set(), 'Qt must keep processing events while saving')
                finally:
                    release.set()
                    self.assertTrue(wait(5000))

                paths = [call.args[0] for call in enqueue.call_args_list]
                self.assertEqual(paths.count(self.project.get_result_path(page)), 1)
                self.assertEqual(paths.count(self.project.get_inpainted_path(page)), int(not pending_save))
                self.assertEqual(paths.count(self.project.get_mask_path(page)), int(not pending_save))

            np.testing.assert_array_equal(imread(self.project.get_result_path(page)), expected)
            self.host.pageList.setCurrentRow(self.project.pagename2idx(page))
            np.testing.assert_array_equal(self.project.mask_array, expected_mask)
            np.testing.assert_array_equal(self.project.inpainted_array[140:], expected[140:])
            np.testing.assert_array_equal(
                pixmap2ndarray(self.canvas.render_result_img(), keep_alpha=False), expected,
            )
            self.assertEqual(self.manager.textblk_item_list[0].absBoundingRect(), expected_rect)
            reloaded = ProjImgTrans(self.directory.name)
            reloaded.set_current_img(page)
            np.testing.assert_array_equal(reloaded.mask_array, expected_mask)
            np.testing.assert_array_equal(reloaded.inpainted_array[140:], expected[140:])
            self.assertTrue(np.all(reloaded.img_array == 255))

    def test_render_only_preserves_manual_edits_on_first_page(self) -> None:
        self._check_render_preserves_manual_edits('01.png')

    def test_render_only_preserves_manual_edits_on_later_page(self) -> None:
        self._check_render_preserves_manual_edits('02.png')

    def test_render_only_waits_for_pending_save_on_clean_page(self) -> None:
        self._check_render_preserves_manual_edits('01.png', pending_save=True)

    def test_render_with_all_modules_disabled_preserves_manual_edits(self) -> None:
        self._check_render_preserves_manual_edits('01.png', render_only=False)

    def test_render_aborts_on_save_failure_and_can_retry(self) -> None:
        writer = self._setup_render_pipeline()
        self.canvas.updateCanvas()
        self.canvas.push_draw_command(InpaintUndoCommand(
            self.canvas, np.full((10, 10, 3), 80, np.uint8),
            np.full((10, 10), 255, np.uint8), [10, 150, 20, 160],
        ))
        expected = self.project.inpainted_array.copy()
        with patch.object(self.host.module_manager, 'runImgtransPipeline') as pipeline, \
                patch('ballontranslator.ui.mainwindow.create_error_dialog') as project_error, \
                patch('ballontranslator.ui.io_thread.create_error_dialog') as image_error:
            with patch.object(self.project, 'save', side_effect=OSError('Disk full')):
                self.assertFalse(self.host.saveCurrentPage())
                self.assertTrue(writer.wait(5000))
                self.assertTrue(self.canvas.draw_change_unsaved())
                self.assertTrue(self.canvas.projstate_unsaved)
                MainWindow.on_run_imgtrans(self.host, render_only=True)
            project_error.assert_called_once()
            pipeline.assert_not_called()
            self.assertTrue(self.canvas.draw_change_unsaved())
            np.testing.assert_array_equal(self.project.inpainted_array, expected)

            with patch('ballontranslator.ui.io_thread.imwrite', side_effect=OSError('Disk full')):
                MainWindow.on_run_imgtrans(self.host, render_only=True)
            self.assertTrue(image_error.called)
            pipeline.assert_not_called()
            self.assertTrue(self.canvas.projstate_unsaved)
            self.assertTrue(writer.failed_paths)
            np.testing.assert_array_equal(self.project.inpainted_array, expected)

            MainWindow.on_run_imgtrans(self.host, render_only=True)
            pipeline.assert_called_once()
            self.assertFalse(writer.failed_paths)
            self.assertFalse(self.canvas.projstate_unsaved)
            reloaded = ProjImgTrans(self.directory.name)
            reloaded.set_current_img('01.png')
            np.testing.assert_array_equal(reloaded.inpainted_array, expected)

    def test_render_cancels_if_worker_edits_arrive_while_saving(self) -> None:
        writer = self._setup_render_pipeline()
        self.canvas.updateCanvas()
        self.canvas.setProjSaveState(True)
        self.canvas.draw_undo_stack.resetClean()
        command = InpaintUndoCommand(
            self.canvas, np.full((10, 10, 3), 80, np.uint8),
            np.full((10, 10), 255, np.uint8), [10, 150, 20, 160],
        )

        def finish_with_edit(parent: QWidget) -> bool:
            self.assertTrue(writer.wait(5000))
            self.canvas.push_draw_command(command)
            return True

        with patch.object(writer, 'wait_for_saves', side_effect=finish_with_edit), \
                patch.object(self.host.module_manager, 'runImgtransPipeline') as pipeline:
            MainWindow.on_run_imgtrans(self.host, render_only=True)
        pipeline.assert_not_called()
        self.assertTrue(self.canvas.draw_change_unsaved())
        np.testing.assert_array_equal(self.project.inpainted_array[150:160, 10:20], 80)

    def test_last_save_during_worker_exit_is_written_without_another_enqueue(self) -> None:
        image = np.full((8, 8, 3), 80, np.uint8)
        # Pause on either side of ThreadBase.run clearing job, before Qt finishes.
        for method, batch_end in product(('_save_img', 'run'), (False, True)):
            with self.subTest(method=method, batch_end=batch_end), patch.object(shared, 'HEADLESS', True):
                writer = ImgSaveThread(self.host)
                first = os.path.join(self.directory.name, 'first.png')
                last = os.path.join(self.directory.name, f'last-{method}-{batch_end}.png')
                drained, release = threading.Event(), threading.Event()
                timed_out = threading.Event()
                original = getattr(writer, method)

                def finish_later() -> None:
                    original()
                    drained.set()
                    if not release.wait(5):
                        timed_out.set()

                with patch.object(writer, method, finish_later):
                    try:
                        writer.saveImg(first, image)
                        self.assertTrue(drained.wait(5))
                        writer.saveImg(last, image + 1)
                    finally:
                        release.set()
                        self.assertTrue(writer.wait(5000))
                self.assertFalse(timed_out.is_set(), 'Enqueue blocked on the exiting worker')

                if batch_end:
                    # The terminal prompt blocks delivery of the queued finished signal.
                    self.host.imsave_thread = writer
                    self.host.exec_dirs = []
                    self.host.app = Mock()

                    def exit_at_prompt() -> str:
                        self.assertTrue(os.path.exists(last))
                        return 'exit'

                    with patch('builtins.input', exit_at_prompt):
                        MainWindow.run_next_dir(self.host)
                    self.host.app.quit.assert_called_once()
                else:
                    # Normal event delivery alone must resume the queue.
                    self.app.processEvents()
                    self.assertTrue(writer.wait(5000))
                self.assertTrue(os.path.exists(last))
                np.testing.assert_array_equal(imread(last), image + 1)

    def test_shutdown_joins_writer_during_finished_delivery(self) -> None:
        writer = ImgSaveThread(self.host)
        finishing, release = threading.Event(), threading.Event()

        def hold_exit() -> None:
            finishing.set()
            release.wait(5)

        # A direct connection keeps the native thread alive after Qt marks it idle.
        writer.finished.connect(hold_exit, Qt.ConnectionType.DirectConnection)
        try:
            writer.saveImg(os.path.join(self.directory.name, 'final.png'), self.project.img_array)
            self.assertTrue(finishing.wait(5))
            self.assertFalse(writer.wait(0))
            wait = writer.wait

            def release_on_join() -> bool:
                release.set()
                return wait(5000)

            with patch.object(writer, 'wait', release_on_join):
                self.assertTrue(writer.wait_for_saves(None))
            self.assertTrue(writer.wait(0))
        finally:
            release.set()
            self.assertTrue(writer.wait(5000))

    def test_render_save_wait_drains_queue_and_releases_dialog(self) -> None:
        image = np.full((8, 8, 3), 80, np.uint8)
        first = os.path.join(self.directory.name, 'saved.png')
        second = os.path.join(self.directory.name, 'queued.png')
        for headless in (False, True):
            with self.subTest(headless=headless):
                writer = ImgSaveThread(self.host)
                receivers = writer.receivers(writer.finished)
                drained, release = threading.Event(), threading.Event()
                save = writer._save_img
                dialogs = []

                def progress(*args) -> ProgressMessageBox:
                    dialog = ProgressMessageBox(*args)
                    dialogs.append(weakref.ref(dialog))
                    return dialog

                def finish_later() -> None:
                    save()
                    drained.set()
                    if not release.wait(5):
                        raise TimeoutError('Writer was not released')

                with patch.object(writer, '_save_img', side_effect=finish_later), \
                        patch.object(shared, 'HEADLESS', headless), \
                        patch('ballontranslator.ui.io_thread.ProgressMessageBox', side_effect=progress):
                    try:
                        writer.saveImg(first, image)
                        self.assertTrue(drained.wait(5))
                        writer.saveImg(second, image + 1)
                        if headless:
                            release.set()
                        else:
                            QTimer.singleShot(10, release.set)
                        self.assertTrue(writer.wait_for_saves(self.host))
                        self.assertFalse(writer.im_save_list)
                    finally:
                        release.set()
                        self.assertTrue(writer.wait(5000))
                np.testing.assert_array_equal(imread(first), image)
                np.testing.assert_array_equal(imread(second), image + 1)
                self.assertEqual(len(dialogs), int(not headless))
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                gc.collect()
                self.assertTrue(all(ref() is None for ref in dialogs))
                self.assertEqual(writer.receivers(writer.finished), receivers)

    def test_explicit_transform_edits_exit_eraser(self) -> None:
        session = self.panel.formatpanel.text_transform_session
        eraser = self.panel.formatpanel.texteffect_panel.mask_brush_button
        for kind, parameter, value in (
            ('projective', 'rotation_x', '12'),
            ('grid', 'horizontal_divisions', '2'),
        ):
            with self.subTest(kind=kind):
                card = self._add_transform(kind)
                overlay = self.canvas.active_text_transform_control()
                eraser.click()
                self.assertTrue(self.canvas.alpha_mask_edit_session.active)
                card.card_clicked.emit(0)
                self.assertTrue(self.canvas.alpha_mask_edit_session.active)
                card.card_clicked.emit(0)
                self.assertFalse(self.canvas.alpha_mask_edit_session.active)
                self.assertTrue(overlay.isVisible())
                eraser.click()
                control = card.controls[parameter]
                control.editor.setFocus()
                control.editor.selectAll()
                QTest.keyClicks(control.editor, value)
                QTest.keyClick(control.editor, Qt.Key.Key_Return)
                self.assertFalse(self.canvas.alpha_mask_edit_session.active)
                self.assertTrue(overlay.isVisible())
                self.assertEqual(getattr(self.item.blk.fontformat.text_transform[0],
                                         parameter), int(value))
                session.remove_transform(0)

    def test_leaving_text_mode_clears_transform_controls(self) -> None:
        self.project.inpainted_array = self.project.img_array.copy()
        self.canvas.updateCanvas()
        self.host.st_manager = self.manager
        self.host.bottomBar = BottomBar(self.host)
        self.host.rightComicTransStackPanel = QStackedWidget(self.host)
        self.host.rightComicTransStackPanel.addWidget(QWidget())
        self.host.rightComicTransStackPanel.addWidget(self.panel)
        self.host.rightComicTransStackPanel.setCurrentIndex(1)
        self.host.layout().addWidget(self.host.rightComicTransStackPanel)
        self.host.layout().addWidget(self.host.bottomBar)
        self.host.setTextEditMode = MethodType(MainWindow.setTextEditMode, self.host)
        self.host.setTextBlockMode = MethodType(MainWindow.setTextBlockMode, self.host)
        self.host.setPaintMode = MethodType(MainWindow.setPaintMode, self.host)
        self.host.bottomBar.textedit_checkchanged.connect(self.host.setTextEditMode)
        self.host.bottomBar.paintmode_checkchanged.connect(self.host.setPaintMode)
        self.host.rightComicTransStackPanel.currentChanged.connect(
            MethodType(MainWindow.on_transpanel_changed, self.host)
        )
        checker = self.host.bottomBar.texteditChecker
        checker.setChecked(True)
        self.host.resize(1200, 900)
        session = self.panel.formatpanel.text_transform_session
        shape = self.canvas.txtblkShapeControl
        view = self.canvas.gv
        with (
            patch.object(C.pcfg, 'imgtrans_textedit', True),
            patch.object(C.pcfg, 'imgtrans_textblock', False),
            patch.object(C.pcfg, 'imgtrans_paintmode', False),
        ):
            for kind, editing, mode in product(
                ('projective', 'grid'), (False, True), ('off', 'paint'),
            ):
                with self.subTest(kind=kind, editing=editing, mode=mode):
                    self.manager._update_selection_panels([self.item])
                    self._add_transform(kind)
                    handle = shape.ctrlblock_group[1]
                    start = view.mapFromScene(
                        handle.mapToScene(handle.visible_rect.center())
                    )
                    before = tuple(self.item.absBoundingRect())
                    if editing:
                        self.item.startEdit()
                        self.assertTrue(self.item.isEditing())
                    button = self.host.bottomBar.paintChecker if mode == 'paint' else checker
                    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                    self.app.processEvents()
                    self.assertFalse(self.canvas.textLayer.isVisible())
                    self.assertFalse(shape.isVisible())
                    self.assertIsNone(shape.blk_item)
                    self.assertIsNone(self.canvas.active_text_transform_control())
                    self.assertFalse(self.item.isEditing())
                    if mode == 'off':
                        self._drag_canvas(start, start + QPoint(20, -20))
                        self.assertEqual(tuple(self.item.absBoundingRect()), before)
                    QTest.mouseClick(checker, Qt.MouseButton.LeftButton)
                    self.item.setSelected(True)
                    self.manager._update_selection_panels([self.item])
                    session.remove_transform(0)

    def test_transform_hover_and_deselection_restore_rectangle_owner(self) -> None:
        other = self.manager.addTextBlock(TextBlock(
            [320, 0, 400, 100], _bounding_rect=[320, 0, 80, 100],
            translation='Other block', fontformat=FontFormat(font_size=18),
        ))
        session = self.panel.formatpanel.text_transform_session
        shape = self.canvas.txtblkShapeControl
        for kind in ('projective', 'grid'):
            with self.subTest(kind=kind):
                self._add_transform(kind)
                for hovered in (self.item, other, self.item, other):
                    self.manager.onTextBlkItemHoverEnter(hovered.idx)
                    self.assertIs(shape.blk_item, hovered)
                    self.assertTrue(shape.isVisible())
                    self.assertIs(self.canvas.active_transform_control_item(), self.item)
                session.select_transform(-1)
                self.assertIsNone(self.canvas.active_text_transform_control())
                self.assertIs(shape.blk_item, self.item)
                self.assertTrue(shape.isVisible())
                session.remove_transform(0)

    def test_failed_export_does_not_rebuild_suspended_grid(self) -> None:
        self.project.inpainted_array = self.project.img_array.copy()
        self.canvas.updateCanvas()
        self._add_transform('grid')
        self.item.startEdit()
        self.assertTrue(self.item.isEditing())
        with (
            patch.object(self.canvas, 'render', side_effect=RuntimeError('export failed')),
            patch.object(grid_control, 'GridControlPointItem',
                         wraps=grid_control.GridControlPointItem) as handles,
        ):
            with self.assertRaisesRegex(RuntimeError, 'export failed'):
                self.canvas.render_result_img()
            handles.assert_not_called()
        self.assertTrue(self.canvas.txtblkShapeControl.isVisible())
        self.assertFalse(self.canvas.txtblkGridControl.isVisible())
        self.assertEqual(self.panel.formatpanel.text_transform_session.selected_index, 0)
        self.item.startEdit()
        self.item.endEdit()
        self.assertTrue(self.canvas.txtblkGridControl.isVisible())

    def test_rectangle_press_batches_multi_selection_refresh(self) -> None:
        items = [self.item]
        for index in range(1, 40):
            items.append(self.manager.addTextBlock(TextBlock(
                [20 * index, 0, 20 * index + 150, 80],
                _bounding_rect=[20 * index, 0, 150, 80],
                translation='Some comic text', fontformat=FontFormat(font_size=18),
            )))
        self.manager.set_blkitems_selection(True, items)
        shape = self.canvas.txtblkShapeControl
        shape.setBlkItem(self.item)
        view = self.canvas.gv
        view.setFocus()
        self.app.processEvents()
        handle = shape.ctrlblock_group[0]
        point = view.mapFromScene(handle.mapToScene(handle.visible_rect.center()))
        with patch.object(self.manager, '_update_selection_panels',
                          wraps=self.manager._update_selection_panels) as refresh:
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                             Qt.KeyboardModifier.NoModifier, point)
            self.assertEqual(self.canvas.selected_text_items(), [self.item])
            self.assertLessEqual(refresh.call_count, 2)

    def _drop_text(self, edit: SourceTextEdit, position: int, text: str) -> None:
        cursor = QTextCursor(edit.document())
        cursor.setPosition(position)
        point = edit.cursorRect(cursor).center()
        mime = QMimeData()
        mime.setText(text)
        enter = QDragEnterEvent(
            point, Qt.DropAction.CopyAction, mime,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        self.app.sendEvent(edit.viewport(), enter)
        event = QDropEvent(
            QPointF(point), Qt.DropAction.CopyAction, mime,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        self.app.sendEvent(edit.viewport(), event)
        self.assertTrue(event.isAccepted())

    def test_unfocused_drops_are_saved_and_undoable(self) -> None:
        for source in (False, True):
            with self.subTest(source=source):
                edit = self._edit(source)
                before = edit.toPlainText()
                self.canvas.gv.setFocus()
                self.app.processEvents()
                self.assertFalse(edit.hasFocus())
                self._save_page()
                count = self.canvas.text_undo_stack.count()
                self._drop_text(edit, 0, '\U0001f600new\n')
                after = '\U0001f600new\n' + before
                self.assertEqual(edit.toPlainText(), after)
                self.assertEqual(self.canvas.text_undo_stack.count(), count + 1)
                self.assertTrue(self.canvas.projstate_unsaved)
                if not source:
                    self.assertEqual(self.item.toPlainText(), after)
                self.canvas.undo_textedit()
                self.assertEqual(edit.toPlainText(), before)
                self.assertFalse(self.canvas.projstate_unsaved)
                if not source:
                    self.assertEqual(self.item.toPlainText(), before)
                self.canvas.redo_textedit()
                self._save_page()
                reopened = ProjImgTrans(self.directory.name).pages['01.png'][0]
                saved = reopened.get_text() if source else reopened.translation
                self.assertEqual(saved, after)

    def test_internal_drops_keep_paired_undo_and_redo_synchronized(self) -> None:
        def move_selection(edit: QTextEdit, event: QDropEvent) -> None:
            target = QTextCursor(edit.document())
            target.movePosition(QTextCursor.MoveOperation.End)
            target.beginEditBlock()
            edit.textCursor().removeSelectedText()
            edit.setTextCursor(target)
            edit.insertFromMimeData(event.mimeData())
            target.endEditBlock()
            event.acceptProposedAction()

        edit = self._edit()
        for before, after in (('abcd', 'bcda'), ('aaaa', 'aaaa')):
            with self.subTest(before=before):
                previous = edit.toPlainText()
                edit.selectAll()
                edit.insertPlainText(before)
                cursor = edit.textCursor()
                cursor.setPosition(0)
                cursor.setPosition(1, QTextCursor.MoveMode.KeepAnchor)
                edit.setTextCursor(cursor)
                # Offscreen Qt cannot start native drags; retain its grouped move.
                with patch.object(QTextEdit, 'dropEvent', move_selection):
                    self._drop_text(edit, len(before), before[0])
                for operation, expected in (
                    (self.canvas.undo_textedit, before),
                    (self.canvas.undo_textedit, previous),
                    (self.canvas.redo_textedit, before),
                    (self.canvas.redo_textedit, after),
                ):
                    operation()
                    self.assertEqual(edit.toPlainText(), expected)
                    self.assertEqual(self.item.toPlainText(), expected)

    def _send_ime(self, target: QWidget, preedit: str = '', commit: str = '') -> None:
        event = QInputMethodEvent(preedit, [])
        if commit:
            event.setCommitString(commit)
        QApplication.sendEvent(target, event)

    def _assert_translation(self, text: str, *, save: bool = False) -> None:
        self.assertEqual(self.manager.pairwidget_list[0].e_trans.toPlainText(), text)
        self.assertEqual(self.item.toPlainText(), text)
        if save:
            self._save_page()
            self.assertEqual(ProjImgTrans(self.directory.name).pages['01.png'][0].translation, text)

    def test_source_paste_preserves_earlier_undo(self) -> None:
        edit = self._edit(source=True)
        before = edit.toPlainText()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'Z')
        self.canvas.push_undo_command(PasteSrcItemsCommand([edit], ['새 원문']))
        self.assertEqual(edit.toPlainText(), '새 원문')
        self.canvas.undo_textedit()
        self.assertEqual(edit.toPlainText(), before + 'Z')
        self.canvas.undo_textedit()
        self.assertEqual(edit.toPlainText(), before)
        self.assertFalse(self.canvas.text_change_unsaved())
        self.canvas.redo_textedit()
        self.canvas.redo_textedit()
        self.assertEqual(edit.toPlainText(), '새 원문')

    def test_focused_replacement_is_one_saved_edit_in_both_editors(self) -> None:
        for editor in (self._edit(), self.item):
            if editor is self.item:
                self.canvas.gv.setFocus()
                editor.startEdit()
                self.app.processEvents()
            self.assertTrue(editor.hasFocus())
            for text in ('새 글자\n𠮷', ''):
                editor.setPlainText(text)
                self._assert_translation(text, save=True)
                self.canvas.undo_textedit()
                self._assert_translation('Hello\nworld')
                self.canvas.redo_textedit()
                self._assert_translation(text)
                self.canvas.undo_textedit()

    def test_cross_paragraph_drop_during_composition_keeps_click_after_undo(self) -> None:
        edit = self._edit()
        edit.selectAll()
        edit.insertPlainText('Axy𠮷B\nC𠮷D')
        point = edit.cursorRect(edit.document().find('𠮷')).center()
        edit.setTextCursor(edit.document().find('xy'))
        self._send_ime(edit, '한')
        self._drop_text(edit, 6, 'x')
        self._send_ime(edit, commit='한')
        for _ in range(3):
            self.canvas.undo_textedit()

        # A stale preedit in the first paragraph would split 𠮷 at this click.
        QTest.mouseClick(edit.viewport(), Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, point)
        QTest.keyClick(edit, Qt.Key.Key_5)
        self._assert_translation('Axy𠮷5B\nC𠮷D', save=True)

    def test_repeated_text_drop_preserves_inline_formatting(self) -> None:
        edit = self._edit()
        edit.selectAll()
        edit.insertPlainText('aabb')
        self.item.startEdit()
        cursor = self.item.textCursor()
        cursor.setPosition(1)
        cursor.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
        self.item.setTextCursor(cursor)
        self.item.setFontColor((255, 0, 0), set_selected=True)
        self.item.endEdit()
        edit.setFocus()
        self.app.processEvents()
        self._drop_text(edit, 1, 'a')
        self.assertEqual(self.item.toPlainText(), 'aaabb')
        for position, color in enumerate(('black', 'black', 'red', 'black', 'black')):
            cursor.setPosition(position)
            cursor.setPosition(position + 1, QTextCursor.MoveMode.KeepAnchor)
            self.assertEqual(cursor.charFormat().foreground().color(), QColor(color))

    def test_replacement_color_is_saved_when_undo_branch_is_replaced(self) -> None:
        self.item.setFontColor((255, 0, 0))
        self._save_page()
        self.canvas.undo()
        self.item.setFontColor((0, 0, 255))
        self.assertTrue(self.canvas.text_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)
        self._revisit_page()
        self.assertEqual(self.item.get_fontformat().frgb, [0, 0, 255])
        reopened = ProjImgTrans(self.directory.name)
        self.assertIn('#0000ff', reopened.pages['01.png'][0].rich_text)

    def test_deleted_newline_is_saved_after_undo_and_replacement_edit(self) -> None:
        self.item.setFontColor((255, 0, 0))
        self._save_page()
        self.canvas.undo()
        edit = self._edit()
        cursor = edit.textCursor()
        cursor.setPosition(5)
        edit.setTextCursor(cursor)
        QTest.keyClick(edit, Qt.Key.Key_Delete)
        self.assertEqual(self.item.toPlainText(), 'Helloworld')
        self._revisit_page()
        self.assertEqual(self.item.toPlainText(), 'Helloworld')
        reopened = ProjImgTrans(self.directory.name)
        self.assertEqual(reopened.pages['01.png'][0].translation, 'Helloworld')

    def test_editor_shortcuts_update_save_state_and_redo_to_saved_state(self) -> None:
        self.item.setFontColor((255, 0, 0))
        self._save_page()
        edit = self._edit()
        QTest.keyClick(edit, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.assertTrue(self.canvas.projstate_unsaved)
        self.assertTrue(self.canvas.text_change_unsaved())
        QTest.keyClick(edit, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
        self.assertFalse(self.canvas.projstate_unsaved)
        self.assertFalse(self.canvas.text_change_unsaved())

    def test_composing_next_to_an_emoji_keeps_complete_characters(self) -> None:
        edit = self._edit()
        edit.selectAll()
        edit.insertPlainText('A👩‍🔧𠮷B')
        for key, expected in ((Qt.Key.Key_Right, '👩‍🔧'), (Qt.Key.Key_Delete, '')):
            cursor = edit.textCursor()
            cursor.setPosition(1)
            edit.setTextCursor(cursor)
            self._send_ime(edit, '한')
            QTest.keyClick(edit, key)
            self._send_ime(edit, commit='한')
            self._assert_translation('A' + expected + '한𠮷B', save=True)
            self.canvas.undo_textedit()
            if key == Qt.Key.Key_Delete:
                self.canvas.undo_textedit()
            self._assert_translation('A👩‍🔧𠮷B')

    def test_backspace_removes_one_grapheme_with_or_without_a_joiner(self) -> None:
        edit = self._edit()
        for text in ('🇰🇷', '한', 'e\u0301', '👩‍🔧', 'क्\u200dषि'):
            edit.setPlainText('A' + text)
            edit.moveCursor(QTextCursor.MoveOperation.End)
            QTest.keyClick(edit, Qt.Key.Key_Backspace)
            self._assert_translation('A')
            self.canvas.undo_textedit()
            self._assert_translation('A' + text)

    def test_joiner_between_letters_keeps_separate_editing_boundaries(self) -> None:
        panel = self._edit()
        for prefix, last in (('👩‍🔧', '😀'), ('क\u200d', '👍🏿'), ('🇰🇷\u200d', 'क')):
            panel.setPlainText(prefix + last)
            panel.moveCursor(QTextCursor.MoveOperation.End)
            QTest.keyClick(panel, Qt.Key.Key_Backspace)
            self._assert_translation(prefix)

        text = '가\u200d나'
        panel.setPlainText(text)
        for editor in (panel, self.item):
            if editor is self.item:
                self.canvas.gv.setFocus()
                editor.startEdit()
                self.app.processEvents()
            receiver = panel if editor is panel else self.canvas.gv.viewport()
            with self.subTest(editor=type(editor).__name__):
                cursor = editor.textCursor()
                cursor.setPosition(0)
                editor.setTextCursor(cursor)
                QTest.keyClick(receiver, Qt.Key.Key_Right)
                self.assertEqual(editor.textCursor().position(), 2)
                cursor.movePosition(QTextCursor.MoveOperation.End)
                editor.setTextCursor(cursor)
                QTest.keyClick(receiver, Qt.Key.Key_Backspace)
                self._assert_translation('가\u200d')
                self.canvas.undo_textedit()
                self._assert_translation(text)
                cursor = editor.textCursor()
                cursor.setPosition(0)
                editor.setTextCursor(cursor)
                QTest.keyClick(receiver, Qt.Key.Key_Delete)
                self._assert_translation('나')
                self.canvas.undo_textedit()
                self._assert_translation(text)

    def test_translation_commit_during_next_preedit_is_saved(self) -> None:
        edit = self._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        self._send_ime(edit, '한')
        self._send_ime(edit, 'ㄱ', commit='한')
        self._assert_translation('Hello\nworld한', save=True)
        self._send_ime(edit, commit='글')
        self._assert_translation('Hello\nworld한글', save=True)
        self.canvas.undo_textedit()
        self._assert_translation('Hello\nworld한')
        self.canvas.redo_textedit()
        self._assert_translation('Hello\nworld한글')

    def test_translation_ime_replacement_and_cancel_keep_one_undo(self) -> None:
        edit = self._edit()
        edit.selectAll()
        edit.insertPlainText('A𠮷B')
        apply_ruby(self.item.document().find('𠮷'), 'group', 'よし')
        self.item.updateUndoSteps()
        edit.setTextCursor(edit.document().find('𠮷'))
        self._send_ime(edit, '길')
        self._send_ime(edit, 'ㄷ', commit='길')
        self._send_ime(edit)
        self._assert_translation('A길B')
        for operation, expected in (
            (self.canvas.undo_textedit, 'A𠮷B'),
            (self.canvas.redo_textedit, 'A길B'),
        ):
            operation()
            self._assert_translation(expected)
            self.assertEqual(len(ruby_containers(self.item.document())), 1)

    def test_merged_typing_after_save_stays_dirty_through_undo_and_redo(self) -> None:
        for source in (False, True):
            with self.subTest(source=source):
                edit = self._edit(source)
                edit.moveCursor(QTextCursor.MoveOperation.End)
                QTest.keyClicks(edit, 'abc')
                self._save_page()
                command_count = self.canvas.text_undo_stack.count()
                QTest.keyClicks(edit, 'd')
                self.assertEqual(self.canvas.text_undo_stack.count(), command_count)
                self.assertTrue(self.canvas.text_change_unsaved())
                self.assertTrue(self.canvas.projstate_unsaved)
                self.canvas.undo_textedit()
                self.assertTrue(self.canvas.projstate_unsaved)
                self.canvas.redo_textedit()
                self.assertTrue(self.canvas.projstate_unsaved)
                self._save_page()
                self.assertFalse(self.canvas.text_change_unsaved())

    def test_merged_typing_can_undo_to_an_earlier_saved_state(self) -> None:
        edit = self._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'abc')
        self.canvas.undo()
        self.assertEqual(self.item.toPlainText(), 'Hello\nworld')
        self.assertFalse(self.canvas.text_change_unsaved())
        self.assertFalse(self.canvas.projstate_unsaved)

    def test_canvas_ime_commit_survives_cancelling_next_preedit(self) -> None:
        view = self.canvas.gv
        view.setFocus()
        self.item.startEdit()
        self.app.processEvents()
        self.item.setTextCursor(self.item.document().find('e'))
        self._send_ime(view, '한')
        self._send_ime(view, 'ㄱ', commit='한')
        self._assert_translation('H한llo\nworld')
        self.assertEqual(self.item.textCursor().block().layout().preeditAreaText(), 'ㄱ')
        self._send_ime(view)
        self._assert_translation('H한llo\nworld')
        self.canvas.undo_textedit()
        self._assert_translation('Hello\nworld')
        self.canvas.redo_textedit()
        self._assert_translation('H한llo\nworld')

    def test_canvas_typing_after_save_is_saved_on_page_change(self) -> None:
        self.item.startEdit()
        cursor = self.item.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.item.setTextCursor(cursor)
        self.canvas.gv.setFocus()
        self.app.processEvents()
        QTest.keyClicks(self.canvas.gv.viewport(), 'abc')
        self._save_page()
        QTest.keyClicks(self.canvas.gv.viewport(), 'd')
        self.assertTrue(self.canvas.text_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)
        self._revisit_page()
        self.assertEqual(self.item.toPlainText(), 'Hello\nworldabcd')

    def test_typing_after_whole_style_reset_is_saved_and_undoable(self) -> None:
        edit = self._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'abc')
        QTest.keyClick(edit, Qt.Key.Key_Return)
        QTest.keyClicks(edit, 'xyz')
        self.host.setFocus()
        self.app.processEvents()
        self.manager.apply_fontformat(FontFormat(font_size=26))
        self._save_page()
        edit = self._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'd')
        self.assertTrue(self.canvas.text_change_unsaved())
        self.canvas.undo_textedit()
        self.assertEqual(edit.toPlainText(), 'Hello\nworldabc\nxyz')
        self.assertFalse(self.canvas.text_change_unsaved())
        self.canvas.redo_textedit()
        self._revisit_page()
        self.assertEqual(self.item.toPlainText(), 'Hello\nworldabc\nxyzd')

    def test_canvas_typing_after_style_undo_restores_document_history_baseline(self) -> None:
        self.item.startEdit()
        self.canvas.gv.setFocus()
        self.app.processEvents()
        cursor = self.item.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.item.setTextCursor(cursor)
        QTest.keyClicks(self.canvas.gv.viewport(), 'abc')
        self.item.endEdit(keep_focus=False)
        self.host.setFocus()
        self.app.processEvents()
        before_style = self.canvas.text_undo_stack.count()
        self.manager.apply_fontformat(FontFormat(font_size=26))
        self.assertEqual(self.canvas.text_undo_stack.count(), before_style + 1)
        self.item.startEdit()
        self.canvas.gv.setFocus()
        self.app.processEvents()
        self.canvas.undo()
        self.assertEqual(self.canvas.text_undo_stack.count(), before_style + 1)
        self.assertEqual(self.canvas.text_undo_stack.index(), before_style)
        self.canvas.redo()
        self.assertEqual(self.canvas.text_undo_stack.index(), before_style + 1)
        self.canvas.undo()
        self._save_page()
        self.item.startEdit()
        self.canvas.gv.setFocus()
        self.app.processEvents()
        cursor = self.item.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.item.setTextCursor(cursor)
        QTest.keyClicks(self.canvas.gv.viewport(), 'd')
        self.assertTrue(self.canvas.text_change_unsaved())
        self._revisit_page()
        self.assertEqual(self.item.toPlainText(), 'Hello\nworldabcd')

    def test_block_inpaint_replay_saves_pixels_and_survives_drawing_history_clear(self) -> None:
        self.project.mask_array = np.zeros((200, 400), np.uint8)
        self.project.inpainted_array = np.full_like(self.project.img_array, 255)
        self.item.blk.region_inpaint_dict = {
            'inpaint_rect': [0, 0, 10, 10],
            'inpainted': np.zeros((10, 10, 3), np.uint8),
            'mask': np.full((10, 10), 255, np.uint8),
        }
        self.canvas.push_text_command(RunBlkTransCommand(
            self.canvas, [self.item], self.manager.pairwidget_list, 3,
        ))
        self._save_page()
        self.canvas.undo()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertEqual(self.project.inpainted_array[0, 0, 0], 255)
        self.assertEqual(self.project.mask_array[0, 0], 0)
        MainWindow.conditional_save(self.host)
        self.assertFalse(self.host.saveCurrentPage.call_args.kwargs['save_rst_only'])
        self.canvas.clear_draw_stack()
        self.canvas.redo()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertEqual(self.project.inpainted_array[0, 0, 0], 0)
        self.assertEqual(self.project.mask_array[0, 0], 255)
        command_ref = weakref.ref(self.canvas.text_undo_stack.command(0))
        self.canvas.clear_text_stack()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        self.assertIsNone(command_ref())

    def test_merged_typing_below_another_canvas_command_invalidates_saved_state(self) -> None:
        edit = self._edit(source=True)
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'abc')
        self._save_page()
        self.item.setFontColor((255, 0, 0))
        QTest.keyClicks(edit, 'd')
        self.canvas.undo()
        self.assertEqual(edit.toPlainText(), 'sourceabcd')
        self.assertTrue(self.canvas.text_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)

    def test_text_deletion_pixel_restore_stays_dirty_outside_draw_history(self) -> None:
        self.project.mask_array = np.full((200, 400), 255, np.uint8)
        self.project.inpainted_array = np.zeros_like(self.project.img_array)
        self.manager.onDeleteBlkItems(1)
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertEqual(self.project.mask_array[10, 10], 0)
        self._save_page()
        self.canvas.undo()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)
        self.assertEqual(self.project.mask_array[10, 10], 255)
        MainWindow.conditional_save(self.host)
        self.assertFalse(self.host.saveCurrentPage.call_args.kwargs['save_rst_only'])
        self.canvas.redo()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)

    def test_empty_history_shortcuts_do_not_dirty_saved_state(self) -> None:
        for mode in (0, 1):
            self.canvas.editor_index = mode
            self.canvas.undo()
            self.canvas.redo()
        self.canvas.undo_textedit()
        self.canvas.redo_textedit()
        self.assertFalse(self.canvas.projstate_unsaved)
        self.assertFalse(self.canvas.text_change_unsaved())
        self.assertFalse(self.canvas.draw_change_unsaved())

    def test_drawing_branch_is_dirty_and_history_clear_preserves_unsaved_edits(self) -> None:
        self.canvas.editor_index = 0
        image = QImage(5, 5, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(QColor('red'))
        self.canvas.push_draw_command(StrokeItemUndoCommand(
            self.canvas.drawingLayer, (0, 0, 5, 5), image,
        ))
        self._save_page()
        self.canvas.undo()
        self.canvas.redo()
        self.assertFalse(self.canvas.projstate_unsaved)
        self.canvas.undo()
        self.canvas.push_draw_command(StrokeItemUndoCommand(
            self.canvas.drawingLayer, (10, 10, 5, 5), image,
        ))
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.canvas.clear_draw_stack()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.canvas.editor_index = 1
        self.item.setFontColor((0, 255, 0))
        self.canvas.clear_text_stack()
        self.assertTrue(self.canvas.text_change_unsaved())
        self.canvas.clear_undostack(update_saved_step=True)
        self.assertFalse(self.canvas.draw_change_unsaved())
        self.assertFalse(self.canvas.text_change_unsaved())


if __name__ == '__main__':
    unittest.main()
