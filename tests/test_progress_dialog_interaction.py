import os
import unittest
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QPoint, QPointF, Qt
from qtpy.QtGui import QHideEvent, QMouseEvent, QShowEvent
from qtpy.QtTest import QSignalSpy, QTest
from qtpy.QtWidgets import QApplication, QMainWindow, QWidget

from ballontranslator.ui.custom_widget import (
    ImgtransProgressMessageBox,
    ProgressMessageBox,
)
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.mainwindowbars import LeftBar, TitleBar
from ballontranslator.utils import shared

if shared.FLAG_QT6:
    from qtpy.QtGui import QAction
else:
    from qtpy.QtWidgets import QAction


def get_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def make_mouse_event(event_type, local_pos: QPoint, global_pos: QPoint, button, buttons):
    if shared.FLAG_QT6:
        return QMouseEvent(event_type, QPointF(local_pos), QPointF(global_pos), button, buttons, Qt.KeyboardModifier.NoModifier)
    return QMouseEvent(event_type, local_pos, global_pos, button, buttons, Qt.KeyboardModifier.NoModifier)


class _HostWindow(MainWindow):
    def __init__(self) -> None:
        QWidget.__init__(self)

    def changeEvent(self, event) -> None:
        QWidget.changeEvent(self, event)

    def closeEvent(self, event) -> None:
        QWidget.closeEvent(self, event)


class ProgressDialogInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = get_app()

    def test_modality_defaults(self) -> None:
        generic = ProgressMessageBox('Task: ', True)
        pipeline = ImgtransProgressMessageBox()
        try:
            self.assertTrue(generic.isModal())
            self.assertFalse(pipeline.isModal())
        finally:
            generic.deleteLater()
            pipeline.deleteLater()

    def test_drag_moves_dialog_and_stop_button_still_emits(self) -> None:
        dialog = ImgtransProgressMessageBox()
        dialog.resize(260, 120)
        dialog.move(100, 100)
        dialog.show_fitted()
        self.app.processEvents()
        try:
            start_pos = dialog.frameGeometry().topLeft()
            local = QPoint(12, 12)
            g_start = dialog.mapToGlobal(local)
            g_end = g_start + QPoint(45, 30)

            press = make_mouse_event(
                QMouseEvent.Type.MouseButtonPress,
                local,
                g_start,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
            )
            move = make_mouse_event(
                QMouseEvent.Type.MouseMove,
                local + QPoint(45, 30),
                g_end,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
            )
            release = make_mouse_event(
                QMouseEvent.Type.MouseButtonRelease,
                local + QPoint(45, 30),
                g_end,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
            )

            dialog.mousePressEvent(press)
            dialog.mouseMoveEvent(move)
            dialog.mouseReleaseEvent(release)
            self.app.processEvents()

            self.assertEqual(dialog.frameGeometry().topLeft(), start_pos + QPoint(45, 30))
            self.assertTrue(dialog._user_moved)

            pos_before_stop = dialog.frameGeometry().topLeft()
            spy = QSignalSpy(dialog.stop_clicked)
            QTest.mouseClick(dialog.stop_button, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            self.assertEqual(len(spy), 1)
            self.assertEqual(dialog.frameGeometry().topLeft(), pos_before_stop)
        finally:
            dialog.hide()
            dialog.deleteLater()

    def test_showed_and_hidden_ignore_spontaneous_events(self) -> None:
        dialog = ProgressMessageBox('Task: ', True, modal=False)
        showed_spy = QSignalSpy(dialog.showed)
        hidden_spy = QSignalSpy(dialog.hidden)
        try:
            dialog.show_fitted()
            self.app.processEvents()
            self.assertEqual(len(showed_spy), 1)

            spont_hide = QHideEvent()
            spont_show = QShowEvent()
            class _SpontaneousHide(QHideEvent):
                def spontaneous(self) -> bool:
                    return True
            class _SpontaneousShow(QShowEvent):
                def spontaneous(self) -> bool:
                    return True
            dialog.hideEvent(_SpontaneousHide())
            self.assertEqual(len(hidden_spy), 0)

            dialog.showEvent(_SpontaneousShow())
            self.assertEqual(len(showed_spy), 1)
            del spont_hide, spont_show

            dialog.hide()
            self.app.processEvents()
            self.assertEqual(len(hidden_spy), 1)

            dialog.show_fitted()
            dialog.done(0)
            self.app.processEvents()
            self.assertEqual(len(showed_spy), 2)
            self.assertEqual(len(hidden_spy), 2)
        finally:
            dialog.deleteLater()

    def test_titlebar_and_leftbar_lock_preserve_disabled_actions(self) -> None:
        host = QMainWindow()
        titlebar = TitleBar(host)
        leftbar = LeftBar(host)
        pre_disabled_title = titlebar.editToolBtn.menu().actions()[0]
        pre_disabled_title.setEnabled(False)
        enabled_title = titlebar.editToolBtn.menu().actions()[1]
        self.assertTrue(enabled_title.isEnabled())

        pre_disabled_left = leftbar.findChildren(QAction)[0]
        pre_disabled_left.setEnabled(False)
        enabled_left = leftbar.findChildren(QAction)[1]
        self.assertTrue(enabled_left.isEnabled())

        try:
            titlebar.set_interaction_locked(True)
            self.assertTrue(titlebar.isEnabled())
            if not shared.ON_MACOS:
                self.assertTrue(titlebar.minBtn.isEnabled())
                self.assertTrue(titlebar.maxBtn.isEnabled())
                self.assertFalse(titlebar.closeBtn.isEnabled())
            for btn in (
                titlebar.editToolBtn,
                titlebar.viewToolBtn,
                titlebar.goToolBtn,
                titlebar.toolsToolBtn,
                titlebar.sponsorToolBtn,
            ):
                self.assertFalse(btn.isEnabled())
            self.assertFalse(enabled_title.isEnabled())
            self.assertFalse(pre_disabled_title.isEnabled())

            titlebar.set_interaction_locked(False)
            if not shared.ON_MACOS:
                self.assertTrue(titlebar.closeBtn.isEnabled())
            for btn in (
                titlebar.editToolBtn,
                titlebar.viewToolBtn,
                titlebar.goToolBtn,
                titlebar.toolsToolBtn,
                titlebar.sponsorToolBtn,
            ):
                self.assertTrue(btn.isEnabled())
            self.assertTrue(enabled_title.isEnabled())
            self.assertFalse(pre_disabled_title.isEnabled())

            leftbar.set_interaction_locked(True)
            self.assertFalse(leftbar.isEnabled())
            self.assertFalse(enabled_left.isEnabled())
            self.assertFalse(pre_disabled_left.isEnabled())

            leftbar.set_interaction_locked(False)
            self.assertTrue(leftbar.isEnabled())
            self.assertTrue(enabled_left.isEnabled())
            self.assertFalse(pre_disabled_left.isEnabled())
        finally:
            host.deleteLater()

    def test_host_lock_transition_and_reanchoring(self) -> None:
        host = _HostWindow()
        host.resize(800, 600)
        host.move(100, 100)
        host.titleBar = TitleBar(host)
        host.leftBar = LeftBar(host)
        host.centralStackWidget = QWidget(host)
        host.bottomBar = QWidget(host)
        host._progress_interaction_locked = False
        host.update_progress_msgbox = ProgressMessageBox('Updating: ', False, host, modal=False)
        host.auto_tate_chu_yoko_progress = ProgressMessageBox('', True, host, modal=False)
        host.imgtrans_progress_msgbox = ImgtransProgressMessageBox(host)
        prepare_msgbox = ProgressMessageBox('Preparing: ', True, host, modal=False)
        host.module_manager = SimpleNamespace(
            prepare_msgbox=prepare_msgbox,
            progress_msgbox=host.imgtrans_progress_msgbox,
        )
        for d in (
            host.update_progress_msgbox,
            host.auto_tate_chu_yoko_progress,
            host.imgtrans_progress_msgbox,
            prepare_msgbox,
        ):
            d.showed.connect(host.on_imgtrans_progressbox_showed)
            d.showed.connect(host._sync_progress_interaction_lock)
            d.hidden.connect(host._sync_progress_interaction_lock)

        host.show()
        self.app.processEvents()
        try:
            # 1. Showing prepare locks work area while keeping TitleBar enabled.
            prepare_msgbox.show_fitted()
            self.app.processEvents()
            self.assertTrue(host._progress_interaction_locked)
            self.assertFalse(host.leftBar.isEnabled())
            self.assertFalse(host.centralStackWidget.isEnabled())
            self.assertFalse(host.bottomBar.isEnabled())
            self.assertTrue(host.titleBar.isEnabled())

            # 2. Transitioning to imgtrans_progress_msgbox keeps lock active.
            host.imgtrans_progress_msgbox.show_fitted()
            prepare_msgbox.done(0)
            self.app.processEvents()
            self.assertTrue(host._progress_interaction_locked)
            self.assertFalse(host.centralStackWidget.isEnabled())

            # 3. Moving host re-anchors un-dragged dialog to bottom-right.
            host.move(160, 140)
            self.app.processEvents()
            expected = host.mapToGlobal(
                QPoint(
                    host.width() - host.imgtrans_progress_msgbox.width(),
                    host.height() - host.imgtrans_progress_msgbox.height(),
                )
            )
            self.assertEqual(host.imgtrans_progress_msgbox.pos(), expected)

            # 4. Once dragged by user, moving host does not override position.
            custom_pos = QPoint(20, 20)
            host.imgtrans_progress_msgbox.move(custom_pos)
            host.imgtrans_progress_msgbox._user_moved = True
            host.move(200, 180)
            self.app.processEvents()
            self.assertEqual(host.imgtrans_progress_msgbox.pos(), custom_pos)

            # 5. Hiding last dialog unlocks work area.
            host.imgtrans_progress_msgbox.hide()
            self.app.processEvents()
            self.assertFalse(host._progress_interaction_locked)
            self.assertTrue(host.leftBar.isEnabled())
            self.assertTrue(host.centralStackWidget.isEnabled())
            self.assertTrue(host.bottomBar.isEnabled())
            if not shared.ON_MACOS:
                self.assertTrue(host.titleBar.closeBtn.isEnabled())
        finally:
            host.close()
            host.deleteLater()


if __name__ == '__main__':
    unittest.main()
