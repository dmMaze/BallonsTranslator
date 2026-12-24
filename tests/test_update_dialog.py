import os
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import Qt, QTranslator
from qtpy.QtWidgets import QApplication, QFrame, QLabel, QPushButton, QTextBrowser

from ballontranslator.ui.configpanel import ConfigPanel
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.update_dialog import (
    RELEASE_WINDOW_WIDTH,
    UpdateReleaseDialog,
    format_release_markdown,
    select_release_note_section,
    simplified_release_date,
    strip_release_images,
)


def get_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class UpdateReleaseDialogTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = get_app()

    def test_only_automatic_checks_fail_without_a_dialog(self) -> None:
        panel = ConfigPanel()
        self.addCleanup(panel.deleteLater)
        window = SimpleNamespace(
            configPanel=panel, tr=str, on_create_errdialog=mock.Mock(),
            update_thread=mock.Mock(), _update_progress_visible=False,
        )
        window.update_thread.isBusy.return_value = False
        for manual, preview in ((False, False), (True, False), (False, True)):
            with self.subTest(manual=manual, preview=preview):
                window.on_create_errdialog.reset_mock()
                MainWindow.check_for_updates(window, manual=manual, show_release_info=preview)
                self.assertFalse(panel.check_update_btn.isEnabled())
                with mock.patch('ballontranslator.ui.mainwindow.LOGGER.warning') as warning:
                    MainWindow.on_update_failed(window, 'issuer error', 'details')
                self.assertTrue(panel.check_update_btn.isEnabled())
                self.assertIn('Failed to check for updates.', panel.latest_version_label.text())
                if manual or preview:
                    window.on_create_errdialog.assert_called_once()
                    self.assertIn('details', window.on_create_errdialog.call_args.args)
                else:
                    window.on_create_errdialog.assert_not_called()
                    warning.assert_called_once()
                    self.assertIn('issuer error', warning.call_args.args)

    def test_confirmed_install_failure_after_automatic_check_is_visible(self) -> None:
        window = SimpleNamespace(
            configPanel=mock.Mock(), tr=str, on_create_errdialog=mock.Mock(),
            _manual_update_check=False, _update_progress_visible=True,
            update_progress_msgbox=mock.Mock(),
        )
        MainWindow.on_update_failed(window, 'download failed', 'details')
        window.update_progress_msgbox.done.assert_called_once()
        window.on_create_errdialog.assert_called_once()
        window.configPanel.setLatestVersion.assert_not_called()

    def test_strips_images_without_removing_release_markdown(self):
        markdown = strip_release_images(
            '<img src="https://example.invalid/demo.gif" />\n\n- Fixed UI\n\n![Demo](demo.png)'
        )

        self.assertEqual(markdown, '- Fixed UI')

    def test_formats_unordered_list_spacing(self):
        self.assertEqual(format_release_markdown('* Fixed UI'), '* \xa0Fixed UI')

    def test_selects_localized_section_and_removes_headings(self):
        markdown = (
            '## Changelog\n'
            '### Fixes\n'
            '- Fixed UI\n'
            '## 更新说明\n'
            '### 修复\n'
            '- 修复界面'
        )

        self.assertEqual(
            select_release_note_section(markdown, 'en_US'),
            '- Fixed UI',
        )
        self.assertEqual(
            select_release_note_section(markdown, 'zh_CN'),
            '- 修复界面',
        )
        self.assertEqual(
            select_release_note_section(markdown, 'zh-CN'),
            '- 修复界面',
        )

    def test_release_section_fallbacks_handle_missing_or_empty_content(self):
        self.assertEqual(
            select_release_note_section('## 更新说明\n- 修复界面', 'en_US'),
            '',
        )
        self.assertEqual(
            select_release_note_section('# Notes\n- Fixed UI', 'en_US'),
            '- Fixed UI',
        )
        self.assertEqual(select_release_note_section('## Changelog', 'en_US'), '')
        self.assertEqual(select_release_note_section('', 'zh_CN'), '')

    def test_localized_sections_are_boundaries_at_different_heading_levels(self):
        markdown = '# Changelog\n- Fixed UI\n### 更新说明\n- 修复界面'

        self.assertEqual(
            select_release_note_section(markdown, 'en_US'),
            '- Fixed UI',
        )
        self.assertEqual(
            select_release_note_section(markdown, 'zh_CN'),
            '- 修复界面',
        )

    def test_preview_dialog_has_only_a_safe_close_action(self):
        release_info = SimpleNamespace(
            tag_name='v1.5.6',
            name='v1.5.6',
            html_url='https://example.invalid/v1.5.6',
            body='',
            published_at='',
        )
        result = SimpleNamespace(
            current_version='1.5.6',
            latest_version='1.5.6',
            release_info=release_info,
        )

        dialog = UpdateReleaseDialog(result, allow_update=False)

        self.assertIsNotNone(dialog.findChild(QPushButton, 'UpdateDialogPrimaryButton'))
        self.assertIsNone(dialog.findChild(QPushButton, 'UpdateDialogCancelButton'))
        dialog.close()

    def test_sponsor_link_uses_compiled_chinese_translation(self):
        release_info = SimpleNamespace(
            tag_name='v1.5.6',
            name='v1.5.6',
            html_url='',
            body='',
            published_at='',
        )
        result = SimpleNamespace(
            current_version='1.5.5',
            latest_version='1.5.6',
            release_info=release_info,
        )
        translator = QTranslator()
        self.assertTrue(translator.load('zh_CN', 'resources/translate'))
        self.app.installTranslator(translator)
        try:
            dialog = UpdateReleaseDialog(result, display_language='zh_CN')
            message = dialog.findChild(
                QLabel, 'UpdateReleaseSponsorMessage'
            )
            self.assertIn('>赞助</a>', message.text())
            dialog.close()
        finally:
            self.app.removeTranslator(translator)


if __name__ == '__main__':
    unittest.main()
