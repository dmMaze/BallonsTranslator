import gc
import os
import threading
import time
import unittest
import weakref
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent, QUrl
from qtpy.QtWidgets import QApplication

from ballontranslator.modules import codex
from ballontranslator.modules.exceptions import CodexSignInRequiredError, LLMRequestStopped
from ballontranslator.ui import codex_account, codex_sign_in
from ballontranslator.ui.codex_settings import CodexSettingsPanel
from ballontranslator.utils import shared
from ballontranslator.utils.config import ModuleConfig, pcfg

LINK = 'https://auth.openai.com/oauth/authorize?state=private-state'


class CodexSignInDialogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.account = codex.CodexAccount()
        self.account._loaded = True
        for patcher in (
            patch.object(codex, 'account', self.account),
            patch.object(codex_account, 'account', self.account),
            patch.object(pcfg, 'module', ModuleConfig()),
            patch.object(shared, 'HEADLESS', False),
            patch.object(self.app, '_codex_account_controller', None, create=True),
            patch.object(codex, '_http_client', side_effect=AssertionError('Unexpected HTTP')),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.controller = codex_account.CodexAccountController.instance()
        warning = patch('ballontranslator.ui.codex_account.QMessageBox.warning')
        self.warning = warning.start()
        self.addCleanup(warning.stop)

    def tearDown(self) -> None:
        if self.controller._link_dialog is not None:
            self.controller._link_dialog.cancel_button.click()
        if self.controller._sign_in_dialog is not None:
            self.controller._sign_in_dialog.reject()
        if self.controller.worker is not None:
            self.controller.cancel()
            self.finish_worker()
        self.controller.deleteLater()
        self.drain_deletes()
        self.doCleanups()
        super().tearDown()

    def drain_deletes(self) -> None:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        gc.collect()

    def finish_worker(self) -> None:
        worker = self.controller.worker
        self.assertIsNotNone(worker)
        self.assertTrue(worker.wait(2000))
        self.app.processEvents()
        self.assertIsNone(self.controller.worker)

    def commit_login(self, stop_event: threading.Event, show_url) -> None:
        self.account._credentials = {'account_id': 'signed-in-account'}
        self.account.auth_invalid = False

    def start_login_that_waits(self) -> threading.Event:
        """Start a sign-in that shows its link and waits, as the real one does, until released or cancelled."""
        released = threading.Event()

        def login(stop_event: threading.Event, show_url) -> None:
            show_url(LINK)
            while not released.is_set():
                if stop_event.wait(0.01):
                    raise LLMRequestStopped()
            self.commit_login(stop_event, show_url)

        for patcher in (patch.object(self.account, 'login', side_effect=login),
                        patch.object(self.account, 'catalog', return_value={})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.controller.start('login')
        deadline = time.monotonic() + 2
        while self.controller._link_dialog is None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNotNone(self.controller._link_dialog)
        return released

    def test_unsigned_refresh_opens_dialog_immediately_and_startup_stays_quiet(self) -> None:
        self.controller.restoreSession()
        self.finish_worker()
        self.assertIsNone(self.controller._sign_in_dialog)
        with patch.object(self.account, 'catalog', side_effect=AssertionError('Unexpected catalog request')):
            self.controller.start('refresh')
        dialog = self.controller._sign_in_dialog
        self.assertIsNotNone(dialog)
        self.assertIsNone(self.controller.worker)
        self.assertIn('need to sign in', dialog.message.text())
        self.assertFalse(dialog.sign_in_button.isHidden())
        self.assertTrue(dialog.continue_button.isHidden())
        self.warning.assert_not_called()

    def test_worker_failure_dispatches_one_invalid_dialog_on_gui_thread(self) -> None:
        self.account.auth_invalid = True
        thread = threading.Thread(target=codex_account.show_codex_sign_in_required,
                                  args=(CodexSignInRequiredError(invalid=True),))
        thread.start()
        thread.join(2)
        self.assertIsNone(self.controller._sign_in_dialog)
        self.app.processEvents()
        dialog = self.controller._sign_in_dialog
        self.assertIs(dialog.thread(), self.app.thread())
        self.assertIn('no longer valid', dialog.message.text())
        codex_account.show_codex_sign_in_required(CodexSignInRequiredError(invalid=True))
        self.assertIs(self.controller._sign_in_dialog, dialog)
        self.assertEqual(self.controller.account, '')
        self.warning.assert_not_called()

    def test_rejected_model_refresh_opens_invalid_signin_dialog(self) -> None:
        self.commit_login(threading.Event(), None)
        self.controller.account = self.account.cached_account_label

        def reject_catalog(stop_event: threading.Event) -> None:
            self.account.auth_invalid = True
            raise CodexSignInRequiredError(invalid=True)

        with patch.object(self.account, 'catalog', side_effect=reject_catalog) as refresh:
            self.controller.start('refresh')
            self.finish_worker()
        refresh.assert_called_once()
        dialog = self.controller._sign_in_dialog
        self.assertIn('no longer valid', dialog.message.text())
        self.assertFalse(dialog.sign_in_button.isHidden())
        self.assertTrue(dialog.continue_button.isHidden())
        self.assertEqual(self.controller.account, '')
        self.warning.assert_not_called()

    def test_signin_updates_same_dialog_to_continue_and_releases_it(self) -> None:
        panel = CodexSettingsPanel()
        self.addCleanup(panel.deleteLater)
        self.controller.start('refresh')
        dialog = self.controller._sign_in_dialog
        catalog = {'new-model': {'modalities': ['text', 'image'], 'efforts': ['high']}}
        with patch.object(self.account, 'login', side_effect=self.commit_login) as login, \
                patch.object(self.account, 'catalog', return_value=catalog) as refresh:
            dialog.sign_in_button.click()
            self.assertFalse(dialog.sign_in_button.isEnabled())
            self.finish_worker()
        login.assert_called_once()
        refresh.assert_called_once()
        self.assertIs(self.controller._sign_in_dialog, dialog)
        self.assertIn('You are signed in', dialog.message.text())
        self.assertTrue(dialog.sign_in_button.isHidden())
        self.assertTrue(dialog.cancel_button.isHidden())
        self.assertFalse(dialog.continue_button.isHidden())
        self.assertFalse(panel.account_status.isHidden())
        self.assertEqual(pcfg.module.codex_models, catalog)
        references = [weakref.ref(dialog), weakref.ref(dialog.sign_in_button)]
        with patch.object(self.controller, 'start') as restart:
            dialog.continue_button.click()
        restart.assert_not_called()
        self.assertIsNone(self.controller._sign_in_dialog)
        del dialog
        self.drain_deletes()
        self.assertTrue(all(ref() is None for ref in references))

    def test_login_failure_stays_in_dialog_and_can_be_retried(self) -> None:
        self.controller.start('refresh')
        dialog = self.controller._sign_in_dialog
        with patch.object(self.account, 'login', side_effect=RuntimeError('private provider data')):
            dialog.sign_in_button.click()
            self.finish_worker()
        self.assertTrue(dialog.sign_in_button.isEnabled())
        self.assertFalse(dialog.error.isHidden())
        self.assertNotIn('private provider data', dialog.error.text())
        self.assertTrue(dialog.continue_button.isHidden())
        self.warning.assert_not_called()

    def test_cancel_closes_dialog_and_stops_ongoing_signin_without_reopening(self) -> None:
        started = threading.Event()

        def login(stop_event: threading.Event, show_url) -> None:
            started.set()
            stop_event.wait(2)
            raise LLMRequestStopped()

        self.controller.start('refresh')
        dialog = self.controller._sign_in_dialog
        with patch.object(self.account, 'login', side_effect=login):
            dialog.sign_in_button.click()
            self.assertTrue(started.wait(2))
            worker = self.controller.worker
            dialog.cancel_button.click()
            self.assertTrue(worker.stop_event.is_set())
            self.finish_worker()
        self.assertIsNone(self.controller._sign_in_dialog)
        self.warning.assert_not_called()

    def test_committed_signin_succeeds_even_if_catalog_refresh_fails(self) -> None:
        self.controller.start('refresh')
        dialog = self.controller._sign_in_dialog
        with patch.object(self.account, 'login', side_effect=self.commit_login), \
                patch.object(self.account, 'catalog', side_effect=RuntimeError('catalog failure')):
            dialog.sign_in_button.click()
            self.finish_worker()
        self.assertFalse(dialog.continue_button.isHidden())
        self.assertTrue(dialog.cancel_button.isHidden())
        self.assertFalse(dialog.error.isHidden())
        self.warning.assert_not_called()

    def test_sign_in_shows_its_link_and_opens_no_browser_until_asked(self) -> None:
        with patch.object(codex_sign_in.QDesktopServices, 'openUrl', return_value=True) as open_url:
            released = self.start_login_that_waits()
            dialog = self.controller._link_dialog
            self.assertEqual(dialog.link.text(), LINK)
            self.assertTrue(dialog.link.isReadOnly())
            self.assertRegex(dialog.time_left.text(), r'\d:\d\d')
            open_url.assert_not_called()

            dialog.open_button.click()
            open_url.assert_called_once_with(QUrl(LINK))
        # The window stays with its countdown while the sign-in waits.
        self.assertIs(self.controller._link_dialog, dialog)
        self.assertTrue(dialog.isVisible())
        self.assertIn('default browser', dialog.message.text())
        self.assertFalse(self.controller.worker.stop_event.is_set())
        released.set()
        self.finish_worker()
        self.assertIsNone(self.controller._link_dialog)
        self.assertFalse(dialog.isVisible())
        self.assertEqual(self.controller.account, 'signed-in-account')
        self.warning.assert_not_called()

    def test_closing_the_window_after_opening_the_browser_leaves_the_sign_in_waiting(self) -> None:
        with patch.object(codex_sign_in.QDesktopServices, 'openUrl', return_value=True):
            released = self.start_login_that_waits()
            dialog = self.controller._link_dialog
            dialog.open_button.click()
        dialog.reject()
        self.assertIsNone(self.controller._link_dialog)
        self.assertFalse(self.controller.worker.stop_event.is_set())
        released.set()
        self.finish_worker()
        self.assertEqual(self.controller.account, 'signed-in-account')

    def test_a_copied_link_keeps_the_sign_in_waiting_and_the_window_closes_when_it_ends(self) -> None:
        released = self.start_login_that_waits()
        dialog = self.controller._link_dialog
        dialog.copy_button.click()
        self.assertEqual(QApplication.clipboard().text(), LINK)
        self.assertTrue(dialog.isVisible())
        self.assertFalse(self.controller.worker.stop_event.is_set())
        released.set()
        self.finish_worker()
        self.assertIsNone(self.controller._link_dialog)
        self.assertFalse(dialog.isVisible())
        self.assertEqual(self.controller.account, 'signed-in-account')

    def test_closing_the_window_after_copying_leaves_the_sign_in_waiting(self) -> None:
        released = self.start_login_that_waits()
        dialog = self.controller._link_dialog
        dialog.copy_button.click()
        dialog.reject()
        self.assertIsNone(self.controller._link_dialog)
        self.assertFalse(self.controller.worker.stop_event.is_set())
        released.set()
        self.finish_worker()
        self.assertEqual(self.controller.account, 'signed-in-account')

    def test_closing_the_window_without_a_choice_or_pressing_cancel_cancels_the_sign_in(self) -> None:
        for copy_first, close in ((False, 'reject'), (True, 'cancel_button')):
            with self.subTest(copy_first=copy_first, close=close):
                self.start_login_that_waits()
                dialog = self.controller._link_dialog
                if copy_first:
                    dialog.copy_button.click()
                if close == 'reject':
                    dialog.reject()
                else:
                    dialog.cancel_button.click()
                self.assertTrue(self.controller.worker.stop_event.is_set())
                self.finish_worker()
                self.assertIsNone(self.controller._link_dialog)
                self.assertEqual(self.controller.account, '')
        self.warning.assert_not_called()

    def test_the_countdown_follows_the_sign_in_timeout(self) -> None:
        dialog = codex_sign_in.CodexSignInLinkDialog(self.controller, LINK)
        self.addCleanup(dialog.deleteLater)
        self.assertAlmostEqual(dialog.deadline - time.monotonic(), codex.LOGIN_TIMEOUT_SECONDS, delta=2)
        self.assertTrue(dialog.countdown.isActive())
        dialog.deadline = time.monotonic() + 61.5
        dialog.updateTimeLeft()
        self.assertIn('1:02', dialog.time_left.text())
        dialog.deadline = time.monotonic() - 1
        dialog.updateTimeLeft()
        self.assertIn('timed out', dialog.time_left.text())
        self.assertFalse(dialog.countdown.isActive())

    def test_headless_auth_failure_never_creates_a_dialog(self) -> None:
        with patch.object(shared, 'HEADLESS', True):
            codex_account.show_codex_sign_in_required(CodexSignInRequiredError())
        self.assertIsNone(self.controller._sign_in_dialog)


if __name__ == '__main__':
    unittest.main()
