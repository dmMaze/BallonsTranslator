"""Shared Codex sign-in controls and recovery dialog."""

from __future__ import annotations

import math
import time
from typing import Optional

from qtpy.QtCore import QSize, Qt, QTimer, QUrl
from qtpy.QtGui import QDesktopServices, QIcon
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ballontranslator.modules.codex import LOGIN_TIMEOUT_SECONDS
from .codex_account import CodexAccountController
from .misc import themed_icon_path


class CodexSignInButton(QPushButton):
    """Use the same browser sign-in affordance in settings and recovery."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setText(self.tr('Sign in'))
        self.setObjectName('CodexSignInButton')
        self.setToolTip(self.tr('Sign in with ChatGPT'))
        self.setIcon(QIcon(themed_icon_path('arrow-up-right.svg')))
        self.setIconSize(QSize(14, 14))
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)


class CodexSignInDialog(QDialog):
    """Keep authentication recovery open until cancelled or acknowledged.

    >>> CodexSignInDialog.__name__
    'CodexSignInDialog'
    """

    def __init__(self, controller: CodexAccountController, invalid: bool) -> None:
        super().__init__()
        self.controller = controller
        self.invalid = invalid
        self.setWindowTitle(self.tr('Codex sign-in'))
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(380)
        layout = QVBoxLayout(self)
        layout.setSpacing(16)
        self.message = QLabel(self)
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.message)
        self.error = QLabel(self)
        self.error.setWordWrap(True)
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.sign_in_button = CodexSignInButton(self)
        self.sign_in_button.setObjectName('RunPipelinePrimaryButton')
        self.sign_in_button.clicked.connect(self.startSignIn)
        buttons.addWidget(self.sign_in_button)
        self.cancel_button = QPushButton(self.tr('Cancel'), self)
        self.cancel_button.setObjectName('RunPipelineSecondaryButton')
        self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_button)
        self.continue_button = QPushButton(self.tr('Continue'), self)
        self.continue_button.setObjectName('RunPipelinePrimaryButton')
        self.continue_button.clicked.connect(self.accept)
        buttons.addWidget(self.continue_button)
        layout.addLayout(buttons)
        controller.changed.connect(self.refreshAccount)
        self.refreshAccount()

    def setSignInRequired(self, invalid: bool) -> None:
        self.invalid = self.invalid or invalid
        self.refreshAccount()

    def startSignIn(self) -> None:
        self.error.clear()
        self.error.hide()
        self.controller.start('login')

    def refreshAccount(self) -> None:
        signed_in = bool(self.controller.account)
        if signed_in:
            self.message.setText(self.tr('You are signed in to Codex.'))
        elif self.invalid:
            self.message.setText(self.tr('Your Codex sign-in is no longer valid. Please sign in again.'))
        else:
            self.message.setText(self.tr('You need to sign in to use Codex.'))
        self.sign_in_button.setVisible(not signed_in)
        self.sign_in_button.setEnabled(self.controller.worker is None)
        self.cancel_button.setVisible(not signed_in)
        self.continue_button.setVisible(signed_in)

    def showError(self, message: str) -> None:
        self.error.setText(message)
        self.error.show()

    def reject(self) -> None:
        worker = self.controller.worker
        if worker is not None and worker.action == 'login':
            self.controller.cancel()
        super().reject()


class CodexSignInLinkDialog(QDialog):
    """Offer a sign-in link to open in the default browser or to copy.

    The sign-in page answers to this computer, so any browser on it can
    finish the sign-in, not only the default one. Nothing opens until the
    user chooses. The window stays open with a countdown of the time the
    sign-in waits, and the controller closes it when the sign-in ends.
    Closing it after the link was copied or opened leaves the sign-in
    waiting; otherwise closing it cancels the sign-in. The link is never
    logged.

    >>> CodexSignInLinkDialog.__name__
    'CodexSignInLinkDialog'
    """

    def __init__(self, controller: CodexAccountController, url: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.url = url
        self.handed_over = False
        # The sign-in starts its wait as it shows the link, just before this.
        self.deadline = time.monotonic() + LOGIN_TIMEOUT_SECONDS
        self.setWindowTitle(self.tr('Sign in with ChatGPT'))
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        intro = QLabel(self.tr('Sign in on the ChatGPT page, in any browser on this computer.'), self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        link_row = QHBoxLayout()
        self.link = QLineEdit(url, self)
        self.link.setReadOnly(True)
        self.link.setCursorPosition(0)
        link_row.addWidget(self.link, 1)
        self.copy_button = QToolButton(self)
        self.copy_button.setIcon(QIcon(themed_icon_path('copy.svg')))
        self.copy_button.setIconSize(QSize(16, 16))
        self.copy_button.setText(self.tr('Copy'))
        self.copy_button.setToolTip(self.tr('Copy the link'))
        self.copy_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.copy_button.clicked.connect(self.copyLink)
        link_row.addWidget(self.copy_button)
        layout.addLayout(link_row)
        self.message = QLabel(self.tr(
            'Open the page in your default browser, or copy the link and paste it into the browser you want to use.'
        ), self)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.time_left = QLabel(self)
        layout.addWidget(self.time_left)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel_button = QPushButton(self.tr('Cancel'), self)
        self.cancel_button.setObjectName('RunPipelineSecondaryButton')
        self.cancel_button.clicked.connect(self.cancelSignIn)
        buttons.addWidget(self.cancel_button)
        self.open_button = QPushButton(self.tr('Open in Browser'), self)
        self.open_button.setObjectName('RunPipelinePrimaryButton')
        self.open_button.setDefault(True)
        self.open_button.clicked.connect(self.openInBrowser)
        buttons.addWidget(self.open_button)
        layout.addLayout(buttons)
        self.countdown = QTimer(self)
        self.countdown.setInterval(1000)
        self.countdown.timeout.connect(self.updateTimeLeft)
        self.countdown.start()
        self.updateTimeLeft()

    def updateTimeLeft(self) -> None:
        seconds = max(0, math.ceil(self.deadline - time.monotonic()))
        if seconds == 0:
            self.countdown.stop()
            self.time_left.setText(self.tr('The sign-in has timed out.'))
            return
        minutes, seconds = divmod(seconds, 60)
        self.time_left.setText(self.tr('Time left: {time}').format(time=f'{minutes}:{seconds:02d}'))

    def copyLink(self) -> None:
        QApplication.clipboard().setText(self.url)
        self.handed_over = True
        self.message.setText(self.tr(
            'Link copied. Paste it into a browser on this computer and sign in there. '
            'This window closes when you are done.'
        ))

    def openInBrowser(self) -> None:
        if QDesktopServices.openUrl(QUrl(self.url)):
            self.handed_over = True
            self.message.setText(self.tr(
                'The page is open in your default browser. Sign in there. '
                'This window closes when you are done.'
            ))
            return
        # The sign-in still waits, and the link can be pasted by hand.
        self.message.setText(self.tr(
            'Could not open the browser. Copy the link and paste it into a browser on this computer.'
        ))

    def cancelSignIn(self) -> None:
        self.controller.cancel()
        super().reject()

    def reject(self) -> None:
        if not self.handed_over:
            self.controller.cancel()
        super().reject()

    def done(self, result: int) -> None:
        self.countdown.stop()
        super().done(result)
