"""Translate native composition into committed edits shared by the two text editors."""
from __future__ import annotations

from bisect import bisect_right
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Iterator, Optional

from qtpy.QtCore import Qt
from qtpy.QtGui import QInputMethodEvent, QKeyEvent, QTextCharFormat, QTextCursor, QTextDocument

from ..annotations import prepare_ruby_insertion, ruby_values, text_combine_upright_values
from ..rendering.indexing import _grapheme_ranges, _utf16_length

if TYPE_CHECKING:
    from ..item import TextBlkItem
    from .widgets import SourceTextEdit


class TextEditHistoryMixin:
    """Keep Qt document steps in sync with the paired canvas undo command.

    >>> callable(TextEditHistoryMixin.setPlainTextAndKeepUndoStack)
    True
    """

    def updateUndoSteps(self) -> None:
        self.old_undo_steps = self.document().availableUndoSteps()

    def _on_undo_available_changed(self, available: bool) -> None:
        # Whole-document and style replacements may clear history outside undo().
        if not available:
            self.updateUndoSteps()

    def _replay(self, action: Callable[[], None]) -> None:
        previous = self.in_redo_undo
        self.in_redo_undo = True
        try:
            action()
        finally:
            self.in_redo_undo = previous
            self.updateUndoSteps()

    def undo(self) -> None:
        self._replay(self.document().undo)

    def redo(self) -> None:
        self._replay(self.document().redo)

    def setPlainTextAndKeepUndoStack(self, text: str) -> None:
        cursor = QTextCursor(self.document())
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(text)

    def _history_shortcut(self, event: QKeyEvent) -> bool:
        ctrl = Qt.KeyboardModifier.ControlModifier
        key, modifiers = event.key(), event.modifiers()
        if key == Qt.Key.Key_Z and modifiers == ctrl:
            signal = self.undo_signal
        elif ((key == Qt.Key.Key_Y and modifiers == ctrl)
              or (key == Qt.Key.Key_Z and modifiers == ctrl | Qt.KeyboardModifier.ShiftModifier)):
            signal = self.redo_signal
        else:
            return False
        event.accept()
        signal.emit()
        return True


def publish_change(
    editor: SourceTextEdit | TextBlkItem,
    start: int, removed: int, text: str, joined: bool = False,
    *, formatting: Optional[bool] = None,
) -> None:
    """Keep document merges and the corresponding canvas command in lockstep."""
    steps = editor.document().availableUndoSteps()
    added = steps - editor.old_undo_steps
    if not formatting and (removed or text):
        editor.propagate_user_edited.emit(start, removed, text, joined or added == 0)
    if added > 0:
        editor.old_undo_steps = steps
        if not joined:
            if formatting is None:
                editor.push_undo_stack.emit(added)
            else:
                editor.push_undo_stack.emit(added, formatting)


def prepare_preedit_key(editor: SourceTextEdit | TextBlkItem, event: QKeyEvent) -> Optional[int]:
    key = event.key()
    moving = key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down)
    if not moving and key not in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
        return None
    # Backspace can split a combining sequence even outside IME composition.
    if editor.textCursor().block().text().isascii():
        return None
    if moving:
        return editor.textCursor().position()
    if event.modifiers() == Qt.KeyboardModifier.NoModifier:
        align_preedit_cursor(editor, backspace=key == Qt.Key.Key_Backspace)
    return None


def align_preedit_cursor(
    editor: SourceTextEdit | TextBlkItem, before: Optional[int] = None, *, backspace: bool = False,
) -> None:
    """Keep movement and deletion on whole grapheme boundaries during composition."""
    cursor = editor.textCursor()
    pos = cursor.position()
    deleting = before is None
    if pos == before or (deleting and cursor.hasSelection()):
        return
    block = cursor.block()
    offset = cursor.positionInBlock()
    ranges = _grapheme_ranges(block.text())
    index = bisect_right(ranges, (offset - int(backspace), block.length())) - 1
    if index < 0:
        return
    start, end = ranges[index]
    if deleting:
        if end - start == 1 or offset != (end if backspace else start):
            return
        target = start if backspace else end
    elif start < offset < end:
        target = end if pos > before else start
    else:
        return
    keep = deleting or cursor.hasSelection()
    mode = QTextCursor.MoveMode.KeepAnchor if keep else QTextCursor.MoveMode.MoveAnchor
    cursor.setPosition(block.position() + target, mode)
    editor.setTextCursor(cursor)


def inserted_text(cursor: QTextCursor | QTextDocument, start: int, length: int) -> str:
    """Qt can include the non-selectable final paragraph separator in a change."""
    if not length:
        return ''
    # setPlainText can notify listeners while the editor cursor is null.
    cursor = QTextCursor(cursor)
    cursor.setPosition(start)
    end = min(start + length, cursor.document().characterCount() - 1)
    cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
    return cursor.selectedText()


class InputMethod:
    """Track a selection removed by Qt before the eventual IME commit.

    >>> InputMethod().active
    False
    """

    active = False
    pending: Optional[int] = None
    _format: Optional[QTextCharFormat] = None

    def reset(self) -> None:
        self.pending = self._format = None

    def preserve_format(self, span: QTextCursor, text: str) -> None:
        """Only restore formatting at the original selection, never a per-letter reading."""
        if self.pending != span.selectionStart():
            return
        if not text:
            self._format = span.charFormat()
            return
        fmt = self._format
        if (fmt is not None and not any(c in text for c in '\r\n\u2028\u2029')
                and ruby_values(fmt)[2] != 'mono' and not text_combine_upright_values(fmt)[1]
                and span.charFormat() != fmt):
            span.setCharFormat(fmt)

    @contextmanager
    def dispatch(
        self, cursor: QTextCursor, event: QInputMethodEvent,
        send: Callable[[QInputMethodEvent], None],
        set_cursor: Optional[Callable[[QTextCursor], None]] = None,
    ) -> Iterator[tuple[tuple[int, int, str, bool], ...]]:
        """Report only committed UTF-16 edits, even when another preedit follows.

        >>> callable(InputMethod.dispatch)
        True
        """
        base = cursor.selectionStart()
        selected = cursor.selectionEnd() - base
        document = cursor.document()
        before = document.characterCount()
        commit = event.commitString()
        # Qt applies replacement offsets after it removes the selection.
        limit = before - 1 - selected
        start = max(0, min(limit, base + event.replacementStart()))
        removed = min(event.replacementLength(), limit - start)
        separate = selected and not start <= base <= start + removed
        joined = self.pending is not None and bool(commit or removed)
        original = None

        # contentsChange may invalidate an entire paragraph for a change in
        # preedit alone. Ordinary edits between events still need propagation.
        self.active = True
        try:
            if joined:
                cursor.joinPreviousEditBlock()
            elif commit and set_cursor:
                cursor.beginEditBlock()
            if set_cursor and (selected or removed or commit):
                span = QTextCursor(cursor)
                if start != base or removed:
                    shift = selected if start > base else 0
                    span.setPosition(start + shift)
                    end = start + removed + (shift if separate else selected)
                    span.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
                if commit:
                    prepare_ruby_insertion(span, commit)
                    if not event.replacementStart() and not removed:
                        set_cursor(span)
                else:
                    original = span.charFormat()
            send(event)
            if set_cursor and joined and commit:
                span.setPosition(start)
                span.setPosition(start + _utf16_length(commit), QTextCursor.MoveMode.KeepAnchor)
                self.preserve_format(span, commit)
        finally:
            if joined or (commit and set_cursor):
                cursor.endEditBlock()
            self.active = False

        try:
            if not commit:
                # A repeated preedit can leave a new selection untouched.
                # Only join a later commit if Qt really deleted text.
                if document.characterCount() == before:
                    yield ()
                    return
                if event.preeditString():
                    self.pending = start
                    self._format = original
            if separate:
                # Keep any formatted text between two disjoint edits intact.
                yield ((base, selected, '', joined), (start, removed, commit, True))
            else:
                yield ((start, selected + removed, commit, joined),)
        finally:
            if commit or not event.preeditString():
                self.reset()
