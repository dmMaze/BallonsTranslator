from difflib import SequenceMatcher
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple, Union

from qtpy.QtGui import QTextCharFormat, QTextCursor, QTextDocument
from qtpy.QtCore import QPointF, QRectF
try:
    from qtpy.QtWidgets import QUndoCommand
except:
    from qtpy.QtGui import QUndoCommand

from ..item import TextBlkItem, TextBlock
from ..annotations import insert_plain_text, prepare_ruby_insertion
from ..rendering.indexing import _utf16_boundaries
from .widgets import TransTextEdit, SourceTextEdit
from ballontranslator.utils.fontformat import (
    FontFormat,
    TextTransformStack,
)
from ballontranslator.utils.text_effects import TextEffectStack
from ballontranslator.utils.text_alpha_mask import TextAlphaMask
from ballontranslator.utils.bubble_shape import BubbleShape
from ...misc import doc_replace, doc_replace_no_shift
from ..shape_control import TextBlkShapeControl
from ...page_search_widget import PageSearchWidget, Matched
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.text_processing import capitalize_sentences


def propagate_user_edit(
    target_edit: Union[TransTextEdit, TextBlkItem],
    pos: int,
    removed: int,
    added_text: str,
    joint_previous: bool = False,
) -> None:
    """Replay one raw Qt UTF-16 edit in the paired document.

    Glyph clusters do not affect document positions, and the source-provided
    removal count avoids Python code-point length inference for supplementary
    characters.

    >>> callable(propagate_user_edit)
    True
    """
    cursor = target_edit.textCursor()
    cursor.setPosition(pos)
    if joint_previous:
        cursor.joinPreviousEditBlock()
    else:
        cursor.beginEditBlock()
    if removed > 0:
        # Some Qt document replacements include the terminal paragraph
        # separator in charsRemoved. It is not cursor-selectable.
        selection_end = min(
            pos + removed,
            target_edit.document().characterCount() - 1,
        )
        cursor.setPosition(
            selection_end,
            QTextCursor.MoveMode.KeepAnchor,
        )
    # During focus loss the paired editor may already have focus. Replaying
    # the edit must not publish it again as a new user action.
    in_redo_undo = target_edit.in_redo_undo
    target_edit.in_redo_undo = True
    try:
        if isinstance(target_edit, TextBlkItem):
            prepare_ruby_insertion(cursor, added_text)
            insert_plain_text(
                cursor, added_text, vertical=target_edit.fontformat.vertical,
            )
        else:
            cursor.insertText(added_text)
        cursor.endEditBlock()
        target_edit.old_undo_steps = target_edit.document().availableUndoSteps()
    finally:
        target_edit.in_redo_undo = in_redo_undo


def _replace_changed_text(
    document: QTextDocument,
    before: str,
    after: str,
) -> bool:
    """Replace only changed spans in one document edit block.

    >>> document = QTextDocument('hELLO world')
    >>> _replace_changed_text(document, 'hELLO world', 'Hello world')
    True
    >>> document.toPlainText()
    'Hello world'
    >>> _replace_changed_text(document, 'Hello world', 'Hello world')
    False
    """
    if before == after:
        return False
    if document.toPlainText() != before:
        raise ValueError('document text changed before replacement')

    if len(before) == len(after):
        replacements = [
            (index, index + 1, index, index + 1)
            for index, (old, new) in enumerate(zip(before, after))
            if old != new
        ]
    else:
        replacements = [
            (old_start, old_end, new_start, new_end)
            for tag, old_start, old_end, new_start, new_end
            in SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
            if tag != 'equal'
        ]

    boundaries = _utf16_boundaries(before)
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    try:
        for old_start, old_end, new_start, new_end in reversed(replacements):
            formats = []
            for index in range(old_start, old_end):
                format_cursor = QTextCursor(document)
                format_cursor.setPosition(boundaries[index])
                format_cursor.setPosition(
                    boundaries[index + 1],
                    QTextCursor.MoveMode.KeepAnchor,
                )
                formats.append(QTextCharFormat(format_cursor.charFormat()))

            cursor.setPosition(boundaries[old_start])
            cursor.setPosition(
                boundaries[old_end],
                QTextCursor.MoveMode.KeepAnchor,
            )
            insertion_format = QTextCharFormat(cursor.charFormat())
            cursor.removeSelectedText()
            for index, character in enumerate(after[new_start:new_end]):
                char_format = (
                    formats[min(index, len(formats) - 1)]
                    if formats
                    else insertion_format
                )
                cursor.insertText(character, char_format)
    finally:
        cursor.endEditBlock()
    return True


BubbleShapeState = Tuple[Optional[BubbleShape], bool, Tuple[float, float, float, float]]


class SetBubbleShapeCommand(QUndoCommand):
    """Restore constraint activation, cubic nodes and logical frame together."""

    def __init__(self, items: Sequence[TextBlkItem], before: Sequence[BubbleShapeState],
                 after: Sequence[BubbleShapeState]) -> None:
        super().__init__()
        self.items, self.before, self.after = tuple(items), tuple(before), tuple(after)
        if len(self.items) != len(self.before) or len(self.items) != len(self.after):
            raise ValueError('bubble edit state must match its targets')
        self.initial_shapes = [item.blk.koharu_initial_shape for item in items]

    def _apply(self, states: Sequence[BubbleShapeState]) -> None:
        for item, (shape, enabled, rect) in zip(self.items, states):
            item.set_bubble_shape(shape, enabled, QRectF(*rect))

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)
        for item, initial in zip(self.items, self.initial_shapes):
            item.blk.koharu_initial_shape = initial


class SetTextTransformCommand(QUndoCommand):
    """Atomically apply complete transform state to one or more items."""

    def __init__(
        self,
        items: Sequence[TextBlkItem],
        before: Sequence[TextTransformStack],
        after: Sequence[TextTransformStack],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        self.items = tuple(items)
        if len(self.items) != len(before) or len(self.items) != len(after):
            raise ValueError("items, before, and after must have the same length")
        self.before = tuple(before)
        self.after = tuple(after)
        self.refresh_callback = refresh_callback

    @classmethod
    def create(
        cls,
        items: Sequence[TextBlkItem],
        before: Sequence[TextTransformStack],
        after: Sequence[TextTransformStack],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> Optional["SetTextTransformCommand"]:
        """Build a command, or return ``None`` for an unchanged state."""
        command = cls(items, before, after, refresh_callback)
        return None if command.before == command.after else command

    def _apply(self, states: Sequence[TextTransformStack]) -> None:
        for item, state in zip(self.items, states):
            item.set_text_transform(state, preview=False)
        if self.refresh_callback is not None:
            self.refresh_callback()

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class SetTextEffectStackCommand(QUndoCommand):
    """Atomically replace complete effect state on selected text items.

    >>> SetTextEffectStackCommand.create([], [], []) is None
    True
    """

    def __init__(
        self,
        items: Sequence[TextBlkItem],
        before: Sequence[TextEffectStack],
        after: Sequence[TextEffectStack],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        self.items = tuple(items)
        if len(self.items) != len(before) or len(self.items) != len(after):
            raise ValueError("items, before, and after must have the same length")
        self.before = tuple(before)
        self.after = tuple(after)
        self.refresh_callback = refresh_callback

    @classmethod
    def create(
        cls,
        items: Sequence[TextBlkItem],
        before: Sequence[TextEffectStack],
        after: Sequence[TextEffectStack],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> Optional["SetTextEffectStackCommand"]:
        command = cls(items, before, after, refresh_callback)
        return None if command.before == command.after else command

    def _apply(self, states: Sequence[TextEffectStack]) -> None:
        for item, state in zip(self.items, states):
            item.set_text_effects(state, preview=False)
        if self.refresh_callback is not None:
            self.refresh_callback()

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class SetTextAlphaMaskCommand(QUndoCommand):
    """Replace one TextBlock-owned mask without touching document history.

    >>> hasattr(SetTextAlphaMaskCommand, 'create')
    True
    """

    def __init__(
        self,
        item: TextBlkItem,
        before: Optional[TextAlphaMask],
        after: Optional[TextAlphaMask],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        if before is not None and not isinstance(before, TextAlphaMask):
            raise TypeError('before mask requires TextAlphaMask or None')
        if after is not None and not isinstance(after, TextAlphaMask):
            raise TypeError('after mask requires TextAlphaMask or None')
        self.item = item
        self.before = before
        self.after = after
        self.refresh_callback = refresh_callback

    @classmethod
    def create(
        cls,
        item: TextBlkItem,
        before: Optional[TextAlphaMask],
        after: Optional[TextAlphaMask],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> Optional["SetTextAlphaMaskCommand"]:
        if before == after:
            return None
        return cls(item, before, after, refresh_callback)

    def _apply(self, mask: Optional[TextAlphaMask]) -> None:
        self.item.set_text_alpha_mask(mask, preview=False)
        if self.refresh_callback is not None:
            self.refresh_callback()

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class MoveBlkItemsCommand(QUndoCommand):
    def __init__(
        self,
        items: List[TextBlkItem],
        before_positions: Optional[Sequence[QPointF]] = None,
        after_positions: Optional[Sequence[QPointF]] = None,
    ):
        super(MoveBlkItemsCommand, self).__init__()
        self.items = list(items)
        self.old_pos_lst: List[QPointF] = []
        self.new_pos_lst: List[QPointF] = []
        if before_positions is not None and len(before_positions) != len(self.items):
            raise ValueError('items and before_positions must have the same length')
        if after_positions is not None and len(after_positions) != len(self.items):
            raise ValueError('items and after_positions must have the same length')
        for index, item in enumerate(self.items):
            logical = item.logical_position()
            logical_offset = logical - item.pos()
            before = (
                QPointF(before_positions[index])
                if before_positions is not None
                else item._old_pos + logical_offset
            )
            after = (
                QPointF(after_positions[index])
                if after_positions is not None
                else logical
            )
            self.old_pos_lst.append(before)
            self.new_pos_lst.append(after)
            item._old_pos = item.pos()
        if self.old_pos_lst == self.new_pos_lst:
            self.setObsolete(True)

    def _apply(self, previous: Sequence[QPointF], positions: Sequence[QPointF]) -> None:
        for item, start, position in zip(self.items, previous, positions):
            item.set_logical_position(position, previous=start)
            item._old_pos = item.pos()

    def redo(self) -> None:
        self._apply(self.old_pos_lst, self.new_pos_lst)

    def undo(self) -> None:
        self._apply(self.new_pos_lst, self.old_pos_lst)


class MoveByKeyCommand(QUndoCommand):
    def __init__(
        self,
        blkitems: List[TextBlkItem],
        direction: QPointF,
    ) -> None:
        super().__init__()
        self.blkitems = blkitems
        self.direction = direction
        self.ori_pos_list = []
        self.end_pos_list = []
        for blk in blkitems:
            pos = blk.logical_position()
            self.ori_pos_list.append(pos)
            self.end_pos_list.append(pos + direction)

    def undo(self):
        for blk, pos in zip(self.blkitems, self.ori_pos_list):
            blk.set_logical_position(pos)
            blk._old_pos = blk.pos()

    def redo(self):
        for blk, pos in zip(self.blkitems, self.end_pos_list):
            blk.set_logical_position(pos)
            blk._old_pos = blk.pos()

    def mergeWith(self, other: QUndoCommand) -> bool:
        canmerge = (
            self.blkitems == other.blkitems
            and self.direction == other.direction
        )
        if canmerge:
            self.end_pos_list = other.end_pos_list
        return canmerge

    def id(self):
        return 1


class ApplyFontformatCommand(QUndoCommand):
    """Apply one captured whole-format value to the selected text items."""

    def __init__(
        self,
        items: List[TextBlkItem],
        trans_widget_lst: List[TransTextEdit],
        fontformat: FontFormat,
    ):
        super(ApplyFontformatCommand, self).__init__()
        self.items = items
        self.old_html_lst = []
        self.old_rect_lst = []
        self.old_fmt_lst = []
        # Redo must replay the format that was applied when the command was
        # created, even if the live global/preset format changes afterwards.
        self.new_fmt = fontformat.deepcopy()
        self.trans_widget_lst = trans_widget_lst
        for item in items:
            self.old_html_lst.append(item.toHtml())
            # get_fontformat() deep-copies FontFormat, including its complete
            # typed transform, so whole-format undo restores it as well.
            self.old_fmt_lst.append(item.get_fontformat())
            self.old_rect_lst.append(item.absBoundingRect(qrect=True))

    def redo(self) -> None:
        for item, edit in zip(self.items, self.trans_widget_lst):
            # This command owns the whole style transaction, even while the
            # canvas item has focus. Nested document commands corrupt replay.
            blocked = item.block_change_signal
            item.block_change_signal = True
            try:
                item.set_fontformat(self.new_fmt, set_char_format=True)
            finally:
                item.block_change_signal = blocked
                item.updateUndoSteps()
            edit.document().clearUndoRedoStacks()

    def undo(self) -> None:
        for rect, item, html, fmt, edit in zip(
            self.old_rect_lst,
            self.items,
            self.old_html_lst,
            self.old_fmt_lst,
            self.trans_widget_lst,
        ):
            blocked = item.block_change_signal
            item.block_change_signal = True
            try:
                item.load_rich_text_html(html)
                item.set_fontformat(fmt)
                item.setRect(rect)
            finally:
                item.block_change_signal = blocked
                item.updateUndoSteps()
            edit.document().clearUndoRedoStacks()

    
class ReshapeItemCommand(QUndoCommand):
    def __init__(self, item: TextBlkItem):
        super(ReshapeItemCommand, self).__init__()
        self.item = item
        self._old_rect = item._old_rect
        self._source_rect = item.blk.koharu_source_rect
        self._new_rect = item.absBoundingRect(qrect=True)
        self.idx = -1

    def redo(self) -> None:
        # A manual resize establishes the next free-text search frame.
        self.item.blk.koharu_source_rect = None
        if self.idx < 0:
            self.idx += 1
            return
        self.item.setRect(self._new_rect)

    def undo(self) -> None:
        self.item.blk.koharu_source_rect = self._source_rect
        self.item.setRect(self._old_rect)

    def mergeWith(self, command: QUndoCommand):
        item = command.item
        if self.item != item:
            return False
        self._new_rect = item.absBoundingRect(qrect=True)
        return True


class RotateItemCommand(QUndoCommand):
    """Commit a shared angle and restore each block's starting angle on undo."""

    def __init__(self, before: Sequence[Tuple[TextBlkItem, float]], angle: float) -> None:
        super().__init__()
        self.before = tuple(before)
        self.angle = angle

    def redo(self) -> None:
        for item, _ in self.before:
            item.setAngle(self.angle)

    def undo(self) -> None:
        for item, original in self.before:
            item.setAngle(original)


class _LayoutState(NamedTuple):
    rect: QRectF
    size: float
    shape: Optional[BubbleShape]
    initial_shape: Optional[BubbleShape]
    margin: Optional[float]
    reference: Optional[float]
    source_rect: Optional[list[float]]

    @classmethod
    def capture(cls, item: TextBlkItem) -> '_LayoutState':
        block = item.blk
        return cls(item.absBoundingRect(qrect=True), item.fontformat.font_size,
                   block.bubble_shape, block.koharu_initial_shape, block.bubble_margin,
                   block.koharu_base_px, block.koharu_source_rect)


class AutoLayoutCommand(QUndoCommand):
    """Group layout edits in native document history and restore their frames.

    >>> callable(AutoLayoutCommand.undo)
    True
    """

    def __init__(self, items: Sequence[TextBlkItem], editors: Sequence[TransTextEdit],
                 layout: Callable[[TextBlkItem], Optional[bool]]) -> None:
        super().__init__()
        self.items, self.editors = tuple(items), tuple(editors)
        self.before = [_LayoutState.capture(item) for item in items]
        self.after: list[_LayoutState] = []
        self.changed: list[tuple[bool, bool]] = []
        for item, editor in zip(self.items, self.editors):
            old_steps = (item.document().availableUndoSteps(), editor.document().availableUndoSteps())
            replaying = item.in_redo_undo, editor.in_redo_undo
            item.in_redo_undo = editor.in_redo_undo = True
            cursors = QTextCursor(item.document()), QTextCursor(editor.document())
            for cursor in cursors:
                cursor.beginEditBlock()
            try:
                layout(item)
            finally:
                for cursor in cursors:
                    cursor.endEditBlock()
                item.in_redo_undo, editor.in_redo_undo = replaying
                item.updateUndoSteps()
                editor.updateUndoSteps()
            self.changed.append((item.old_undo_steps != old_steps[0], editor.old_undo_steps != old_steps[1]))
            self.after.append(_LayoutState.capture(item))
        self.initial_redo = True

    def has_changes(self) -> bool:
        return self.before != self.after or any(item or editor for item, editor in self.changed)

    def _restore(self, states: Sequence[_LayoutState], redo: bool) -> None:
        for item, editor, state, changes in zip(self.items, self.editors, states, self.changed):
            replaying = item.in_redo_undo, editor.in_redo_undo
            item.in_redo_undo = editor.in_redo_undo = True
            try:
                size_changed = item.fontformat.font_size != state.size
                item.fontformat.font_size = state.size
                block = item.blk
                block.koharu_base_px = state.reference
                block.bubble_margin = state.margin
                block.koharu_initial_shape = state.initial_shape
                block.bubble_shape = state.shape
                block.koharu_source_rect = state.source_rect
                profile = item.layout.profile_for_shape(state.shape if block.bubble_layout else None)
                item.layout.set_block_flow(block, profile)
                for target, changed in zip((item, editor), changes):
                    if changed:
                        if redo:
                            target.document().redo()
                        else:
                            target.document().undo()
                item.setRect(state.rect)
                if size_changed:
                    # The format panel writes its active format back when the
                    # selection changes. Keep it in sync with restored sizes.
                    item.inline_format_changed.emit()
            finally:
                item.in_redo_undo, editor.in_redo_undo = replaying
                item.updateUndoSteps()
                editor.updateUndoSteps()

    def redo(self) -> None:
        if self.initial_redo:
            self.initial_redo = False
            return
        self._restore(self.after, True)

    def undo(self) -> None:
        self._restore(self.before, False)


class SqueezeCommand(QUndoCommand):
    def __init__(self, blkitem_lst: List[TextBlkItem], ctrl: TextBlkShapeControl):
        super(SqueezeCommand, self).__init__()
        self.blkitem_lst = blkitem_lst
        self.old_rect_lst = []
        self.ctrl = ctrl
        for item in blkitem_lst:
            self.old_rect_lst.append(item.absBoundingRect(qrect=True))
    
    def redo(self):
        for blk in self.blkitem_lst:
            blk.squeezeBoundingRect()

    def undo(self):
        for blk, rect in zip(self.blkitem_lst, self.old_rect_lst):
            blk.setRect(rect, repaint=True)
            if blk.under_ctrl:
                self.ctrl.updateBoundingRect()

class TextItemEditCommand(QUndoCommand):
    def __init__(self, blkitem: TextBlkItem, trans_edit: TransTextEdit, num_steps: int, formatpanel=None):
        super(TextItemEditCommand, self).__init__()
        self.op_counter = 0
        self.edit = trans_edit
        self.blkitem = blkitem
        self.num_steps = num_steps
        self.is_formatting = blkitem.is_formatting
        self.old_ffmt_values = self.new_ffmt_values = None
        if blkitem.is_formatting and blkitem.old_ffmt_values is not None:
            self.old_ffmt_values = blkitem.old_ffmt_values.copy()
            self.new_ffmt_values = self.old_ffmt_values.copy()
            for k in self.new_ffmt_values:
                self.new_ffmt_values[k] = getattr(blkitem.fontformat, k)
        self.formatpanel = formatpanel

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return
        
        self.blkitem.repaint_on_changed = False
        if self.new_ffmt_values is not None:
            for k, v in self.new_ffmt_values.items():
                self.blkitem.fontformat[k] = v
        self.blkitem.redo()
        self.blkitem.repaint_on_changed = True
        if self.num_steps > 0:
            self.blkitem.repaint_background()

        if self.is_formatting and self.blkitem == self.formatpanel.textblk_item:
            multi_size = not self.blkitem.isEditing() and self.blkitem.isMultiFontSize()
            self.formatpanel.set_active_format(self.blkitem.get_fontformat(), multi_size)

        if self.edit is not None and not self.is_formatting:
            self.edit.redo()

    def undo(self):
        self.blkitem.repaint_on_changed = False
        if self.old_ffmt_values is not None:
            for k, v in self.old_ffmt_values.items():
                self.blkitem.fontformat[k] = v
        self.blkitem.undo()
        self.blkitem.repaint_on_changed = True
        if self.num_steps > 0:
            self.blkitem.repaint_background()

        if self.is_formatting and self.blkitem == self.formatpanel.textblk_item:
            multi_size = not self.blkitem.isEditing() and self.blkitem.isMultiFontSize()
            self.formatpanel.set_active_format(self.blkitem.get_fontformat(), multi_size)

        if self.edit is not None and not self.is_formatting:
            self.edit.undo()


class TextEditCommand(QUndoCommand):
    def __init__(self, edit: Union[SourceTextEdit, TransTextEdit], num_steps: int, blkitem: TextBlkItem) -> None:
        super().__init__()
        # TODO: remove it for transtextedit
        self.edit = edit
        self.blkitem = blkitem
        self.op_counter = 0
        self.num_steps = num_steps

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return
        self.edit.redo()
        if self.blkitem is not None:
            self.blkitem.redo()

    def undo(self):
        self.edit.undo()
        if self.blkitem is not None:
            self.blkitem.undo()


class PageReplaceOneCommand(QUndoCommand):
    def __init__(self, se: PageSearchWidget, parent=None):
        super(PageReplaceOneCommand, self).__init__(parent)
        self.op_counter = 0
        self.sw = se
        self.reptxt = self.sw.replace_editor.toPlainText()
        self.sel_start = self.sw.current_cursor.selectionStart()
        self.oritxt = self.sw.current_cursor.selectedText()
        self.ori_len = len(self.oritxt)
        self.edit: Union[SourceTextEdit, TransTextEdit] = self.sw.current_edit
        self.edit_is_src = type(self.edit) == SourceTextEdit
        self.blkitem = self.sw.textblk_item_list[self.sw.current_edit.idx]

        if self.sw.current_edit is not None and self.sw.isVisible():
            move = self.sw.move_cursor(1)
            if move == 0:
                self.sw.result_pos = min(self.sw.counter_sum - 1, self.sw.result_pos + 1)
            else:
                self.sw.result_pos = 0

        if not self.edit_is_src:
            cursor = self.blkitem.textCursor()
            cursor.setPosition(self.sel_start)
            cursor.setPosition(self.sel_start+self.ori_len, QTextCursor.MoveMode.KeepAnchor)
            cursor.beginEditBlock()
            cursor.insertText(self.reptxt)
            cursor.endEditBlock()

        self.rep_cursor = self.edit.textCursor()
        self.rep_cursor.setPosition(self.sel_start)
        self.rep_cursor.setPosition(self.sel_start+self.ori_len, QTextCursor.MoveMode.KeepAnchor)
        self.rep_cursor.insertText(self.reptxt)
        self.edit.updateUndoSteps()

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return

        if self.sw.current_edit is not None and self.sw.isVisible():
            move = self.sw.move_cursor(1)
            if move == 0:
                self.sw.result_pos = min(self.sw.counter_sum - 1, self.sw.result_pos + 1)
            else:
                self.sw.result_pos = 0

        if not self.edit_is_src:
            self.blkitem.redo()
        self.edit.redo()

    def undo(self):
        if not self.edit_is_src:
            self.blkitem.undo()
        self.sw.update_cursor_on_insert = False
        self.edit.undo()
        self.sw.update_cursor_on_insert = True
        if self.sw.current_edit is not None and self.sw.isVisible():
            move = self.sw.move_cursor(-1)
            if move == 0:
                self.sw.result_pos = max(self.sw.result_pos - 1, 0)
            else:
                self.sw.result_pos = self.sw.counter_sum - 1
            self.sw.updateCounterText()


class PageReplaceAllCommand(QUndoCommand):

    def __init__(self, search_widget: PageSearchWidget) -> None:
        super().__init__()
        self.op_counter = 0
        self.sw = search_widget

        self.rstedit_list: List[SourceTextEdit] = []
        self.blkitem_list: List[TextBlkItem] = []
        curpos_list: List[List[Matched]] = []
        for edit, highlighter in zip(self.sw.search_rstedit_list, self.sw.highlighter_list):
            self.rstedit_list.append(edit)
            curpos_list.append(list(highlighter.matched_map.values()))

        replace = self.sw.replace_editor.toPlainText()
        for edit, curpos_lst in zip(self.rstedit_list, curpos_list):
            redo_blk = type(edit) == TransTextEdit
            if redo_blk:
                blkitem = self.sw.textblk_item_list[edit.idx]
                self.blkitem_list.append(blkitem)
            span_list = [[matched.start, matched.end] for matched in curpos_lst]
            sel_list = doc_replace(edit.document(), span_list, replace)
            if redo_blk:
                doc_replace_no_shift(blkitem.document(), sel_list, replace)
                blkitem.updateUndoSteps()

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return

        for edit in self.rstedit_list:
            edit.redo()
        for blkitem in self.blkitem_list:
            blkitem.redo()

    def undo(self):
        for edit in self.rstedit_list:
            edit.undo()
        for blkitem in self.blkitem_list:
            blkitem.undo()


class GlobalRepalceAllCommand(QUndoCommand):
    def __init__(self, sceneitem_list: dict, background_list: dict, target_text: str, proj: ProjImgTrans) -> None:
        super().__init__()
        self.op_counter = -1
        self.proj = proj
        self.trans_list = sceneitem_list['trans']
        self.src_list = sceneitem_list['src']
        self.btrans_list = background_list['trans']
        self.bsrc_list = background_list['src']

        for trans_dict in self.trans_list:
            edit: TransTextEdit = trans_dict['edit']
            item: TextBlkItem = trans_dict['item']
            matched_map = trans_dict['matched_map']
            sel_list = doc_replace(edit.document(), matched_map, target_text)

            doc_replace_no_shift(item.document(), sel_list, target_text)
            item.updateUndoSteps()
            item.updateUndoSteps()

            trans_dict.pop('matched_map')

        for src_dict in self.src_list:
            edit: SourceTextEdit = src_dict['edit']
            edit.setPlainTextAndKeepUndoStack(src_dict['replace'])
            edit.updateUndoSteps()
            src_dict.pop('replace')

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return

        for trans_dict in self.trans_list:
            edit: TransTextEdit = trans_dict['edit']
            item: TextBlkItem = trans_dict['item']
            edit.redo()
            item.redo()

        for src_dict in self.src_list:
            edit: SourceTextEdit = src_dict['edit']
            edit.redo()

        for trans_dict in self.btrans_list:
            blk: TextBlock = self.proj.pages[trans_dict['pagename']][trans_dict['idx']]
            blk.translation = trans_dict['replace']
            blk.rich_text = trans_dict['replace_html']

        for src_dict in self.bsrc_list:
            blk: TextBlock = self.proj.pages[src_dict['pagename']][src_dict['idx']]
            blk.text = src_dict['replace']

    def undo(self):
        for trans_dict in self.trans_list:
            edit: TransTextEdit = trans_dict['edit']
            item: TextBlkItem = trans_dict['item']
            edit.undo()
            item.undo()

        for src_dict in self.src_list:
            edit: SourceTextEdit = src_dict['edit']
            edit.undo()

        for trans_dict in self.btrans_list:
            blk: TextBlock = self.proj.pages[trans_dict['pagename']][trans_dict['idx']]
            blk.translation = trans_dict['ori']
            blk.rich_text = trans_dict['ori_html']

        for src_dict in self.src_list:
            blk: TextBlock = self.proj.pages[src_dict['pagename']][src_dict['idx']]
            blk.text = src_dict['ori']


class CapitalizeTextItemsCommand(QUndoCommand):
    """Capitalize selected item documents and their paired editors together."""

    def __init__(
        self,
        changes: Sequence[tuple[TextBlkItem, TransTextEdit, str, str]],
    ) -> None:
        super().__init__()
        self.changes = tuple(changes)
        self._first_redo = True

    @classmethod
    def create(
        cls,
        items: Sequence[TextBlkItem],
        edits: Sequence[TransTextEdit],
    ) -> Optional['CapitalizeTextItemsCommand']:
        """Build one command for changed synchronized pairs, or no command."""
        if len(items) != len(edits):
            raise ValueError('items and edits must have the same length')

        changes = []
        for item, edit in zip(items, edits):
            before = item.toPlainText()
            if edit.toPlainText() != before:
                return None
            after = capitalize_sentences(before)
            if after != before:
                changes.append((item, edit, before, after))
        return cls(changes) if changes else None

    @staticmethod
    def _repaint_once(item: TextBlkItem, callback: Callable[[], object]) -> None:
        repaint_on_changed = item.repaint_on_changed
        item.repaint_on_changed = False
        try:
            callback()
        finally:
            item.repaint_on_changed = repaint_on_changed
        item.repaint_background()

    def _apply_first_redo(self) -> None:
        for item, edit, before, after in self.changes:
            item_in_history = item.in_redo_undo
            edit_in_history = edit.in_redo_undo
            item.in_redo_undo = True
            edit.in_redo_undo = True
            try:
                self._repaint_once(
                    item,
                    lambda: _replace_changed_text(
                        item.document(),
                        before,
                        after,
                    ),
                )
                _replace_changed_text(edit.document(), before, after)
            finally:
                item.in_redo_undo = item_in_history
                edit.in_redo_undo = edit_in_history
            item.updateUndoSteps()
            edit.updateUndoSteps()

    def _step_history(self, operation: str) -> None:
        for item, edit, _before, _after in self.changes:
            self._repaint_once(item, getattr(item, operation))
            getattr(edit, operation)()

    def redo(self) -> None:
        if self._first_redo:
            self._first_redo = False
            self._apply_first_redo()
            return
        self._step_history('redo')

    def undo(self) -> None:
        self._step_history('undo')


class MultiPasteCommand(QUndoCommand):
    def __init__(self, text_list: Union[str, List], blkitems: List[TextBlkItem], etrans: List[TransTextEdit]) -> None:
        super().__init__()
        self.op_counter = -1
        self.blkitems = blkitems
        self.etrans = etrans

        if len(blkitems) > 0:
            if isinstance(text_list, str):
                text_list = [text_list] * len(blkitems)

        for blkitem, etran, text in zip(self.blkitems, self.etrans, text_list):
            etran.setPlainTextAndKeepUndoStack(text)
            cursor = QTextCursor(blkitem.document())
            cursor.select(QTextCursor.SelectionType.Document)
            insert_plain_text(cursor, text, vertical=blkitem.fontformat.vertical)

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return
        for blkitem, etran in zip(self.blkitems, self.etrans):
            blkitem.redo()
            etran.redo()

    def undo(self):
        for blkitem, etran in zip(self.blkitems, self.etrans):
            blkitem.undo()
            etran.undo()
