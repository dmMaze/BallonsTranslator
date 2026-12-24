from typing import Iterable, Optional

from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QCompleter,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)
from qtpy.QtCore import (
    QAbstractListModel,
    QEvent,
    QLocale,
    QModelIndex,
    QObject,
    QSignalBlocker,
    QSize,
    Signal,
    Qt,
)
from qtpy.QtGui import (
    QActionGroup,
    QColor,
    QFocusEvent,
    QFont,
    QIcon,
    QHideEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QTextCursor,
)

from ballontranslator.utils import shared
from ballontranslator.utils import config as C
from ballontranslator.utils.fontformat import (
    FontFormat,
    FontWeight,
    coerce_font_weight,
    font_weight_to_qt,
)
from ballontranslator.utils.font_registry import FontEntry, FontFace, normalize_key
from ballontranslator.utils.bubble_shape import BubbleShape
from ballontranslator.utils.font_refresh import runtime_font_refresh_supported
from ...custom_widget import (
    AlignmentChecker,
    CheckableLabel,
    ColorPickerLabel,
    QFontChecker,
    RefreshButton,
    SizeComboBox,
    SizeControlLabel,
    TextCheckerLabel,
    Widget,
)
from ..item import TextBlkItem
from ..font_family import qfont_with_family
from ..annotations import (
    DEFAULT_EMPHASIS_POSITION,
    EMPHASIS_GLYPHS,
    EMPHASIS_POSITIONS,
    EMPHASIS_STYLES,
    OLDSTYLE_NUMS,
    RubyValidationError,
)
from .advanced import TextAdvancedFormatPanel
from ..effects.panel import TextEffectPanel
from ..transforms.edit_session import TextTransformEditSession
from ..effects.edit_session import TextEffectEditSession
from ..transforms.panel import TextTransformPanel
from .presets import TextStylePresetPanel
from .size_edit_session import FontSizeEditSession
from .commands import (
    ffmt_change_font_family_and_weight,
    handle_ffmt_change,
    restore_canvas_view_focus,
)
from .spacing_drag import SpacingDragSession
from ... import shared_widget as SW

class LineEdit(QLineEdit):

    return_pressed_wochange = Signal()
    return_pressed = Signal()

    def __init__(self, content: str = None, parent = None):
        super().__init__(content, parent)
        self.textChanged.connect(self.on_text_changed)
        self._text_changed = False
        self.editingFinished.connect(self.on_editing_finished)
        # self.returnPressed.connect(self.on_return_pressed)

    def on_text_changed(self):
        self._text_changed = True

    def on_editing_finished(self):
        self._text_changed = False

    def focusOutEvent(self, e: QFocusEvent) -> None:
        self._text_changed = False
        return super().focusOutEvent(e)

    def keyPressEvent(self, e: QKeyEvent) -> None:
        super().keyPressEvent(e)
        if e.key() == Qt.Key.Key_Return:
            self.return_pressed.emit()
            if not self._text_changed:
                self.return_pressed_wochange.emit()


class IncrementalBtn(QPushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFixedSize(12, 12)


class AlignmentBtnGroup(QFrame):
    param_changed = Signal(str, int)
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.alignLeftChecker = AlignmentChecker(self)
        self.alignCenterChecker = AlignmentChecker(self)
        self.alignRightChecker = AlignmentChecker(self)
        self.alignTopChecker = AlignmentChecker(self)
        self.alignMiddleChecker = AlignmentChecker(self)
        self.alignBottomChecker = AlignmentChecker(self)
        self.horizontal_buttons = (self.alignLeftChecker, self.alignCenterChecker, self.alignRightChecker)
        self.vertical_buttons = (self.alignTopChecker, self.alignMiddleChecker, self.alignBottomChecker)

        hlayout = QHBoxLayout(self)
        for button, name, label in zip(
            self.horizontal_buttons + self.vertical_buttons,
            ('Left', 'Center', 'Right', 'Top', 'Middle', 'Bottom'),
            (self.tr('Left'), self.tr('Center'), self.tr('Right'),
             self.tr('Top'), self.tr('Center'), self.tr('Bottom')),
        ):
            button.setObjectName(f'Align{name}Checker')
            button.setToolTip(label)
            button.setAccessibleName(label)
            button.clicked.connect(self.alignBtnPressed)
            hlayout.addWidget(button)
        hlayout.setSpacing(0)
        hlayout.setContentsMargins(8, 8, 8, 8)
        self.setAlignment(0)

    def alignBtnPressed(self) -> None:
        btn = self.sender()
        buttons = self.vertical_buttons if self.vertical else self.horizontal_buttons
        alignment = buttons.index(btn)
        self.setAlignment(alignment, self.vertical)
        self.param_changed.emit('vertical_alignment' if self.vertical else 'alignment', alignment)

    def setAlignment(self, alignment: int, vertical: bool = False) -> None:
        self.vertical = vertical
        for mode, buttons in ((False, self.horizontal_buttons), (True, self.vertical_buttons)):
            for index, button in enumerate(buttons):
                button.setVisible(mode == vertical)
                button.setChecked(mode == vertical and index == alignment)


class EmphasisToolButton(QToolButton):
    """Toggle emphasis and select its CSS-compatible mark and position."""

    emphasis_changed = Signal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._selected_style = 'filled dot'
        self._position = DEFAULT_EMPHASIS_POSITION
        self.setObjectName('FontEmphasisToolButton')
        self.setCheckable(True)
        self.setToolTip(self.tr('Emphasis Marks'))
        popup_modes = getattr(QToolButton, 'ToolButtonPopupMode', QToolButton)
        self.setPopupMode(popup_modes.MenuButtonPopup)

        menu = QMenu(self)
        menu.setObjectName('FontEmphasisMenu')
        section_font = menu.font()
        section_font.setBold(True)
        marks_header = menu.addAction(self.tr('Marks'))
        marks_header.setEnabled(False)
        marks_header.setFont(section_font)
        self._style_group = QActionGroup(self)
        self._style_group.setExclusive(True)
        self._style_actions = {}
        style_labels = (
            self.tr('Filled Dot'),
            self.tr('Open Dot'),
            self.tr('Filled Circle'),
            self.tr('Open Circle'),
            self.tr('Filled Double Circle'),
            self.tr('Open Double Circle'),
            self.tr('Filled Triangle'),
            self.tr('Open Triangle'),
            self.tr('Filled Sesame'),
            self.tr('Open Sesame'),
        )
        for label, style in zip(style_labels, EMPHASIS_STYLES[1:]):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setData(style)
            self._style_group.addAction(action)
            self._style_actions[style] = action
        self._style_group.triggered.connect(self._on_style_selected)

        position_header = menu.addAction(self.tr('Position'))
        position_header.setEnabled(False)
        position_header.setFont(section_font)
        self._position_group = QActionGroup(self)
        self._position_group.setExclusive(True)
        self._position_actions = {}
        position_labels = (
            self.tr('Over / Right'),
            self.tr('Under / Right'),
            self.tr('Over / Left'),
            self.tr('Under / Left'),
        )
        for label, position in zip(position_labels, EMPHASIS_POSITIONS):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setData(position)
            self._position_group.addAction(action)
            self._position_actions[position] = action

        self._position_group.triggered.connect(self._on_position_selected)
        menu.aboutToShow.connect(self._update_menu_icons)
        self.setMenu(menu)
        self._update_menu_icons()
        self._style_actions[self._selected_style].setChecked(True)
        self._position_actions[self._position].setChecked(True)
        self.clicked.connect(self._on_toggled)

    def values(self) -> tuple[str, str]:
        style = self._selected_style if self.isChecked() else 'none'
        return style, self._position

    def _update_menu_icons(self) -> None:
        icon_size = 24
        ratio = max(1.0, self.devicePixelRatioF())
        font = self.font()
        font.setPixelSize(20)
        color = self.palette().text().color()
        icon_key = (ratio, font.toString(), color.rgba())
        if icon_key == getattr(self, '_menu_icon_key', None):
            return
        self._menu_icon_key = icon_key
        for style, action in self._style_actions.items():
            pixmap = QPixmap(
                round(icon_size * ratio), round(icon_size * ratio)
            )
            pixmap.setDevicePixelRatio(ratio)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(
                0, 0, icon_size, icon_size,
                Qt.AlignmentFlag.AlignCenter,
                EMPHASIS_GLYPHS[style],
            )
            painter.end()
            action.setIcon(QIcon(pixmap))

    def set_values(self, style: str, position: str) -> None:
        enabled = style in self._style_actions
        if enabled:
            self._selected_style = style
            self._style_actions[style].setChecked(True)
        if position in self._position_actions:
            self._position = position
            self._position_actions[position].setChecked(True)
        with QSignalBlocker(self):
            self.setChecked(enabled)
        self.update()

    def _on_toggled(self, _checked: bool) -> None:
        self.emphasis_changed.emit(*self.values())

    def _on_style_selected(self, action) -> None:
        self._selected_style = str(action.data())
        self.setChecked(True)
        self.update()
        self.emphasis_changed.emit(*self.values())

    def _on_position_selected(self, action) -> None:
        self._position = str(action.data())
        if self.isChecked():
            self.emphasis_changed.emit(*self.values())

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        arrow_width = 11
        icon_width = max(1, self.width() - arrow_width)
        icon_rect = self.rect()
        icon_rect.setWidth(icon_width)
        if self.isChecked() and self.isEnabled():
            painter.fillRect(
                icon_rect.adjusted(2, 2, -2, -2), QColor(30, 147, 229)
            )
        if self.isEnabled() and (self.isChecked() or self.underMouse()):
            painter.setPen(QPen(QColor(30, 147, 229), 2))
            painter.drawRect(icon_rect.adjusted(1, 1, -1, -1))
        color = (
            QColor('white')
            if self.isChecked() and self.isEnabled()
            else self.palette().text().color()
        )
        if not self.isEnabled():
            color.setAlpha(110)
        painter.setPen(color)

        glyph_font = self.font()
        glyph_font.setPixelSize(16)
        mark_font = self.font()
        mark_font.setPixelSize(12)
        painter.setFont(mark_font)
        mark = EMPHASIS_GLYPHS[self._selected_style]
        mark_bounds = painter.fontMetrics().tightBoundingRect(mark)
        mark_x = round((icon_width - mark_bounds.width()) / 2 - mark_bounds.left())
        mark_y = self.height() - 3 - mark_bounds.bottom()
        painter.drawText(mark_x, mark_y, mark)

        glyph = 'あ'
        glyph_bottom = mark_y + mark_bounds.top() - 1
        painter.setFont(glyph_font)
        glyph_bounds = painter.fontMetrics().tightBoundingRect(glyph)
        available_height = max(1, glyph_bottom - 1)
        if glyph_bounds.height() > 0:
            fitted_size = round(
                glyph_font.pixelSize()
                * available_height
                / glyph_bounds.height()
            )
            glyph_font.setPixelSize(min(19, max(16, fitted_size)))
            painter.setFont(glyph_font)
            glyph_bounds = painter.fontMetrics().tightBoundingRect(glyph)
        glyph_x = round(
            (icon_width - glyph_bounds.width()) / 2 - glyph_bounds.left()
        )
        glyph_y = glyph_bottom - glyph_bounds.bottom()
        painter.drawText(glyph_x, glyph_y, glyph)

        separator = QColor(color)
        separator.setAlpha(90)
        painter.setPen(QPen(separator, 1))
        painter.drawLine(icon_width, 3, icon_width, self.height() - 4)
        painter.setPen(QPen(color, 1.2))
        arrow_x = self.width() - arrow_width // 2
        arrow_y = self.height() // 2
        painter.drawLine(arrow_x - 3, arrow_y - 1, arrow_x, arrow_y + 2)
        painter.drawLine(arrow_x, arrow_y + 2, arrow_x + 3, arrow_y - 1)


class FormatGroupBtn(QFrame):
    param_changed = Signal(str, bool)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.italicBtn = QFontChecker(self)
        self.italicBtn.setObjectName("FontItalicChecker")
        self.italicBtn.clicked.connect(self.setItalic)
        self.underlineBtn = QFontChecker(self)
        self.underlineBtn.setObjectName("FontUnderlineChecker")
        self.underlineBtn.clicked.connect(self.setUnderline)
        self.emphasisBtn = EmphasisToolButton(self)
        hlayout = QHBoxLayout(self)
        hlayout.addWidget(self.italicBtn)
        hlayout.addWidget(self.underlineBtn)
        hlayout.addWidget(self.emphasisBtn)
        hlayout.setSpacing(0)
        hlayout.setContentsMargins(8, 8, 8, 8)

    def setItalic(self) -> None:
        self.param_changed.emit('italic', self.italicBtn.isChecked())

    def setUnderline(self) -> None:
        self.param_changed.emit('underline', self.underlineBtn.isChecked())
    

class FontSizeComboBox(SizeComboBox):
    """Commit typed sizes once; other size combo boxes retain live editing."""

    def __init__(self, parent: QWidget) -> None:
        self._dirty = False
        self._committed_text = ''
        super().__init__([1, 1000], 'font_size', parent)
        # Presets and projected sizes use decimal points in every UI language.
        locale = QLocale.c()
        locale.setNumberOptions(QLocale.NumberOption.RejectGroupSeparator)
        self.validator().setLocale(locale)
        self.lineEdit().editingFinished.connect(self.finish_edit)

    def on_text_changed(self) -> None:
        if self.hasFocus():
            # Re-entering the displayed size can unify a mixed-size selection.
            self._dirty = True

    def set_committed_text(self, text: str) -> None:
        with QSignalBlocker(self):
            self.setCurrentText(text)
        self._committed_text = text
        self._dirty = False

    def focusInEvent(self, event: QFocusEvent) -> None:
        if event.reason() != Qt.FocusReason.PopupFocusReason:
            self._committed_text = self.currentText()
            self._dirty = False
        super().focusInEvent(event)

    def finish_edit(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        if not self.lineEdit().hasAcceptableInput():
            with QSignalBlocker(self):
                self.setCurrentText(self._committed_text)
            return
        self._committed_text = self.currentText()
        self.param_changed.emit(self.param_name, self.value())

    def focusOutEvent(self, event: QFocusEvent) -> None:
        self.finish_edit()
        super().focusOutEvent(event)

    def on_current_index_changed(self) -> None:
        self._dirty = self._dirty or self.currentText() != self._committed_text
        self.finish_edit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self._dirty:
            with QSignalBlocker(self):
                self.setCurrentText(self._committed_text)
            self._dirty = False
            event.accept()
            return
        super().keyPressEvent(event)


class FormattingDragLabel(SizeControlLabel):
    drag_started = Signal()
    drag_canceled = Signal()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_started.emit()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        changed = self._drag_changed
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and not changed:
            self.btn_released.emit()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.cancel_drag()
        event.accept()

    def cancel_drag(self) -> None:
        self.mouse_pressed = False
        self._drag_changed = False
        self.drag_canceled.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.cancel_drag()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        self.cancel_drag()
        super().focusOutEvent(event)

    def hideEvent(self, event: QHideEvent) -> None:
        self.cancel_drag()
        super().hideEvent(event)


class FontSizeBox(QFrame):
    param_changed = Signal(str, float)
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.upBtn = IncrementalBtn(self)
        self.upBtn.setObjectName("FsizeIncrementUp")
        self.downBtn = IncrementalBtn(self)
        self.downBtn.setObjectName("FsizeIncrementDown")
        self.upBtn.clicked.connect(self.onUpBtnClicked)
        self.downBtn.clicked.connect(self.onDownBtnClicked)
        self.drag_label = FormattingDragLabel(self, transparent_bg=False)
        self.drag_label.setObjectName('fontSizeDragLabel')
        self.drag_label.setFixedSize(24, 24)
        # Keep existing translation catalogs after sharing the drag label.
        self.drag_label.setToolTip(QApplication.translate('FontSizeDragLabel', 'Drag to resize text'))
        self.drag_label.setAccessibleName(QApplication.translate('FontSizeDragLabel', 'Resize text'))
        self.fcombobox = FontSizeComboBox(self)
        self.fcombobox.setObjectName("FontFormatSizeBox")
        self.fcombobox.addItems([
            "5", "5.5", "6.5", "7.5", "8", "9", "10", "10.5",
            "11", "12", "14", "16", "18", "20", '22', "26", "28",
            "36", "48", "56", "72", "93", "123", "163"
        ])
        self.fcombobox.param_changed.connect(self.param_changed)

        hlayout = QHBoxLayout(self)
        vlayout = QVBoxLayout()
        vlayout.addWidget(self.upBtn)
        vlayout.addWidget(self.downBtn)
        vlayout.setContentsMargins(0, 0, 0, 0)
        vlayout.setSpacing(0)
        hlayout.addWidget(self.drag_label)
        hlayout.addWidget(self.fcombobox)
        hlayout.addLayout(vlayout)
        hlayout.setSpacing(3)
        hlayout.setContentsMargins(0, 0, 0, 0)

    def getFontSize(self) -> str:
        return self.fcombobox.currentText()

    def _change_font_size(self, ratio: float) -> None:
        self.fcombobox.finish_edit()
        size_text = self.getFontSize()
        multi_size = size_text.endswith('+')
        size = float(size_text[:-1] if multi_size else size_text)
        new_size = int(round(size * ratio))
        if new_size == size:
            new_size += 1 if ratio > 1 else -1
        new_size = min(1000, max(1, new_size))
        if new_size == size:
            return

        display_text = f'{new_size}+' if multi_size else str(new_size)
        self.fcombobox.set_committed_text(display_text)
        # The arrows are part of the editable size control. Keep focus on that
        # control so effects and the live text use the same unfocused layout.
        self.fcombobox.setFocus()
        self.param_changed.emit(
            'rel_font_size' if multi_size else 'font_size',
            ratio if multi_size else new_size,
        )

    def onUpBtnClicked(self) -> None:
        self._change_font_size(1.25)

    def onDownBtnClicked(self) -> None:
        self._change_font_size(0.75)
    

class FontWeightComboBox(QComboBox):
    param_changed = Signal(str, object, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._labels = {
            FontWeight.Thin: self.tr('Thin'),
            FontWeight.ExtraLight: self.tr('Extra Light'),
            FontWeight.Light: self.tr('Light'),
            FontWeight.Normal: self.tr('Normal'),
            FontWeight.Medium: self.tr('Medium'),
            FontWeight.DemiBold: self.tr('Demi Bold'),
            FontWeight.Bold: self.tr('Bold'),
            FontWeight.ExtraBold: self.tr('Extra Bold'),
            FontWeight.Black: self.tr('Black'),
        }
        self._options: list[tuple[FontWeight, str, str]] = []
        self.activated.connect(self._on_activated)
        self.update_weights((), FontWeight.Normal)

    def _on_activated(self, index: int) -> None:
        weight, _, family = self._options[index]
        self.param_changed.emit('font_weight', weight, family)

    def weight(self) -> FontWeight:
        return coerce_font_weight(int(self.currentData()))

    def update_weights(
        self,
        weights: Iterable[int],
        selected_weight: FontWeight,
        *,
        faces: Iterable[FontFace] = (),
        selected_family: str = '',
    ) -> None:
        """Show detected weights while preserving safe editing choices."""
        selected_weight = coerce_font_weight(int(selected_weight))
        available = {
            coerce_font_weight(int(weight)) for weight in weights
        }
        if available:
            available.update((FontWeight.Bold, selected_weight))
        else:
            # Missing metadata must not make an existing font unusable.
            available.update(FontWeight)
        # A numeric weight alone cannot select two distinct faces such as
        # Heavy and Ultra. Keep the concrete family on those choices only.
        by_weight: dict[int, list[FontFace]] = {}
        selected_key = normalize_key(selected_family or '')
        active_face = None
        for face in faces:
            by_weight.setdefault(face.weight, []).append(face)
            if face.weight == selected_weight and any(
                normalize_key(alias) == selected_key for alias in face.aliases
            ):
                active_face = face
        options = []
        selected = 0
        for weight in FontWeight:
            if weight not in available:
                continue
            if weight == selected_weight:
                selected = len(options)
            variants = by_weight.get(weight, ())
            if len(variants) < 2:
                options.append((weight, self._labels[weight], ''))
                continue
            # Older projects can specify just the combined family and weight.
            # Don't claim a particular named face until the user selects one.
            if weight == selected_weight and active_face is None:
                options.append((weight, self._labels[weight], selected_family))
            for face in variants:
                if face is active_face:
                    selected = len(options)
                options.append((weight, face.style_name, face.storage_family))
        if options == self._options and self.currentIndex() == selected:
            return
        with QSignalBlocker(self):
            if options != self._options:
                self._options = options
                self.clear()
                for weight, label, _ in options:
                    self.addItem(label, int(weight))
            self.setCurrentIndex(selected)


class FontFamilyCompletionDelegate(QStyledItemDelegate):
    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        # Qt's list view uses the last row to calculate a shared row height.
        # Use that same height so the popup has enough room for its rows.
        if index.isValid():
            model = index.model()
            index = model.index(model.rowCount() - 1, index.column())
        return super().sizeHint(option, index)


class FontFamilyModel(QAbstractListModel):
    """Search names without calling from Qt into Python for every font.

    _entries holds all fonts; _rows holds the positions of the search results.
    Search names and row lookups are rebuilt when the font list is refreshed.
    Names in the user's language and preview fonts are loaded only when needed.

    >>> model = FontFamilyModel()
    >>> model.set_entries([FontEntry('A', 'Display A', 'A', 'custom')], QFont())
    >>> model.set_query('play')
    >>> model.index(0, 0).data(Qt.ItemDataRole.UserRole).canonical_family
    'A'
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._entries: list[FontEntry] = []
        self._rows: list[int] = []
        self._search_names: list[str] = []
        self.entry_rows: dict[int, int] = {}
        self._name_rows: dict[str, int] = {}
        self._preview_font = QFont()
        self._preview_fonts: dict[int, QFont] = {}
        self.query = ''
        self._labels_changed = False

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def data(
        self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole,
    ) -> object:
        if not index.isValid() or not 0 <= index.row() < len(self._rows):
            return None
        row = self._rows[index.row()]
        entry = self._entries[row]
        if role == Qt.ItemDataRole.UserRole:
            return entry
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            registry = getattr(shared, 'FONT_REGISTRY', None)
            # Looking up text must stay cheap. Read names from a font only
            # when Qt needs to display it.
            label = registry.display_family(
                entry, resolve=(role == Qt.ItemDataRole.DisplayRole),
            ) if registry is not None else entry.display_family
            folded = label.casefold()
            if not entry.is_system_weight_group and folded != self._search_names[row]:
                self._search_names[row] = folded
                # Changing the list while Qt is painting it is unsafe.
                # Recheck all names on the next search instead.
                self._labels_changed = bool(self.query)
            return label
        if role == Qt.ItemDataRole.FontRole:
            # Qt asks for the same font to measure and draw a row. Reuse it.
            font = self._preview_fonts.get(row)
            if font is None:
                font = qfont_with_family(self._preview_font, entry.qt_family)
                if len(entry.weights) == 1:
                    font.setWeight(
                        font_weight_to_qt(coerce_font_weight(int(entry.weights[0])))
                    )
                self._preview_fonts[row] = font
            return font
        return None

    def set_entries(self, entries: Iterable[FontEntry], font: QFont) -> None:
        self.beginResetModel()
        self._entries = list(entries)
        self._rows = list(range(len(self._entries)))
        registry = getattr(shared, 'FONT_REGISTRY', None)
        self._search_names = []
        self.entry_rows = {}
        self._name_rows = {}
        # Reserve saved names before indexing potentially overlapping labels.
        for row, entry in enumerate(self._entries):
            label = registry.display_family(entry, resolve=False) if registry else entry.display_family
            if entry.is_system_weight_group:
                label = '\n'.join([label, *entry.aliases])
            self._search_names.append(label.casefold())
            self.entry_rows.setdefault(id(entry), row)
            self._name_rows.setdefault(entry.canonical_family, row)
        for row, entry in enumerate(self._entries):
            for name in (entry.display_family, entry.qt_family, *entry.aliases):
                self._name_rows.setdefault(name, row)
        self._preview_font = QFont(font)
        if font.pointSizeF() > 0:
            self._preview_font.setPointSizeF(font.pointSizeF() + 4)
        elif font.pixelSize() > 0:
            self._preview_font.setPixelSize(font.pixelSize() + 5)
        # A refresh can change font files, row order, or preview size.
        # Rebuild previews when they are next requested.
        self._preview_fonts.clear()
        self.query = ''
        self._labels_changed = False
        self.endResetModel()

    def set_query(self, text: str) -> None:
        query = text.casefold()
        if query == self.query and not self._labels_changed:
            return
        # If the new query contains the old one ("Sans" -> "Noto Sans"),
        # its matches must already be in the previous results. Otherwise,
        # or if a displayed name changed, search the full list again.
        candidates = (
            self._rows if not self._labels_changed and self.query in query
            else range(len(self._entries))
        )
        names = self._search_names
        rows = (
            [row for row in candidates if query in names[row]]
            if query else list(range(len(self._entries)))
        )
        self.query = query
        self._labels_changed = False
        if rows != self._rows:
            self.beginResetModel()
            self._rows = rows
            self.endResetModel()

    def family_row(self, family: str) -> int:
        """Restore a canonical family first, or the first matching alias."""
        missing = len(self._entries)
        named = self._name_rows.get(family, missing)
        if named < missing and self._entries[named].canonical_family == family:
            return named
        registry = getattr(shared, 'FONT_REGISTRY', None)
        entry = registry.picker_entry_for_family(family) if registry else None
        row = min(named, self.entry_rows.get(id(entry), missing))
        return row if row < missing else -1


class FontFamilyCompleter(QCompleter):
    def splitPath(self, path: str) -> list[str]:
        # The model has already filtered the list. An empty prefix tells Qt
        # to use those results without searching again. Qt's "unfiltered"
        # mode still searches for a row to highlight, so it cannot skip that work.
        return ['']


class FontFamilyComboBox(QComboBox):
    param_changed = Signal(str, object)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Set the compact style before Qt calculates the selector's width.
        self.setObjectName('FontFamilyBox')
        self._family_model = FontFamilyModel(self)
        self.setModel(self._family_model)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setEditable(True)
        self.view().setUniformItemSizes(True)
        self.activated.connect(self.apply_fontfamily)
        self.lineedit = lineedit = QLineEdit(parent=self)
        self.setLineEdit(lineedit)
        # Let Qt finish selecting a list item before we try to accept typed text.
        lineedit.editingFinished.connect(self.finish_fontfamily_edit)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        lineedit.textEdited.connect(self.on_fontfamily_edited)
        completer = FontFamilyCompleter(self._family_model, self)
        self.setCompleter(completer)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        popup = self._completion_popup = completer.popup()
        popup.installEventFilter(self)
        lineedit.installEventFilter(self)
        # With no completions, Qt sends keyboard shortcuts to the combo itself.
        self.installEventFilter(self)
        # The theme is set on MainWindow. Make this popup a child of the
        # selector so it uses the same colors.
        popup.setParent(self, popup.windowFlags())
        # Refresh the style Qt cached before the popup had a parent.
        # This empty rule keeps colors inherited, including after theme changes.
        popup.setStyleSheet('QAbstractItemView {}')
        self._completion_delegate = FontFamilyCompletionDelegate(popup)
        popup.setItemDelegate(self._completion_delegate)
        popup.setMouseTracking(True)
        # Measuring every row would open fonts that the user has not seen yet.
        popup.setUniformItemSizes(True)
        self._last_valid_family = ''

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        popup = getattr(self, '_completion_popup', None)
        if (
            popup is not None
            and (watched is popup or watched is self.lineedit or watched is self)
            and isinstance(event, QKeyEvent)
        ):
            if (
                event.key() == Qt.Key.Key_Escape
                and (popup.isVisible() or self.lineedit.isModified())
                and not self.view().isVisible()
            ):
                # MainWindow also binds Escape. Claim it before Qt dispatches
                # that shortcut, then discard the draft on the actual keypress.
                if event.type() == QEvent.Type.ShortcutOverride:
                    event.accept()
                    return True
                if event.type() == QEvent.Type.KeyPress:
                    with QSignalBlocker(self):
                        self.set_current_family(self._last_valid_family)
                    return True
            elif (
                event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and event.type() == QEvent.Type.KeyPress
                and not self.view().isVisible()
                and not (popup.isVisible() and popup.currentIndex().isValid())
            ):
                # Enter explicitly applies the displayed family to mixed text,
                # even when the user has not edited the name or opened a popup.
                popup.hide()
                self.apply_fontfamily(self.currentIndex())
                return True
        return super().eventFilter(watched, event)

    def finish_fontfamily_edit(self) -> None:
        # Highlighting a completion clears QLineEdit's modified flag. The
        # query still identifies a draft, even if Tab moves focus before Qt
        # hides the popup. Enter keeps focus and is handled by activation.
        if (
            (self._family_model.query or self.lineedit.isModified())
            and not self.view().isVisible()
            and not (self._completion_popup.isVisible() and self.hasFocus())
        ):
            highlight = self._completion_popup.currentIndex()
            if highlight.isValid() and not self.lineedit.isModified():
                # Two rows can share a label. Use the row Qt highlighted.
                source = highlight.model().mapToSource(highlight)
                self.setCurrentIndex(source.row())
            self.apply_fontfamily()

    def apply_fontfamily(self, selected_index: int | None = None) -> None:
        ffamily = self.current_storage_family()
        if ffamily:
            # Choosing the same font again can update text with mixed fonts.
            # Do not repeat that change when editingFinished fires afterwards.
            changed = selected_index is not None or ffamily != self._last_valid_family
            self._last_valid_family = ffamily
            if self._family_model.query:
                with QSignalBlocker(self):
                    self.set_current_family(ffamily)
            if changed:
                self.param_changed.emit('font_family', ffamily)
        else:
            with QSignalBlocker(self):
                self.set_current_family(self._last_valid_family)

    def on_fontfamily_edited(self, text: str) -> None:
        cursor_position = self.lineedit.cursorPosition()
        # Qt may replace the editor text when filtering changes its current row.
        # Keep the user's search text and cursor, without applying a font.
        with QSignalBlocker(self):
            self._family_model.set_query(text)
            if self.currentText() != text:
                self.setEditText(text)
            self.lineedit.setCursorPosition(cursor_position)
            self.lineedit.setModified(True)

    def update_font_entries(self, entries: Iterable[FontEntry]) -> None:
        """Show display names while keeping the font names used in saved projects."""
        # A search is still a draft even if it spells a valid font name.
        # Refresh must restore the last accepted font, not accept the draft.
        current_family = self._last_valid_family
        with QSignalBlocker(self):
            self._family_model.set_entries(entries, self.view().font())
            self.set_current_family(current_family)

    def set_current_family(self, family: str) -> None:
        with QSignalBlocker(self):
            self._completion_popup.hide()
            self.hidePopup()
            self._family_model.set_query('')
        self._last_valid_family = family or ''
        if not family:
            self.setCurrentText('')
            return
        index = self._family_model.family_row(family)
        if index >= 0:
            # An editable combo's itemText() uses EditRole, which can still
            # hold the raw Qt family until the row is displayed.
            label = self.itemData(index, Qt.ItemDataRole.DisplayRole)
            self.setCurrentIndex(index)
            self.lineEdit().setText(label)
            return
        # Keep the saved name visible even if the font is missing or excluded.
        self.setCurrentIndex(-1)
        self.setEditText(family)

    def current_entry(self) -> FontEntry | None:
        index = self.currentIndex()
        entry = self.itemData(index)
        if (
            isinstance(entry, FontEntry)
            and self.currentText().strip().casefold()
            != self.itemText(index).strip().casefold()
        ):
            return None
        return entry if isinstance(entry, FontEntry) else None

    def entry_for_family(self, family: str) -> FontEntry | None:
        registry = getattr(shared, 'FONT_REGISTRY', None)
        if registry is None or not family:
            return None
        entry = registry.picker_entry_for_family(family)
        # Some fonts share one row with other weights of the same family.
        # If that row is hidden, keep the original font's available weights.
        if entry is not None and id(entry) not in self._family_model.entry_rows:
            return registry.entries_by_key.get(normalize_key(family))
        return entry

    def current_storage_family(self, weight: int | None = None) -> str:
        entry = self.current_entry()
        if weight is None:
            weight = getattr(C.active_format, 'font_weight', None)
            # Reapplying a grouped family must retain the selected named face.
            if (entry is not None and entry.is_system_weight_group
                    and self._last_valid_family in entry.aliases):
                return self._last_valid_family
        if entry is not None:
            return entry.storage_family_for_weight(weight)
        family = self.currentText().strip()
        # An explicitly typed family identifies the original face, even if
        # the list presents it as one of several weights on a shared row.
        registry = getattr(shared, 'FONT_REGISTRY', None)
        entry = registry.entries_by_key.get(normalize_key(family)) if registry else None
        if entry is not None:
            return entry.storage_family_for_weight(weight)
        if (
            family
            and self._last_valid_family
            and family.casefold() == self._last_valid_family.casefold()
        ):
            return self._last_valid_family
        return ''


class FontFormatPanel(Widget):
    reload_fonts_requested = Signal()
    
    textblk_item: TextBlkItem = None
    text_cursor: QTextCursor = None
    global_format: FontFormat = None
    restoring_textblk: bool = False

    def __init__(self, app: QApplication, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.app = app

        self.vlayout = QVBoxLayout(self)
        self.vlayout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.familybox = FontFamilyComboBox(parent=self)
        self.familybox.setContentsMargins(0, 0, 0, 0)
        self.familybox.setToolTip(self.tr("Font Family"))
        self.familybox.param_changed.connect(self.on_font_family_changed)
        self.familybox.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.reloadFontsButton = None
        if runtime_font_refresh_supported():
            self.reloadFontsButton = RefreshButton(self)
            self.reloadFontsButton.setAccessibleName(self.tr('Reload fonts'))
            self.reloadFontsButton.setToolTip(self.tr('Reload system fonts and fonts folder'))
            self.reloadFontsButton.clicked.connect(self.reload_fonts_requested)

        self.fontWeightBox = FontWeightComboBox(self)
        self.fontWeightBox.setObjectName('FontWeightBox')
        self.fontWeightBox.setToolTip(self.tr('Font Weight'))
        self.fontWeightBox.param_changed.connect(
            self.on_font_weight_changed
        )

        self.fontsizebox = FontSizeBox(self)
        self.fontsizebox.setToolTip(self.tr("Font Size"))
        self.fontsizebox.setObjectName("FontSizeBox")
        self.fontsizebox.fcombobox.setToolTip(self.tr("Change font size"))
        self.fontsizebox.param_changed.connect(self.on_param_changed)
        
        self.lineSpacingLabel = FormattingDragLabel(self, direction=1, transparent_bg=False)
        self.lineSpacingLabel.setObjectName("lineSpacingLabel")

        self.lineSpacingBox = SizeComboBox([0, 100], 'line_spacing', self)
        self.lineSpacingBox.setObjectName("FontFormatSizeBox")
        self.lineSpacingBox.addItems(["1.0", "1.1", "1.2"])
        self.lineSpacingBox.setToolTip(self.tr("Change line spacing"))
        self.lineSpacingBox.param_changed.connect(self.on_param_changed)
        self.line_spacing_drag = SpacingDragSession(
            self, self.lineSpacingLabel, 'line_spacing', self.lineSpacingBox
        )

        linesp_hlayout = QHBoxLayout()
        linesp_hlayout.addWidget(self.lineSpacingLabel)
        linesp_hlayout.addWidget(self.lineSpacingBox)
        linesp_hlayout.setSpacing(7)
        
        self.colorPicker = ColorPickerLabel(self, param_name='frgb')
        self.colorPicker.setObjectName('FontFormatColorPicker')
        self.colorPicker.setToolTip(self.tr("Change font color"))
        self.colorPicker.changingColor.connect(self.changingColor)
        self.colorPicker.colorChanged.connect(self.onColorLabelChanged)
        self.colorPicker.apply_color.connect(self.on_apply_color)

        self.alignBtnGroup = AlignmentBtnGroup(self)
        self.alignBtnGroup.param_changed.connect(self.on_param_changed)

        self.formatBtnGroup = FormatGroupBtn(self)
        self.formatBtnGroup.param_changed.connect(self.on_param_changed)

        self.verticalChecker = QFontChecker(self)
        self.verticalChecker.setObjectName("FontVerticalChecker")
        self.verticalChecker.clicked.connect(self.on_vertical_changed)

        self.bubbleShapeChecker = QFontChecker(self)
        self.bubbleShapeChecker.setObjectName('FontBubbleShapeChecker')
        self.bubbleShapeChecker.setAccessibleName(self.tr('Bubble constraint'))
        self.bubbleShapeChecker.setToolTip(self.tr(
            'Use and edit the bubble constraint. Turn off for rectangular wrapping.\n'
            'Drag anchors and handles; double-click the curve to add an anchor.'))
        self.bubbleShapeChecker.setEnabled(False)
        self.bubbleShapeChecker.clicked.connect(self.on_bubble_shape_changed)

        self._tate_chu_yoko_tooltip = self.tr(
            'Combine the selected text into one upright vertical cell'
        )
        self.tateChuYokoChecker = QFontChecker(self)
        self.tateChuYokoChecker.setObjectName("FontTateChuYokoChecker")
        self.tateChuYokoChecker.setToolTip(self._tate_chu_yoko_tooltip)
        self.tateChuYokoChecker.clicked.connect(
            self.on_tate_chu_yoko_changed
        )
        self.romanAlignmentChecker = QFontChecker(self)
        self.romanAlignmentChecker.setObjectName(
            'FontRomanAlignmentChecker'
        )
        self.romanAlignmentChecker.setToolTip(
            self.tr('Standard Vertical Roman Alignment')
        )
        self.romanAlignmentChecker.clicked.connect(
            lambda checked: self.on_param_changed(
                'standard_vertical_roman_alignment', checked
            )
        )

        self.letterSpacingBox = SizeComboBox([0, 10], "letter_spacing", self)
        self.letterSpacingBox.setObjectName("FontFormatSizeBox")
        self.letterSpacingBox.addItems(["0.0"])
        self.letterSpacingBox.setToolTip(self.tr("Change letter spacing"))
        self.letterSpacingBox.setMinimumWidth(int(self.letterSpacingBox.height() * 2.5))
        self.letterSpacingBox.param_changed.connect(self.on_param_changed)

        self.letterSpacingLabel = FormattingDragLabel(self, direction=0, transparent_bg=False)
        self.letterSpacingLabel.setObjectName("letterSpacingLabel")
        self.letter_spacing_drag = SpacingDragSession(
            self, self.letterSpacingLabel, 'letter_spacing', self.letterSpacingBox
        )

        lettersp_hlayout = QHBoxLayout()
        lettersp_hlayout.addWidget(self.letterSpacingLabel)
        lettersp_hlayout.addWidget(self.letterSpacingBox)
        lettersp_hlayout.setSpacing(7)

        self.global_fontfmt_str = self.tr("Global Font Format")
        self.textstyle_panel = TextStylePresetPanel(
            self.global_fontfmt_str,
            config_name='show_text_style_preset',
            config_expand_name='expand_tstyle_panel'
        )
        self.textstyle_panel.active_text_style_label_changed.connect(self.on_active_textstyle_label_changed)
        self.textstyle_panel.active_stylename_edited.connect(self.on_active_stylename_edited)

        self.textadvancedfmt_panel = TextAdvancedFormatPanel(
            self.tr('Advanced Text Format'),
            config_name='text_advanced_format_panel',
            config_expand_name='expand_tadvanced_panel',
            on_format_changed=self.on_param_changed
        )
        self.formatBtnGroup.emphasisBtn.emphasis_changed.connect(
            self.on_emphasis_changed
        )
        self.textadvancedfmt_panel.ruby_apply_requested.connect(
            self.on_ruby_apply_requested
        )
        self.textadvancedfmt_panel.ligature_axis_changed.connect(
            self.on_ligature_axis_changed
        )
        self.textadvancedfmt_panel.ruby_remove_requested.connect(
            self.on_ruby_remove_requested
        )
        self.texteffect_panel = TextEffectPanel(
            self.tr('Text Effect'),
            config_name='show_text_effect_panel',
            config_expand_name='expand_teffect_panel',
        )
        self.texteffect_panel.color_dialog_active_changed.connect(
            self._on_effect_color_dialog_active_changed
        )
        self.texttransform_panel = TextTransformPanel(
            self.tr('Text Transform'),
            config_name='text_transform_panel',
            config_expand_name='expand_ttransform_panel',
        )
        self.text_transform_session = TextTransformEditSession(
            self,
            self.texttransform_panel,
        )
        self.text_effect_session = TextEffectEditSession(
            self, self.texteffect_panel
        )
        self.font_size_session = FontSizeEditSession(self)
        self.text_move_session = getattr(SW.canvas, 'text_move_session', None)
        self.alpha_mask_session = getattr(
            SW.canvas, 'alpha_mask_edit_session', None
        )
        if self.alpha_mask_session is not None:
            self.alpha_mask_session.bind_controls(self.texteffect_panel)
        self.foldTextBtn = CheckableLabel(self.tr("Unfold"), self.tr("Fold"), False)
        self.sourceBtn = TextCheckerLabel(self.tr("Source"))
        self.transBtn = TextCheckerLabel(self.tr("Translation"))
        for label in (self.foldTextBtn, self.sourceBtn, self.transBtn):
            label.setObjectName("FontFormatActionLabel")

        FONTFORMAT_SPACING = 5

        vl0 = QVBoxLayout()
        vl0.addWidget(self.textstyle_panel.view_widget)
        vl0.addWidget(self.textadvancedfmt_panel.view_widget)
        vl0.addWidget(self.texteffect_panel.view_widget)
        vl0.addWidget(self.texttransform_panel.view_widget)
        vl0.setSpacing(0)
        vl0.setContentsMargins(0, 0, 0, 0)
        hl1 = QHBoxLayout()
        font_selector_layout = QHBoxLayout()
        font_selector_layout.addWidget(self.colorPicker)
        font_selector_layout.addWidget(self.familybox, 1)
        if self.reloadFontsButton is not None:
            font_selector_layout.addWidget(self.reloadFontsButton)
        font_selector_layout.setSpacing(4)
        font_selector_layout.setContentsMargins(0, 0, 0, 0)
        hl1.addLayout(font_selector_layout, 1)
        hl1.addWidget(self.fontWeightBox)
        hl1.setSpacing(7)
        hl1.setContentsMargins(0, 11, 0, 0)
        hl2 = QHBoxLayout()
        hl2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hl2.addWidget(self.alignBtnGroup)
        hl2.addWidget(self.formatBtnGroup)
        vertical_layout = QHBoxLayout()
        vertical_layout.addWidget(self.verticalChecker)
        vertical_layout.addWidget(self.tateChuYokoChecker)
        vertical_layout.addWidget(self.romanAlignmentChecker)
        vertical_layout.setSpacing(0)
        vertical_layout.setContentsMargins(0, 0, 0, 0)
        hl2.addLayout(vertical_layout)
        hl2.setSpacing(FONTFORMAT_SPACING)
        hl2.setContentsMargins(0, 0, 0, 0)
        hl3 = QHBoxLayout()
        hl3.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hl3.addWidget(self.fontsizebox)
        hl3.addLayout(lettersp_hlayout)
        hl3.addLayout(linesp_hlayout)
        hl3.addWidget(self.bubbleShapeChecker)
        hl3.setContentsMargins(3, FONTFORMAT_SPACING, 3, 0)
        hl3.setSpacing(12)
        hl4 = QHBoxLayout()
        hl4.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hl4.addWidget(self.foldTextBtn)
        hl4.addWidget(self.sourceBtn)
        hl4.addWidget(self.transBtn)
        hl4.setStretch(0, 1)
        hl4.setStretch(1, 1)
        hl4.setStretch(2, 1)
        hl4.setContentsMargins(0, 11, 0, 0)
        hl4.setSpacing(0)

        self.vlayout.addLayout(vl0)
        self.vlayout.addLayout(hl1)
        self.vlayout.addLayout(hl3)
        self.vlayout.addLayout(hl2)
        self.vlayout.addLayout(hl4)
        self.vlayout.setContentsMargins(0, 0, 6, 0)
        self.vlayout.setSpacing(0)

        self.focusOnColorDialog = False
        C.active_format = self.global_format

    def global_mode(self):
        return id(C.active_format) == id(self.global_format)

    def active_text_style_label(self):
        return self.textstyle_panel.active_text_style_label

    def active_text_style_format(self):
        af = self.active_text_style_label()
        if af is not None:
            return af.fontfmt
        else:
            return None

    def on_param_changed(self, param_name: str, value) -> None:
        if param_name in {'alignment', 'vertical_alignment', 'vertical'}:
            self.resolve_text_transform_edits_for_history_change()
        else:
            self.line_spacing_drag.cancel()
            self.letter_spacing_drag.cancel()
        func = handle_ffmt_change.get(param_name)
        func_kwargs = {}
        if param_name in {'font_size', 'rel_font_size'}:
            func_kwargs['clip_size'] = True
        elif param_name == 'font_family':
            entry = self.familybox.current_entry()
            if (entry and entry.is_system_weight_group and entry.is_pseudo_group
                    and value == entry.storage_family_for_weight(C.active_format.font_weight)):
                func_kwargs['weight_group'] = entry
        if self.global_mode():
            func(param_name, value, self.global_format, is_global=True, **func_kwargs)
            self.update_text_style_label()
        else:
            func(param_name, value, C.active_format, is_global=False, blkitems=self.textblk_item, set_focus=True, **func_kwargs)

    def on_vertical_changed(self, checked: bool) -> None:
        self.on_param_changed('vertical', checked)
        # Global defaults also need to switch controls when no item is selected.
        self.sync_alignment_controls()

    def sync_bubble_controls(self) -> None:
        items = self.text_transform_session.items
        self.bubbleShapeChecker.setEnabled(bool(items))
        self.bubbleShapeChecker.setChecked(bool(items) and all(item.blk.bubble_layout for item in items))

    def on_bubble_shape_changed(self, enabled: bool) -> None:
        from ..editing.commands import SetBubbleShapeCommand

        self.resolve_text_transform_edits_for_save()
        items = list(self.text_transform_session.items)
        if not items:
            self.sync_bubble_controls()
            return
        before, after = [], []
        for item in items:
            item.endEdit(keep_focus=False)
            rect = item.absBoundingRect(qrect=True).getRect()
            shape = item.blk.bubble_shape
            before.append((shape, item.blk.bubble_layout, rect))
            if enabled and shape is None:
                shape = BubbleShape.rectangle(rect)
            after.append((shape, enabled, rect))
        canvas = SW.canvas
        if enabled:
            canvas.alpha_mask_edit_session.deactivate()
            self.text_transform_session.select_transform(-1)
        if before != after:
            canvas.push_text_command(SetBubbleShapeCommand(items, before, after))
        primary = canvas.primary_selected_text_item(items)
        canvas.txtblkShapeControl.setBlkItem(primary)
        canvas.txtblkShapeControl.showControls()
        self.sync_bubble_controls()

    def sync_alignment_controls(self, font_format: Optional[FontFormat] = None) -> None:
        if font_format is None:
            font_format = (self.global_format if self.textblk_item is None or self.global_mode()
                           else self.textblk_item.fontformat)
            if font_format is None:
                return
            if C.active_format is not None:
                for name in ('vertical', 'alignment', 'vertical_alignment'):
                    setattr(C.active_format, name, getattr(font_format, name))
        self.verticalChecker.setChecked(font_format.vertical)
        self.alignBtnGroup.setAlignment(
            font_format.vertical_alignment if font_format.vertical else font_format.alignment,
            font_format.vertical,
        )

    def on_font_family_changed(
        self, param_name: str, font_family: str
    ) -> None:
        self.on_param_changed(param_name, font_family)
        self._sync_weight_options(C.active_format)

    def on_font_weight_changed(
        self, param_name: str, weight: FontWeight, family: str = '',
    ) -> None:
        self._apply_font_weight(coerce_font_weight(int(weight)), family)

    def toggle_bold(self) -> None:
        current_weight = FontWeight(C.active_format.font_weight)
        weight = (
            FontWeight.Normal
            if current_weight >= FontWeight.DemiBold
            else FontWeight.Bold
        )
        self._apply_font_weight(weight)

    def _apply_font_weight(self, weight: FontWeight, family: str = '') -> None:
        entry = self.familybox.current_entry()
        storage_family = family or (
            entry.storage_family_for_weight(weight) if entry
            else self.familybox.current_storage_family(weight) or C.active_format.font_family
        )
        family_changed = storage_family != C.active_format.font_family
        # Other fragments can still use a different concrete family when
        # the selection ends on the face the user just chose.
        if family_changed or family or (
            entry and entry.is_system_weight_group and entry.is_pseudo_group
        ):
            is_global = self.global_mode()
            ffmt_change_font_family_and_weight(
                storage_family,
                weight,
                C.active_format,
                is_global=is_global,
                blkitems=self.textblk_item,
                set_focus=not is_global,
            )
            if family_changed:
                self.familybox.set_current_family(storage_family)
            if is_global:
                self.update_text_style_label()
        else:
            self.on_param_changed('font_weight', weight)
        self._sync_weight_options(C.active_format)

    def update_font_entries(self, entries: Iterable[FontEntry]) -> None:
        self.familybox.update_font_entries(entries)
        self._sync_weight_options(C.active_format)

    def _sync_weight_options(self, font_format: FontFormat) -> None:
        weight = coerce_font_weight(int(font_format.font_weight))
        entry = self.familybox.current_entry()
        if entry is None:
            entry = self.familybox.entry_for_family(font_format.font_family)
        weights = entry.weights if entry is not None else ()
        # Ordinary weights already have labels and need no face lookup.
        variants = entry and entry.is_system_weight_group and len(entry.faces) > len(weights)
        self.fontWeightBox.update_weights(
            weights, weight, selected_family=font_format.font_family,
            faces=entry.faces if variants else (),
        )

    def on_emphasis_changed(self, style: str, position: str) -> None:
        if self.textblk_item is not None:
            items = [self.textblk_item]
        else:
            items = SW.canvas.selected_text_items()
        for item in items:
            item.setEmphasis(style, position)
        if items:
            restore_canvas_view_focus()

    def on_ligature_axis_changed(self, axis: str, state: str) -> None:
        if self.global_mode():
            attribute = (
                'oldstyle_nums'
                if axis == OLDSTYLE_NUMS
                else f'ligature_{axis}'
            )
            setattr(self.global_format, attribute, state)
            self.update_text_style_label()
        if self.textblk_item is not None:
            items = [self.textblk_item]
        else:
            items = SW.canvas.selected_text_items()
        for item in items:
            if axis == OLDSTYLE_NUMS:
                item.setOldstyleNums(state)
            else:
                item.setLigatureAxis(axis, state)
        if items:
            restore_canvas_view_focus()

    def on_tate_chu_yoko_changed(self, enabled: bool) -> None:
        if self.textblk_item is not None:
            items = [self.textblk_item]
        else:
            items = SW.canvas.selected_text_items()
        try:
            for item in items:
                item.setTateChuYoko(enabled)
        except RubyValidationError as error:
            if str(error) == 'Tate-chu-yoko cannot overlap Ruby':
                message = self.tr('Tate-chu-yoko cannot overlap Ruby.')
            else:
                message = self.tr(
                    'Unable to apply Tate-chu-yoko to this selection.'
                )
            current = (
                self.textblk_item.tate_chu_yoko_enabled()
                if self.textblk_item is not None else False
            )
            self.set_tate_chu_yoko_enabled(current)
            self.tateChuYokoChecker.setToolTip(message)
            QToolTip.showText(
                self.tateChuYokoChecker.mapToGlobal(
                    self.tateChuYokoChecker.rect().bottomLeft()
                ),
                message,
                self.tateChuYokoChecker,
            )
            return
        self.tateChuYokoChecker.setToolTip(self._tate_chu_yoko_tooltip)
        if items:
            restore_canvas_view_focus()

    def _restore_ruby_edit_focus(self, item: TextBlkItem) -> None:
        if item.isEditing():
            SW.canvas.gv.setFocus()
            item.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            restore_canvas_view_focus()

    def on_ruby_apply_requested(
        self, ruby_type: str, text: str, position: str
    ) -> None:
        item = self.textblk_item
        if item is None:
            self.textadvancedfmt_panel.ruby_group.set_error(
                self.tr('Select base text to apply Ruby.')
            )
            return
        try:
            item.setRuby(ruby_type, text, position)
        except RubyValidationError as error:
            messages = {
                'Select non-empty base text before applying Ruby': self.tr(
                    'Select base text to apply Ruby.'
                ),
                'Ruby text cannot be empty': self.tr(
                    'Ruby text cannot be empty.'
                ),
                'Mono Ruby needs one whitespace-separated reading per base grapheme': self.tr(
                    'Mono Ruby needs one whitespace-separated reading per base grapheme.'
                ),
                'Ruby cannot partially overlap an existing container': self.tr(
                    'Ruby cannot partially overlap an existing container.'
                ),
                'Ruby cannot overlap Tate-chu-yoko': self.tr(
                    'Ruby cannot overlap Tate-chu-yoko.'
                ),
                'Ruby base text cannot contain paragraph or forced line breaks': self.tr(
                    'Ruby base text cannot contain paragraph or forced line breaks.'
                ),
            }
            self.textadvancedfmt_panel.ruby_group.set_error(
                messages.get(
                    str(error),
                    self.tr('Unable to apply Ruby to this selection.'),
                )
            )
            self._restore_ruby_edit_focus(item)
            return
        self.textadvancedfmt_panel.set_ruby_state(*item.ruby_editor_values())
        self._restore_ruby_edit_focus(item)

    def on_ruby_remove_requested(self) -> None:
        item = self.textblk_item
        if item is None:
            return
        item.removeRuby()
        self.textadvancedfmt_panel.set_ruby_state(*item.ruby_editor_values())
        self._restore_ruby_edit_focus(item)

    def _cancel_edit_drags(self, *, include_move: bool = True) -> None:
        shape_control = getattr(SW.canvas, 'txtblkShapeControl', None)
        if shape_control is not None:
            shape_control.cancelDrag()
        if include_move and self.text_move_session is not None:
            self.text_move_session.cancel()
        self.font_size_session.cancel()
        self.line_spacing_drag.cancel()
        self.letter_spacing_drag.cancel()

    def resolve_text_transform_edits_for_save(self) -> None:
        self._cancel_edit_drags()
        self.fontsizebox.fcombobox.finish_edit()
        if self.alpha_mask_session is not None:
            self.alpha_mask_session.resolve_for_save()
        self.text_transform_session.resolve_for_save()
        self.text_effect_session.resolve_for_save()

    def stop_text_effect_generation_for_shutdown(self) -> None:
        """Discard an asynchronous Image result before the final save."""
        self.text_effect_session.stop_image_generation(detach_card=True)

    def resolve_text_transform_edits_for_history_change(self) -> None:
        self._cancel_edit_drags()
        if self.alpha_mask_session is not None:
            self.alpha_mask_session.resolve_for_history_change()
        self.text_transform_session.resolve_for_history_change()
        self.text_effect_session.resolve_for_history_change()

    def resolve_text_transform_edits_for_page_change(self) -> None:
        self._cancel_edit_drags()
        self.fontsizebox.fcombobox.finish_edit()
        if self.alpha_mask_session is not None:
            self.alpha_mask_session.resolve_for_page_change()
        self.text_effect_session.resolve_for_page_change()
        self.text_transform_session.resolve_for_page_change()

    def cancel_text_transform_edits_for_scene_change(self) -> None:
        self._cancel_edit_drags()
        if self.alpha_mask_session is not None:
            self.alpha_mask_session.cancel_for_scene_change()
        self.text_effect_session.cancel_for_scene_change()
        self.text_transform_session.cancel_for_scene_change()

    def update_text_style_label(self):
        if self.global_mode():
            active_text_style_label = self.active_text_style_label()
            if active_text_style_label is not None:
                active_text_style_label.update_style(self.global_format)

    def changingColor(self):
        self.focusOnColorDialog = True

    def _on_effect_color_dialog_active_changed(self, active: bool) -> None:
        self.focusOnColorDialog = bool(active)

    def onColorLabelChanged(self, is_valid=True):
        self.focusOnColorDialog = False
        if is_valid:
            sender: ColorPickerLabel = self.sender()
            rgb = sender.rgb()
            self.on_param_changed(sender.param_name, rgb)

    def on_apply_color(self, param_name, rgb):
        self.on_param_changed(param_name, rgb)

    def sync_inline_format(
        self,
        font_format: FontFormat,
        multi_size: bool = False,
        *,
        preserve_focused_editors: bool = True,
    ) -> None:
        C.active_format = font_format
        font_size = round(font_format.font_size, 1)
        if int(font_size) == font_size:
            font_size = str(int(font_size))
        else:
            font_size = f'{font_size:.1f}'
        if multi_size:
            font_size += "+"

        if not preserve_focused_editors or not self.familybox.hasFocus():
            with QSignalBlocker(self.familybox):
                self.familybox.set_current_family(font_format.font_family)
        if (
            self.font_size_session.start_text is None
            and (not preserve_focused_editors
                 or not self.fontsizebox.fcombobox.hasFocus())
        ):
            self.fontsizebox.fcombobox.set_committed_text(font_size)
        if not preserve_focused_editors or not self.fontWeightBox.hasFocus():
            self._sync_weight_options(font_format)
        foreground = tuple(font_format.foreground_color())
        if (
            (not preserve_focused_editors or not self.focusOnColorDialog)
            and (
                self.colorPicker.color is None
                or self.colorPicker.rgb() != foreground
            )
        ):
            self.colorPicker.setPickerColor(foreground)
        if not self.line_spacing_drag.active and (
            not preserve_focused_editors or not self.lineSpacingBox.hasFocus()
        ):
            with QSignalBlocker(self.lineSpacingBox):
                self.lineSpacingBox.setValue(font_format.line_spacing)
        if not self.letter_spacing_drag.active and (
            not preserve_focused_editors or not self.letterSpacingBox.hasFocus()
        ):
            with QSignalBlocker(self.letterSpacingBox):
                self.letterSpacingBox.setValue(font_format.letter_spacing)
        self.formatBtnGroup.underlineBtn.setChecked(font_format.underline)
        self.formatBtnGroup.italicBtn.setChecked(font_format.italic)
        self.textadvancedfmt_panel.set_line_spacing_type(
            font_format.line_spacing_type
        )
        if self.textblk_item is None:
            self.formatBtnGroup.emphasisBtn.set_values(
                'none', 'over right'
            )
            self.set_tate_chu_yoko_enabled(False)
            self.textadvancedfmt_panel.set_ruby_state(
                'group', '', 'over', False,
            )
        else:
            self.formatBtnGroup.emphasisBtn.set_values(
                *self.textblk_item.emphasis_values()
            )
            self.set_tate_chu_yoko_enabled(
                self.textblk_item.tate_chu_yoko_enabled()
            )
            self.textadvancedfmt_panel.set_ruby_state(
                *self.textblk_item.ruby_editor_values()
            )
        for axis in self.textadvancedfmt_panel.ligature_comboboxes:
            if axis == OLDSTYLE_NUMS:
                value = (
                    font_format.oldstyle_nums
                    if self.textblk_item is None
                    else self.textblk_item.oldstyle_nums_value()
                )
            else:
                value = (
                    getattr(font_format, f'ligature_{axis}')
                    if self.textblk_item is None
                    else self.textblk_item.ligature_axis_value(axis)
                )
            self.textadvancedfmt_panel.set_ligature_axis(
                axis,
                value,
            )

    def set_active_format(
        self,
        font_format: FontFormat,
        multi_size: bool = False,
        *,
        update_transform_panel: bool = True,
        update_effect_panel: bool = True,
    ) -> None:
        self.sync_inline_format(
            font_format,
            multi_size,
            preserve_focused_editors=False,
        )
        self.sync_alignment_controls(font_format)
        self.romanAlignmentChecker.setChecked(
            font_format.standard_vertical_roman_alignment
        )
        self.textadvancedfmt_panel.set_active_format(font_format)
        if update_effect_panel:
            self.texteffect_panel.set_active_format(font_format)
        if update_transform_panel:
            self.texttransform_panel.set_active_format(font_format)

    def set_tate_chu_yoko_enabled(self, enabled: bool) -> None:
        self.tateChuYokoChecker.setChecked(enabled)
        self.tateChuYokoChecker.setToolTip(self._tate_chu_yoko_tooltip)

    def set_globalfmt_title(self):
        active_text_style_label = self.active_text_style_label()
        if active_text_style_label is None:
            self.textstyle_panel.setTitle(self.global_fontfmt_str)
        else:
            title = self.global_fontfmt_str + ' - ' + active_text_style_label.fontfmt._style_name
            valid_title = self.textstyle_panel.elidedText(title)
            self.textstyle_panel.setTitle(valid_title)


    def deactivate_style_label(self):
        if self.active_text_style_label() is not None:
            self.textstyle_panel.on_stylelabel_activated(False)


    def on_active_textstyle_label_changed(self):
        '''
        merge activate textstyle into global format
        '''
        active_text_style_label = self.active_text_style_label()
        if active_text_style_label is not None:
            updated_keys = self.global_format.merge(active_text_style_label.fontfmt, compare=True)
            if self.global_mode() and len(updated_keys) > 0:
                self.set_active_format(self.global_format)
            self.set_globalfmt_title()
        else:
            if self.global_mode():
                self.set_globalfmt_title()

    def on_active_stylename_edited(self):
        if self.global_mode():
            self.set_globalfmt_title()

    def set_textblk_item(
        self,
        textblk_item: Optional[TextBlkItem] = None,
        multi_select: bool = False,
        primary_item: Optional[TextBlkItem] = None,
    ) -> None:
        if textblk_item is not None:
            transform_items = [textblk_item]
        elif multi_select:
            transform_items = SW.canvas.selected_text_items()
        else:
            transform_items = []

        effect_items = list(transform_items)
        if multi_select and effect_items:
            if primary_item not in transform_items:
                primary_getter = getattr(
                    SW.canvas, 'primary_selected_text_item', None
                )
                primary_item = (
                    primary_getter(transform_items)
                    if callable(primary_getter)
                    else (transform_items[-1] if transform_items else None)
                )
            if primary_item is not None:
                effect_items = [primary_item] + [
                    item for item in effect_items if item is not primary_item
                ]

        preserve_local_owner = False
        if textblk_item is None:
            focus_w = self.app.focusWidget()
            focus_on_fmtoptions = (
                self.focusOnColorDialog
                or self._owns_widget(focus_w)
                or self._owns_widget(QApplication.activePopupWidget())
            )
            preserve_local_owner = (
                not transform_items
                and self.textblk_item is not None
                and focus_on_fmtoptions
            )
            if preserve_local_owner:
                # Formatting focus can briefly clear the canvas selection; use
                # the retained local item when comparing effective owners.
                transform_items = [self.textblk_item]
                effect_items = list(transform_items)

        if not preserve_local_owner:
            if transform_items != self.text_transform_session.items:
                self._cancel_edit_drags(include_move=False)
                self.fontsizebox.fcombobox.finish_edit()
            # A real selection transition settles edits against the old target
            # list. A transient clear from a nested color dialog is not one.
            self.text_transform_session.finish_pending_edits()
            self.text_effect_session.finish_pending_edits()
            self.text_transform_session.replace_targets(transform_items)
            self.text_effect_session.replace_targets(effect_items)

        if textblk_item is None:
            if not preserve_local_owner:
                # Store the current text block's format before switching to global.
                # This existing owner switch must preserve the complete transform.
                if self.textblk_item is not None:
                    # Keep the TextBlock-owned object shared with its live
                    # layout; replacing it desynchronizes fill and effects.
                    letter_spacing = (
                        self.textblk_item.fontformat.letter_spacing
                    )
                    line_spacing = self.textblk_item.fontformat.line_spacing
                    line_spacing_type = (
                        self.textblk_item.fontformat.line_spacing_type
                    )
                    self.textblk_item.fontformat.merge(C.active_format)
                    self.textblk_item.fontformat.letter_spacing = (
                        letter_spacing
                    )
                    self.textblk_item.fontformat.line_spacing = line_spacing
                    self.textblk_item.fontformat.line_spacing_type = (
                        line_spacing_type
                    )
                self.textblk_item = None
                self.set_active_format(
                    self.global_format,
                    multi_select,
                    update_transform_panel=not transform_items,
                    update_effect_panel=not transform_items,
                )
                self.set_globalfmt_title()
            if transform_items and not preserve_local_owner:
                self.texttransform_panel.set_transform_items(transform_items)
                self.texteffect_panel.set_effect_items(effect_items)
            
        else:
            if not self.restoring_textblk:
                blk_fmt = textblk_item.get_fontformat()
                self.textblk_item = textblk_item
                multi_size = not textblk_item.isEditing() and textblk_item.isMultiFontSize()
                # Map effect cards once through their project-item owner so
                # Text Fill can expose the project-only Texture choice.
                self.set_active_format(
                    blk_fmt, multi_size, update_effect_panel=False
                )
                self.texteffect_panel.set_effect_items([textblk_item])
                self.textstyle_panel.setTitle(f'TextBlock #{textblk_item.idx}')
        self.sync_bubble_controls()

    def _owns_widget(self, widget: Optional[QWidget]) -> bool:
        """Return whether a child or top-level popup belongs to this panel."""
        while widget is not None:
            if widget is self:
                return True
            widget = widget.parentWidget()
        return False
