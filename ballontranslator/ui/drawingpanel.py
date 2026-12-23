from __future__ import annotations

from qtpy.QtCore import Signal, Qt, QPointF, QSize, QSizeF, QLineF, QRectF, QSignalBlocker, QTimer
from qtpy.QtWidgets import QDoubleSpinBox, QGridLayout, QPushButton, QComboBox, QPlainTextEdit, QToolButton, QSizePolicy, QCheckBox, QHBoxLayout, QGraphicsView, QSpinBox, QStackedWidget, QVBoxLayout, QLabel, QGraphicsPixmapItem, QGraphicsEllipseItem
from qtpy.QtGui import QIcon, QPen, QColor, QCursor, QPainter, QPixmap, QBrush, QFontMetrics, QImage

from typing import Union, Tuple, List
from concurrent.futures import Future, ThreadPoolExecutor
from math import log
import numpy as np
import cv2

from ballontranslator.utils.imgproc_utils import (
    QwenPadding,
    enlarge_window,
    inpaint_crop,
    qwen_inpaint_window,
    magic_wand_mask,
    magic_wand_preview_overlay,
    MagicWandFillMode,
)
from ballontranslator.utils.textblock_mask import canny_flood, connected_canny_flood, region_mask
from ballontranslator.utils.logger import logger
from .cursor import magic_wand_cursor
from .funcmaps import get_maskseg_method
from .module_manager import ModuleManager
from .module_tool_button import ModuleSelectionMenu, ModuleSelectionToolButton
from .llm_modality import LLM_MODALITY_IMAGE
from .image_edit import ImageEditMode, PenShape, PixmapItem, StrokeImgItem, shape_fill_image
from .adaptive_wrap_layout import WrappingHBoxLayout
from .custom_widget import Widget, SeparatorWidget, PaintQSlider, ColorPickerLabel, configure_slider_value_editor
from .canvas import Canvas
from .misc import ndarray2pixmap, themed_icon_path
from ballontranslator.utils.config import DrawPanelConfig, pcfg
from ballontranslator.modules.inpaint import is_promptable_inpainter
from ballontranslator.utils.llm_profiles import LLMProfile, LLM_INPAINT_KEY, profile_by_id
from ballontranslator.utils.shared import CONFIG_COMBOBOX_SHORT, CONFIG_COMBOBOX_HEIGHT
from ballontranslator.utils.logger import logger as LOGGER
from .drawing_commands import InpaintUndoCommand, StrokeItemUndoCommand
from .text_engine.shape_control import CONTROL_ITEM_DATA_KEY

INPAINT_BRUSH_COLOR = QColor(127, 0, 127, 127)
MAX_PEN_SIZE = 1000
MIN_PEN_SIZE = 1
TOOLNAME_POINT_SIZE = 13
MAGICWAND_TOLERANCE_MAX = 255
MAGICWAND_RANGE_LIMIT = 50
_RECT_PADDING = QwenPadding(minimum=0)


def _magic_wand_preview(
    img: np.ndarray, seed: tuple[int, int, int, int, int],
) -> tuple[np.ndarray, int, int] | None:
    """Calculate an overlay from an image snapshot without accessing Qt objects.

    >>> _magic_wand_preview(np.zeros((1, 1, 3), np.uint8), (0, 0, 0, 0, 0))[1:]
    (0, 0)
    """
    x, y, tolerance, radius, fill_mode = seed
    return magic_wand_preview_overlay(
        magic_wand_mask(img, (x, y), tolerance, radius, fill_mode)
    )


class _BrushThicknessSlider(PaintQSlider):
    """Keep exact pixel values while spacing brush sizes logarithmically."""

    def _value_to_position_ratio(self) -> float:
        minimum = self.minimum()
        maximum = self.maximum()
        if minimum < 1 or maximum <= minimum:
            return super()._value_to_position_ratio()
        return log(self.value() / minimum) / log(maximum / minimum)

    def _position_ratio_to_value(self, ratio: float) -> int:
        minimum = self.minimum()
        maximum = self.maximum()
        if minimum < 1 or maximum <= minimum:
            return super()._position_ratio_to_value(ratio)
        ratio = min(max(ratio, 0.0), 1.0)
        return round(minimum * (maximum / minimum) ** ratio)


def _create_thickness_control(
    parent: Widget,
) -> tuple[_BrushThicknessSlider, QSpinBox, QHBoxLayout]:
    slider = _BrushThicknessSlider(parent=parent)
    slider.setRange(MIN_PEN_SIZE, MAX_PEN_SIZE)
    slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    slider.show_hover_value = False
    spinbox = QSpinBox(parent)
    configure_slider_value_editor(spinbox, ' px')
    spinbox.setRange(slider.minimum(), slider.maximum())
    spinbox.setValue(slider.value())
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    layout.addWidget(slider, 1)
    layout.addWidget(spinbox)
    return slider, spinbox, layout


class DrawToolCheckBox(QCheckBox):
    checked = Signal()
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.stateChanged.connect(self.on_state_changed)

    def mousePressEvent(self, event) -> None:
        if self.isChecked():
            return
        return super().mousePressEvent(event)

    def on_state_changed(self, state: int) -> None:
        if self.isChecked():
            self.checked.emit()

class ToolNameLabel(QLabel):
    def __init__(self, fix_width=None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        font = self.font()
        font.setPointSizeF(TOOLNAME_POINT_SIZE)
        fmt = QFontMetrics(font)
        
        if fix_width is not None:
            self.setFixedWidth(fix_width)
            text_width = fmt.width(self.text())
            if text_width > fix_width * 0.95:
                font_size = TOOLNAME_POINT_SIZE * fix_width * 0.95 / text_width
                font.setPointSizeF(font_size)
        self.setFont(font)


def _labeled_paint_slider(
    parent: Widget,
    label: str,
    minimum: int,
    maximum: int,
    value: int,
) -> tuple[Widget, PaintQSlider]:
    row = Widget(parent)
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)
    layout.addWidget(ToolNameLabel(100, label))
    slider = PaintQSlider(parent=row)
    slider.setRange(minimum, maximum)
    slider.setValue(value)
    layout.addWidget(slider)
    return row, slider


class QwenPaddingPanel(Widget):
    """One set of context controls shared by the inpaint tools and page pipeline."""

    def __init__(self, parent: Widget) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        label = self.tr('Area ratio')
        row, self.ratio_slider = _labeled_paint_slider(
            self, label, 10, round(QwenPadding.MAX_RATIO * 10), round(pcfg.drawpanel.qwen_padding.ratio * 10),
        )
        self.ratio_slider.show_hover_value = False
        self.ratio_slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.ratio_slider.setAccessibleName(label)
        self.ratio = QDoubleSpinBox(row)
        configure_slider_value_editor(self.ratio, '×')
        self.ratio.setDecimals(1)
        self.ratio.setRange(1, QwenPadding.MAX_RATIO)
        self.ratio.setSingleStep(0.1)
        self.ratio.setAccessibleName(label)
        row.layout().addWidget(self.ratio)
        layout.addWidget(row)

        limits = QHBoxLayout()
        limits.addWidget(ToolNameLabel(100, self.tr('Padding')))
        limits.addStretch()
        self.minimum = QSpinBox(self)
        self.maximum = QSpinBox(self)
        for editor, name in ((self.minimum, self.tr('Minimum padding')), (self.maximum, self.tr('Maximum padding'))):
            configure_slider_value_editor(editor, ' px')
            editor.setAccessibleName(name)
            editor.setToolTip(name)
        limits.addWidget(self.minimum)
        limits.addWidget(QLabel('–', self))
        limits.addWidget(self.maximum)
        layout.addLayout(limits)
        self.setToolTip(self.tr(
            'Target crop area relative to the edit area for all Qwen inpainting, including batch runs.\n'
            'Each margin is capped at half the edit width or height, then limited to the padding range and clipped at image edges.'
        ))
        self.set_padding(pcfg.drawpanel.qwen_padding)
        self.ratio_slider.valueChanged.connect(self._slider_changed)
        self.ratio.valueChanged.connect(self._update_padding)
        self.minimum.valueChanged.connect(self._update_padding)
        self.maximum.valueChanged.connect(self._update_padding)

    def set_padding(self, padding: QwenPadding) -> None:
        with QSignalBlocker(self.ratio), QSignalBlocker(self.minimum), QSignalBlocker(self.maximum):
            self.ratio.setValue(padding.ratio)
            self.ratio_slider.setValue(round(padding.ratio * 10))
            self.minimum.setRange(0, padding.maximum)
            self.maximum.setRange(padding.minimum, QwenPadding.MAX_PIXELS)
            self.minimum.setValue(padding.minimum)
            self.maximum.setValue(padding.maximum)

    def _slider_changed(self, value: int) -> None:
        self.ratio.setValue(value / 10)

    def _update_padding(self) -> None:
        padding = QwenPadding(self.ratio.value(), self.minimum.value(), self.maximum.value())
        pcfg.drawpanel.qwen_padding = padding
        editor = self.sender()
        if editor is self.minimum:
            self.maximum.setMinimum(padding.minimum)
        elif editor is self.maximum:
            self.minimum.setMaximum(padding.maximum)
        else:
            self.ratio_slider.setValue(round(padding.ratio * 10))


class DrawingInpainterMenu(ModuleSelectionMenu):
    """Use shared menu rendering with draw-panel-owned selection values.

    >>> DrawingInpainterMenu.__name__
    'DrawingInpainterMenu'
    """

    def selectedProfileId(self) -> str:
        return pcfg.drawpanel.inpaint_llm_id

    def _profileSettingValue(self, profile: LLMProfile, key: str) -> str:
        if key == 'image_model' and profile.id == self.selectedProfileId():
            return pcfg.drawpanel.inpaint_llm_model or profile.image_model
        return super()._profileSettingValue(profile, key)

    def selectLLMProfile(self, profile_id: str, *, model: str | None = None) -> None:
        profile = profile_by_id(pcfg.module.llm_profiles, profile_id)
        if profile is None or not profile.support_image:
            return
        if model is not None:
            pcfg.drawpanel.inpaint_llm_model = model
        elif profile_id != self.selectedProfileId():
            pcfg.drawpanel.inpaint_llm_model = profile.image_model
        pcfg.drawpanel.inpaint_llm_id = profile_id
        pcfg.drawpanel.inpainter = LLM_INPAINT_KEY
        with QSignalBlocker(self.selector):
            self.selector.setCurrentText(LLM_INPAINT_KEY)
        self.llm_profile_changed.emit(profile_id)

    def selectLLMProfileSetting(self, profile_id: str, key: str, value: str) -> None:
        if key == 'image_model':
            self.selectLLMProfile(profile_id, model=value)


class InpainterSelectorRow(Widget):
    """Shared draw-tool selection and optional per-request prompt override.

    >>> InpainterSelectorRow.__name__
    'InpainterSelectorRow'
    """

    selection_changed = Signal()
    prompt_changed = Signal()
    config_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        row = QHBoxLayout()
        row.addWidget(ToolNameLabel(100, self.tr('Inpainter')))
        self.selector = QComboBox(self)
        self.selector.hide()
        self.selector.currentTextChanged.connect(self._onSelectionChanged)
        self.tool_button = ModuleSelectionToolButton(self)
        self.tool_button.setObjectName('DrawingInpainterSelector')
        self.tool_button.setFixedHeight(CONFIG_COMBOBOX_HEIGHT)
        self.tool_button.setMinimumWidth(CONFIG_COMBOBOX_SHORT)
        self.tool_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.tool_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu = DrawingInpainterMenu(self.selector, self.tr('Inpainter'), LLM_MODALITY_IMAGE, self.tool_button)
        self.menu.llm_profile_changed.connect(self._onSelectionChanged)
        self.tool_button.setMenu(self.menu)
        row.addWidget(self.tool_button, 1)
        self.config_button = QPushButton(self)
        self.config_button.setObjectName('DrawingInpainterConfigButton')
        self.config_button.setFixedSize(24, 24)
        self.config_button.setIcon(
            QIcon(themed_icon_path('leftbar_config_activate.svg'))
        )
        self.config_button.setToolTip(self.tr('Config'))
        self.config_button.setAccessibleName(self.tr('Config'))
        self.config_button.clicked.connect(self.config_requested)
        row.addWidget(self.config_button)

        self.prompt_panel = Widget(self)
        self.prompt_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        prompt_layout = QVBoxLayout(self.prompt_panel)
        prompt_layout.setContentsMargins(0, 0, 0, 0)
        prompt_label = QLabel(self.tr('Prompt override'), self.prompt_panel)
        prompt_layout.addWidget(prompt_label)
        self.prompt_edit = QPlainTextEdit(self.prompt_panel)
        self.prompt_edit.setFixedHeight(90)
        self.prompt_edit.textChanged.connect(self._onPromptChanged)
        prompt_layout.addWidget(self.prompt_edit)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        self.syncFromConfig()

    def setOptions(self, options: list[str]) -> None:
        with QSignalBlocker(self.selector):
            self.selector.clear()
            self.selector.addItems(options)
            self.selector.setCurrentText(pcfg.drawpanel.inpainter)
        self.syncFromConfig()

    def syncFromConfig(self) -> None:
        if self.selector.currentText() != pcfg.drawpanel.inpainter:
            with QSignalBlocker(self.selector):
                self.selector.setCurrentText(pcfg.drawpanel.inpainter)
        text = self.menu.selectedText()
        self.tool_button.setText(text)
        self.tool_button.setToolTip(text)
        promptable = is_promptable_inpainter(pcfg.drawpanel.inpainter)
        self.prompt_panel.setVisible(promptable)
        if promptable:
            hint = (self.tr('Leave blank to use the selected profile’s inpainting prompt.')
                    if self.menu.isCurrentLLM() else self.tr('Leave blank to use the inpainter’s default prompt.'))
            if self.prompt_edit.placeholderText() != hint:
                self.prompt_edit.setPlaceholderText(hint)
        prompt = pcfg.drawpanel.inpaint_prompt_override
        if self.prompt_edit.toPlainText() != prompt:
            with QSignalBlocker(self.prompt_edit):
                self.prompt_edit.setPlainText(prompt)

    def _onSelectionChanged(self) -> None:
        pcfg.drawpanel.inpainter = self.selector.currentText()
        self.selection_changed.emit()

    def _onPromptChanged(self) -> None:
        pcfg.drawpanel.inpaint_prompt_override = self.prompt_edit.toPlainText()
        self.prompt_changed.emit()


class InpaintPanel(Widget):

    thicknessChanged = Signal(int)
    toleranceChanged = Signal(int)
    rangeChanged = Signal(int)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        (
            self.thicknessSlider,
            self.thicknessSpinBox,
            thickness_control_layout,
        ) = _create_thickness_control(self)
        self.thicknessSlider.valueChanged.connect(self.on_thickness_changed)
        self.thicknessSpinBox.valueChanged.connect(self.on_thickness_changed)

        self.thickness_row = Widget(self)
        thickness_layout = QHBoxLayout(self.thickness_row)
        thickness_layout.setContentsMargins(0, 0, 0, 0)
        thickness_layout.setSpacing(10)
        thickness_label = ToolNameLabel(100, self.tr('Thickness'))
        thickness_layout.addWidget(thickness_label)
        thickness_layout.addLayout(thickness_control_layout, 1)

        shape_label = ToolNameLabel(100, self.tr('Tool Type'))
        self.shapeCombobox = QComboBox(self)
        self.shapeCombobox.addItems([
            self.tr('Circle Brush'),
            self.tr('Rectangle Brush'),
            self.tr('Magic Wand'),
        ])
        self.shapeChanged = self.shapeCombobox.currentIndexChanged
        shape_layout = QHBoxLayout()
        shape_layout.addWidget(shape_label)
        shape_layout.addWidget(self.shapeCombobox)

        self.fill_mode_row = Widget(self)
        fill_mode_layout = QHBoxLayout(self.fill_mode_row)
        fill_mode_layout.setContentsMargins(0, 0, 0, 0)
        fill_mode_layout.setSpacing(10)
        fill_mode_layout.addWidget(ToolNameLabel(100, self.tr('Selection Mode')))
        self.fillModeCombobox = QComboBox(self.fill_mode_row)
        self.fillModeCombobox.addItems([
            self.tr('Selection'),
            self.tr('Selection Interior'),
            self.tr('Selection + Interior'),
        ])
        self.fillModeChanged = self.fillModeCombobox.currentIndexChanged
        fill_mode_layout.addWidget(self.fillModeCombobox)

        self.tolerance_row, self.toleranceSlider = _labeled_paint_slider(
            self,
            self.tr('Tolerance'),
            0,
            MAGICWAND_TOLERANCE_MAX,
            32,
        )
        self.toleranceSlider.valueChanged.connect(self.toleranceChanged)
        self.range_row, self.rangeSlider = _labeled_paint_slider(
            self,
            self.tr('Range'),
            -MAGICWAND_RANGE_LIMIT,
            MAGICWAND_RANGE_LIMIT,
            0,
        )
        self.rangeSlider.valueChanged.connect(self.rangeChanged)

        self.inpainter_selector = InpainterSelectorRow(self)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.inpainter_selector)
        layout.addWidget(self.inpainter_selector.prompt_panel)
        layout.addWidget(self.thickness_row)
        layout.addLayout(shape_layout)
        layout.addWidget(self.fill_mode_row)
        layout.addWidget(self.tolerance_row)
        layout.addWidget(self.range_row)
        layout.setSpacing(14)
        self.sync_shape_controls()

    def on_thickness_changed(self, value: int) -> None:
        sender = self.sender()
        if sender is self.thicknessSlider:
            with QSignalBlocker(self.thicknessSpinBox):
                self.thicknessSpinBox.setValue(value)
            if self.thicknessSlider.hasFocus():
                self.thicknessChanged.emit(value)
        elif sender is self.thicknessSpinBox:
            self.thicknessSlider.setValue(value)
            self.thicknessChanged.emit(value)

    @property
    def shape(self):
        return self.shapeCombobox.currentIndex()

    @property
    def fill_mode(self) -> int:
        return self.fillModeCombobox.currentIndex()

    def set_fill_mode(self, mode: int) -> None:
        self.fillModeCombobox.setCurrentIndex(mode)

    def is_magic_wand(self) -> bool:
        return self.shape == PenShape.MagicWand

    def sync_shape_controls(self) -> None:
        wand = self.is_magic_wand()
        self.thickness_row.setVisible(not wand)
        self.tolerance_row.setVisible(wand)
        self.range_row.setVisible(wand)
        self.fill_mode_row.setVisible(wand)


class PenConfigPanel(Widget):
    thicknessChanged = Signal(int)
    colorChanged = Signal(list)
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        (
            self.thicknessSlider,
            self.thicknessSpinBox,
            thickness_control_layout,
        ) = _create_thickness_control(self)
        self.thicknessSlider.valueChanged.connect(self.on_thickness_changed)
        self.thicknessSpinBox.valueChanged.connect(self.on_thickness_changed)
        self.alphaSlider = PaintQSlider()
        self.alphaSlider.setRange(0, 255)
        self.alphaSlider.setValue(255)
        self.alphaSlider.valueChanged.connect(self.on_alpha_changed)

        self.colorPicker = ColorPickerLabel()
        self.colorPicker.colorChanged.connect(self.on_color_changed)
        
        color_label = ToolNameLabel(None, self.tr('Color'))
        alpha_label = ToolNameLabel(None, self.tr('Alpha'))
        color_layout = QHBoxLayout()
        color_layout.addWidget(color_label)
        color_layout.addWidget(self.colorPicker)
        color_layout.addWidget(alpha_label)
        color_layout.addWidget(self.alphaSlider)
        
        thickness_layout = QHBoxLayout()
        thickness_label = ToolNameLabel(100, self.tr('Thickness'))
        thickness_layout.addWidget(thickness_label)
        thickness_layout.addLayout(thickness_control_layout, 1)
        thickness_layout.setSpacing(10)

        shape_label = ToolNameLabel(100, self.tr('Shape'))
        self.shapeCombobox = QComboBox(self)
        self.shapeCombobox.addItems([
            self.tr('Circle'),
            self.tr('Rectangle'),
            # self.tr('Triangle')
        ])
        self.shapeChanged = self.shapeCombobox.currentIndexChanged
        shape_layout = QHBoxLayout()
        shape_layout.addWidget(shape_label)
        shape_layout.addWidget(self.shapeCombobox)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addLayout(color_layout)
        layout.addLayout(thickness_layout)
        layout.addLayout(shape_layout)
        layout.setSpacing(20)

    def on_thickness_changed(self, value: int) -> None:
        sender = self.sender()
        if sender is self.thicknessSlider:
            with QSignalBlocker(self.thicknessSpinBox):
                self.thicknessSpinBox.setValue(value)
            if self.thicknessSlider.hasFocus():
                self.thicknessChanged.emit(value)
        elif sender is self.thicknessSpinBox:
            self.thicknessSlider.setValue(value)
            self.thicknessChanged.emit(value)

    def on_alpha_changed(self):
        color = self.colorPicker.rgba()
        color = [color[0], color[1], color[2], self.alphaSlider.value()]
        self.colorPicker.setPickerColor(color)
        self.colorChanged.emit(color)

    def on_color_changed(self):
        color = self.colorPicker.rgba()
        color = [color[0], color[1], color[2], self.alphaSlider.value()]
        self.colorChanged.emit(color)

    @property
    def shape(self):
        return self.shapeCombobox.currentIndex()


class ShapeFillPanel(Widget):
    def __init__(self, parent: Widget | None = None) -> None:
        super().__init__(parent)
        self.shapeCombobox = QComboBox(self)
        self.shapeCombobox.addItem(self.tr('Rectangle'), 'rectangle')
        self.shapeCombobox.addItem(self.tr('Ellipse'), 'ellipse')
        self.shapeCombobox.currentIndexChanged.connect(self.on_shape_changed)
        self.colorPicker = ColorPickerLabel(self)
        self.colorPicker.setPickerColor(QColor(pcfg.drawpanel.shape_fill_color))
        self.colorPicker.setToolTip(self.tr('Fill Color'))
        self.colorPicker.colorChanged.connect(self.on_color_changed)

        layout = QGridLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(ToolNameLabel(100, self.tr('Shape')), 0, 0)
        layout.addWidget(self.shapeCombobox, 0, 1)
        layout.addWidget(ToolNameLabel(100, self.tr('Color')), 1, 0)
        layout.addWidget(self.colorPicker, 1, 1, Qt.AlignmentFlag.AlignLeft)
        self.alphaSlider = PaintQSlider()
        self.alphaSlider.setRange(0, 255)
        self.alphaSlider.setValue(pcfg.drawpanel.shape_fill_alpha)
        self.alphaSlider.valueChanged.connect(self.on_alpha_changed)
        layout.addWidget(ToolNameLabel(100, self.tr('Alpha')), 2, 0)
        layout.addWidget(self.alphaSlider, 2, 1)

        self.borderChecker = QCheckBox(self.tr('Border'), self)
        self.borderChecker.setToolTip(self.tr('Draw shape with border'))
        self.borderChecker.setChecked(pcfg.drawpanel.shape_border_enabled)
        self.borderChecker.toggled.connect(self.on_border_enabled_changed)
        layout.addWidget(self.borderChecker, 3, 0, 1, 2)
        (
            self.borderWidthSlider,
            self.borderWidthSpinBox,
            border_width_layout,
        ) = _create_thickness_control(self)
        self.borderWidthSlider.setValue(pcfg.drawpanel.shape_border_width)
        self.borderWidthSpinBox.setValue(pcfg.drawpanel.shape_border_width)
        self.borderWidthSlider.valueChanged.connect(self.on_border_width_changed)
        self.borderWidthSpinBox.valueChanged.connect(self.on_border_width_changed)
        self.borderWidthLabel = ToolNameLabel(100, self.tr('Border Width'))
        layout.addWidget(self.borderWidthLabel, 4, 0)
        layout.addLayout(border_width_layout, 4, 1)
        self.borderColorPicker = ColorPickerLabel(self)
        self.borderColorPicker.setPickerColor(QColor(pcfg.drawpanel.shape_border_color))
        self.borderColorPicker.setToolTip(self.tr('Border Color'))
        self.borderColorPicker.colorChanged.connect(self.on_border_color_changed)
        self.borderColorLabel = ToolNameLabel(100, self.tr('Border Color'))
        layout.addWidget(self.borderColorLabel, 5, 0)
        layout.addWidget(self.borderColorPicker, 5, 1, Qt.AlignmentFlag.AlignLeft)
        layout.setVerticalSpacing(14)
        self.sync_border_controls()

    def sync_border_controls(self) -> None:
        enabled = self.borderChecker.isChecked()
        for widget in (
            self.borderWidthLabel, self.borderWidthSlider, self.borderWidthSpinBox,
            self.borderColorLabel, self.borderColorPicker,
        ):
            widget.setEnabled(enabled)

    def on_border_enabled_changed(self, checked: bool) -> None:
        pcfg.drawpanel.shape_border_enabled = checked
        self.sync_border_controls()

    def on_border_width_changed(self, value: int) -> None:
        # Mirror the pen thickness pair: either editor updates the other.
        if self.sender() is self.borderWidthSlider:
            with QSignalBlocker(self.borderWidthSpinBox):
                self.borderWidthSpinBox.setValue(value)
        else:
            with QSignalBlocker(self.borderWidthSlider):
                self.borderWidthSlider.setValue(value)
        pcfg.drawpanel.shape_border_width = value

    def on_border_color_changed(self, valid: bool) -> None:
        if valid:
            pcfg.drawpanel.shape_border_color = self.borderColorPicker.color.name()

    def set_border_width(self, value: int) -> None:
        with QSignalBlocker(self.borderWidthSlider), QSignalBlocker(self.borderWidthSpinBox):
            self.borderWidthSlider.setValue(value)
            self.borderWidthSpinBox.setValue(value)

    def on_alpha_changed(self, value: int) -> None:
        pcfg.drawpanel.shape_fill_alpha = value

    def on_shape_changed(self) -> None:
        pcfg.drawpanel.shape_fill_shape = self.shapeCombobox.currentData()

    def on_color_changed(self, valid: bool) -> None:
        if valid:
            pcfg.drawpanel.shape_fill_color = self.colorPicker.color.name()


class RectPanel(Widget):
    dilate_ksize_changed = Signal()
    mask_changed = Signal()
    delete_btn_clicked = Signal()
    inpaint_btn_clicked = Signal()
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.dilate_label = ToolNameLabel(100, self.tr('Dilate'))
        self.dilate_slider = PaintQSlider()
        self.dilate_slider.setRange(0, 100)
        self.dilate_slider.valueChanged.connect(self.dilate_ksize_changed)
        self.methodComboBox = QComboBox()
        self.methodComboBox.setFixedHeight(CONFIG_COMBOBOX_HEIGHT)
        self.methodComboBox.setFixedWidth(CONFIG_COMBOBOX_SHORT)
        self.methodComboBox.addItems([
            self.tr('method 1'), 
            self.tr('method 2'),
            self.tr('Use Existing Mask')
        ])
        self.methodComboBox.activated.connect(self.on_inpaint_seg_method_changed)
        self.use_mask_checker = QCheckBox(self.tr('Use mask'))
        self.use_mask_checker.setToolTip(self.tr(
            'When unchecked, LLM inpainters receive no mask and the entire rectangle is replaced. '
            'Local inpainters treat the entire rectangle as masked.'
        ))
        self.use_mask_checker.setChecked(pcfg.drawpanel.rectool_use_mask)
        self.use_mask_checker.toggled.connect(self.on_use_mask_changed)
        self.on_use_mask_changed()
        self.autoChecker = QCheckBox(self.tr("Auto"))
        self.autoChecker.setToolTip(self.tr("run inpainting automatically."))
        self.autoChecker.stateChanged.connect(self.on_auto_changed)
        self.inpaint_btn = QPushButton(self.tr("Inpaint"))
        self.inpaint_btn.setToolTip(self.tr("Space"))
        self.inpaint_btn.clicked.connect(self.inpaint_btn_clicked)
        self.delete_btn = QPushButton(self.tr("Delete"))
        self.delete_btn.setToolTip(self.tr('Ctrl+D'))
        self.delete_btn.clicked.connect(self.delete_btn_clicked)
        self.btnlayout = QHBoxLayout()
        self.btnlayout.addWidget(self.inpaint_btn)
        self.btnlayout.addWidget(self.delete_btn)

        self.inpainter_selector = InpainterSelectorRow(self)

        glayout = QGridLayout()
        glayout.addWidget(self.dilate_label, 0, 0)
        glayout.addWidget(self.dilate_slider, 0, 1)
        glayout.addWidget(self.autoChecker, 1, 0)
        glayout.addWidget(self.methodComboBox, 1, 1)
        glayout.addWidget(self.use_mask_checker, 2, 0, 1, 2)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.inpainter_selector)
        layout.addLayout(glayout)
        layout.addWidget(self.inpainter_selector.prompt_panel)
        layout.addLayout(self.btnlayout)
        layout.setSpacing(14)

    def on_inpaint_seg_method_changed(self) -> None:
        pcfg.drawpanel.rectool_method = self.methodComboBox.currentIndex()
        self.mask_changed.emit()

    def on_use_mask_changed(self) -> None:
        use_mask = self.use_mask_checker.isChecked()
        pcfg.drawpanel.rectool_use_mask = use_mask
        hint = '' if use_mask else self.tr('Enable Use mask to change the mask method and dilation.')
        for control in (self.dilate_label, self.dilate_slider, self.methodComboBox):
            control.setEnabled(use_mask)
            control.setToolTip(hint)
        self.mask_changed.emit()

    def on_auto_changed(self):
        if self.autoChecker.isChecked():
            self.inpaint_btn.hide()
            self.delete_btn.hide()
            pcfg.drawpanel.rectool_auto = True
        else:
            pcfg.drawpanel.rectool_auto = False
            self.inpaint_btn.show()
            self.delete_btn.show()

    def auto(self) -> bool:
        return self.autoChecker.isChecked()

    def post_process_mask(self, mask: np.ndarray) -> np.ndarray:
        if mask is None:
            return None
        ksize = self.dilate_slider.value()
        if ksize == 0:
            return mask
        element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ksize + 1, 2 * ksize + 1),(ksize, ksize))
        return cv2.dilate(mask, element)


class DrawingPanel(Widget):

    scale_tool_pos: QPointF = None
    inpainter_config_requested = Signal()

    def __init__(self, canvas: Canvas, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setObjectName('DrawingPanel')
        self.module_manager: ModuleManager = None
        self.canvas = canvas
        self.inpaint_stroke: StrokeImgItem = None
        self.rect_inpaint_dict: dict = None
        self.inpaint_mask_array: np.ndarray = None
        self.extracted_imask_array: np.ndarray = None

        border_pen = QPen(INPAINT_BRUSH_COLOR, 3, Qt.PenStyle.DashLine)
        self.inpaint_mask_item: PixmapItem = PixmapItem(border_pen)
        self.scale_circle = QGraphicsEllipseItem()
        self.magic_wand_preview_item = QGraphicsPixmapItem()
        self.magic_wand_preview_item.setData(CONTROL_ITEM_DATA_KEY, True)
        self.magic_wand_preview_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.magic_wand_preview_item.setAcceptHoverEvents(False)
        self.magic_wand_preview_item.setZValue(20)
        self.magic_wand_preview_item.hide()
        self._magic_wand_hover_pos: QPointF | None = None
        self._magic_wand_hover_seed = None
        self._magic_wand_generation = 0
        self._magic_wand_future: Future[tuple[np.ndarray, int, int] | None] | None = None
        self._magic_wand_future_seed = None
        self._magic_wand_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='magic-wand-preview',
        )
        # The worker owns only NumPy data; destruction never waits on it or
        # leaves a callback holding a deleted QWidget wrapper.
        self.destroyed.connect(
            lambda _obj=None, executor=self._magic_wand_executor:
                executor.shutdown(wait=False, cancel_futures=True)
        )
        self._magic_wand_hover_timer = QTimer(self)
        self._magic_wand_hover_timer.setSingleShot(True)
        self._magic_wand_hover_timer.setInterval(40)
        self._magic_wand_hover_timer.timeout.connect(self._apply_magic_wand_hover_preview)
        
        canvas.finish_painting.connect(self.on_finish_painting)
        canvas.finish_erasing.connect(self.on_finish_erasing)
        canvas.ctrl_relesed.connect(self.on_canvasctrl_released)
        canvas.begin_scale_tool.connect(self.on_begin_scale_tool)
        canvas.scale_tool.connect(self.on_scale_tool)
        canvas.end_scale_tool.connect(self.on_end_scale_tool)
        canvas.scalefactor_changed.connect(self.on_canvas_scalefactor_changed)
        canvas.end_create_rect.connect(self.on_end_create_rect)
        canvas.end_create_shape_fill.connect(self.fill_shape)
        canvas.magic_wand_clicked.connect(self.on_magic_wand_clicked)
        canvas.magic_wand_hover.connect(self.on_magic_wand_hover)
        canvas.magic_wand_hover_left.connect(self.clear_magic_wand_preview)
        canvas.image_layers_updated.connect(self._refresh_magic_wand_preview)

        self.currentTool: DrawToolCheckBox = None
        self.handTool = DrawToolCheckBox()
        self.handTool.setObjectName("DrawHandTool")
        self.handTool.checked.connect(self.on_use_handtool)
        self.handTool.stateChanged.connect(self.on_handchecker_changed)
        self.inpaintTool = DrawToolCheckBox()
        self.inpaintTool.setObjectName("DrawInpaintTool")
        self.inpaintTool.checked.connect(self.on_use_inpainttool)
        self.inpaintTool.stateChanged.connect(self.on_brushchecker_changed)
        self.inpaintConfigPanel = InpaintPanel()
        self.inpaintConfigPanel.thicknessChanged.connect(self.setInpaintToolWidth)
        self.inpaintConfigPanel.shapeChanged.connect(self.setInpaintShape)
        self.inpaintConfigPanel.toleranceChanged.connect(self.on_magicwand_tolerance_changed)
        self.inpaintConfigPanel.rangeChanged.connect(self.on_magicwand_range_changed)
        self.inpaintConfigPanel.fillModeChanged.connect(self.on_magicwand_fill_mode_changed)

        self.rectTool = DrawToolCheckBox()
        self.rectTool.setObjectName("DrawRectTool")
        self.rectTool.checked.connect(self.on_use_recttool)
        self.rectTool.stateChanged.connect(self.on_rectchecker_changed)
        self.rectPanel = RectPanel()
        self.rectPanel.inpaint_btn_clicked.connect(self.on_rect_inpaintbtn_clicked)
        self.rectPanel.delete_btn_clicked.connect(self.on_rect_deletebtn_clicked)
        self.rectPanel.dilate_ksize_changed.connect(self.on_rectool_ksize_changed)
        self.rectPanel.mask_changed.connect(self._update_rect_mask)
        brush_selector, rect_selector = self._inpainter_selector_rows()
        brush_selector.prompt_changed.connect(rect_selector.syncFromConfig)
        rect_selector.prompt_changed.connect(brush_selector.syncFromConfig)
        for selector_row in (brush_selector, rect_selector):
            selector_row.selection_changed.connect(self.refreshInpainterSelection)
            selector_row.config_requested.connect(
                self.inpainter_config_requested
            )

        self.penTool = DrawToolCheckBox()
        self.penTool.setObjectName("DrawPenTool")
        self.penTool.checked.connect(self.on_use_pentool)
        self.penTool.stateChanged.connect(self.on_brushchecker_changed)
        self.penConfigPanel = PenConfigPanel()
        self.penConfigPanel.thicknessChanged.connect(self.setPenToolWidth)
        self.penConfigPanel.colorChanged.connect(self.setPenToolColor)
        self.penConfigPanel.shapeChanged.connect(self.setPenShape)
        brush_tip = self.tr('Shift-click to draw a straight line. Ctrl+Shift-click constrains it horizontally or vertically.')
        self.penConfigPanel.setToolTip(brush_tip)
        self.inpaintConfigPanel.thickness_row.setToolTip(
            brush_tip + '\n' + self.tr('Hold Ctrl to accumulate brush strokes; release Ctrl to inpaint.')
        )

        self.shapeTool = DrawToolCheckBox()
        self.shapeTool.setObjectName('DrawShapeTool')
        self.shapeTool.setToolTip(self.tr('Shape Fill: left-drag to fill, right-drag to erase'))
        self.shapeTool.setAccessibleName(self.tr('Shape Fill'))
        self.shapeTool.checked.connect(self.on_use_shapetool)
        self.shapeTool.stateChanged.connect(self.on_shapechecker_changed)
        self.shapePanel = ShapeFillPanel()

        toolboxlayout = WrappingHBoxLayout()
        toolboxlayout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        toolboxlayout.addWidget(self.handTool)
        toolboxlayout.addWidget(self.inpaintTool)
        toolboxlayout.addWidget(self.penTool)
        toolboxlayout.addWidget(self.rectTool)
        toolboxlayout.addWidget(self.shapeTool)

        self.canvas.painting_pen = self.pentool_pen = \
            QPen(Qt.GlobalColor.black, 1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        self.canvas.erasing_pen = self.erasing_pen = QPen(Qt.GlobalColor.black, 1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        self.inpaint_pen = QPen(INPAINT_BRUSH_COLOR, 1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        
        # self.setPenToolWidth(10)
        # self.setPenToolColor([0, 0, 0, 127])

        self.toolConfigStackwidget = QStackedWidget()
        self.toolConfigStackwidget.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        self.toolConfigStackwidget.addWidget(self.inpaintConfigPanel)
        self.toolConfigStackwidget.addWidget(self.penConfigPanel)
        self.toolConfigStackwidget.addWidget(self.rectPanel)
        self.toolConfigStackwidget.addWidget(self.shapePanel)
        self.qwen_padding = QwenPaddingPanel(self)
        self.toolConfigStackwidget.currentChanged.connect(self._sync_padding_visibility)
        self._sync_padding_visibility()

        self.maskTransperancySlider = PaintQSlider()
        self.maskTransperancySlider.valueChanged.connect(self.canvas.setMaskTransparencyBySlider)
        masklayout = QHBoxLayout()
        masklayout.addWidget(ToolNameLabel(130, self.tr('Mask Opacity')))
        masklayout.addWidget(self.maskTransperancySlider)

        layout = QVBoxLayout(self)
        layout.addLayout(toolboxlayout)
        layout.addWidget(SeparatorWidget())
        layout.addWidget(self.toolConfigStackwidget)
        layout.addWidget(SeparatorWidget())
        layout.addLayout(masklayout)
        # A stretch keeps the tools at the top. An alignment would lay the
        # rows out at their size-hint heights and squeeze a wrapped tool row.
        layout.addStretch()

    def _inpainter_selector_rows(self) -> tuple[InpainterSelectorRow, InpainterSelectorRow]:
        return (
            self.inpaintConfigPanel.inpainter_selector,
            self.rectPanel.inpainter_selector,
        )

    def setInpainterOptions(self, options: list[str]) -> None:
        for selector_row in self._inpainter_selector_rows():
            selector_row.setOptions(options)
        self._sync_padding_visibility()

    def refreshInpainterSelection(self) -> None:
        for selector_row in self._inpainter_selector_rows():
            selector_row.syncFromConfig()
        self._sync_padding_visibility()

    def _sync_padding_visibility(self) -> None:
        panel = self.toolConfigStackwidget.currentWidget()
        visible = (
            pcfg.drawpanel.inpainter == 'qwen-image-2-1-turbo'
            and not self.handTool.isChecked()
            and panel in (self.inpaintConfigPanel, self.rectPanel)
        )
        # Keep the shared editors just before the active prompt. The stack itself
        # reserves space for the tallest tool, even when that tool is hidden.
        if visible and self.qwen_padding.parentWidget() is not panel:
            layout = panel.layout()
            layout.insertWidget(layout.indexOf(panel.inpainter_selector.prompt_panel), self.qwen_padding)
        self.qwen_padding.setVisible(visible)

    def setCurrentToolByName(self, tool_name: str):
        try:
            set_method = f'on_use_{tool_name}tool'
            set_method = getattr(self, set_method)
            set_method()
            if self.currentTool is not None:
                self.currentTool.setChecked(True)
        except:
            LOGGER.error(f'{set_method} not found in drawing panel')

    def shortcutSetCurrentToolByName(self, tool_name: str, key=None):
        if key is not None and self.canvas.handle_transform_modal_shortcut(key):
            return
        if self.isVisible():
            self.setCurrentToolByName(tool_name)

    def setShortcutTip(self, tool_name: str, shortcut: str):
        try:
            tool = f'{tool_name}Tool'
            tool: QStackedWidget = getattr(self, tool)
            tool.setToolTip(f'{shortcut}')
        except:
            LOGGER.error(f'{tool} not found in drawing panel')

    def initDLModule(self, module_manager: ModuleManager):
        self.module_manager = module_manager
        module_manager.canvas_inpaint_finished.connect(self.on_inpaint_finished)
        module_manager.canvas_inpaint_failed.connect(self.on_inpaint_failed)

    def setInpaintToolWidth(self, width):
        self.inpaint_pen.setWidthF(width)
        pcfg.drawpanel.inpainter_width = width
        if self.isVisible():
            self.setInpaintCursor()

    def setInpaintShape(self, shape: int) -> None:
        if self.currentTool is self.inpaintTool:
            if self.canvas.painting_shape != shape:
                self.canvas.reset_brush_line()
            if shape == PenShape.MagicWand and self.canvas.painting_shape != shape:
                # An accumulated Ctrl-brush stroke is not a wand selection.
                self.clearInpaintItems()
            self.canvas.painting_shape = shape
        pcfg.drawpanel.inpainter_shape = shape
        self.inpaintConfigPanel.sync_shape_controls()
        if self.isVisible():
            self.setInpaintCursor()
        self._sync_magic_wand_hover_tracking()
        self._refresh_magic_wand_preview()

    def on_magicwand_tolerance_changed(self, value: int) -> None:
        pcfg.drawpanel.magicwand_tolerance = int(value)
        self._refresh_magic_wand_preview()

    def on_magicwand_range_changed(self, value: int) -> None:
        pcfg.drawpanel.magicwand_range = int(value)
        self._refresh_magic_wand_preview()

    def on_magicwand_fill_mode_changed(self, mode: int) -> None:
        pcfg.drawpanel.magicwand_fill_mode = int(mode)
        self._refresh_magic_wand_preview()

    def on_magic_wand_clicked(self, scene_pos: QPointF, erasing: bool) -> None:
        """Select similar colors at the click and inpaint or restore that region.

        Example:
            >>> DrawingPanel.on_magic_wand_clicked.__annotations__['erasing']
            'bool'
        """
        if (
            not self.isVisible()
            or self.canvas.image_edit_mode != ImageEditMode.InpaintTool
            or self.currentTool is not self.inpaintTool
            or not self.inpaintConfigPanel.is_magic_wand()
        ):
            return
        self.clear_magic_wand_preview(clear_pos=False)
        proj = self.canvas.imgtrans_proj
        if not proj.img_valid:
            return
        pos = self.canvas.inpaintLayer.mapFromScene(scene_pos)
        x, y = int(round(pos.x())), int(round(pos.y()))
        img = proj.inpainted_array
        mask = magic_wand_mask(
            img,
            (x, y),
            self.inpaintConfigPanel.toleranceSlider.value(),
            self.inpaintConfigPanel.rangeSlider.value(),
            self.inpaintConfigPanel.fill_mode,
        )
        if mask is None or mask.size == 0 or int(mask.max()) == 0:
            return
        x1, y1, width, height = cv2.boundingRect(mask)
        x2, y2 = x1 + width, y1 + height
        crop_mask = mask[y1:y2, x1:x2]
        inpaint_rect = [x1, y1, x2, y2]
        if erasing:
            origin = proj.img_array[y1:y2, x1:x2]
            inpainted = img[y1:y2, x1:x2]
            existing = proj.mask_array[y1:y2, x1:x2]
            if existing.sum() == 0:
                return
            restore_mask = cv2.bitwise_and(crop_mask, existing)
            if restore_mask.max() == 0:
                return
            blend = (restore_mask > 0)[..., None]
            erased_img = np.where(blend, origin, inpainted)
            remaining_mask = cv2.bitwise_and(existing, cv2.bitwise_not(crop_mask))
            self.canvas.push_undo_command(
                InpaintUndoCommand(self.canvas, erased_img, remaining_mask, inpaint_rect)
            )
            return

        self.runInpaint(self._masked_draw_request(inpaint_rect, crop_mask))

    def _sync_magic_wand_hover_tracking(self) -> None:
        enabled = (
            self.isVisible()
            and self.canvas.image_edit_mode == ImageEditMode.InpaintTool
            and self.currentTool is self.inpaintTool
            and self.inpaintConfigPanel.is_magic_wand()
        )
        self.canvas.set_magic_wand_hover_tracking(enabled)
        if not enabled:
            self.clear_magic_wand_preview()

    def on_magic_wand_hover(self, scene_pos: QPointF) -> None:
        if not self.inpaintConfigPanel.is_magic_wand() or self.currentTool is not self.inpaintTool:
            self.clear_magic_wand_preview()
            return
        self._magic_wand_hover_pos = QPointF(scene_pos)
        # Wait for the pointer to settle instead of copying/repainting a full
        # page repeatedly during mouse movement.
        self._magic_wand_hover_timer.start()

    def _refresh_magic_wand_preview(self) -> None:
        self.clear_magic_wand_preview(clear_pos=False)
        if self.canvas._magic_wand_hover_enabled and self._magic_wand_hover_pos is not None:
            self._magic_wand_hover_timer.start()

    def _apply_magic_wand_hover_preview(self) -> None:
        scene_pos = self._magic_wand_hover_pos
        if (
            scene_pos is None
            or not self.canvas._magic_wand_hover_enabled
        ):
            self.clear_magic_wand_preview()
            return
        proj = self.canvas.imgtrans_proj
        if proj is None or not proj.img_valid:
            self.clear_magic_wand_preview()
            return
        pos = self.canvas.inpaintLayer.mapFromScene(scene_pos)
        x, y = int(round(pos.x())), int(round(pos.y()))
        tolerance = self.inpaintConfigPanel.toleranceSlider.value()
        radius = self.inpaintConfigPanel.rangeSlider.value()
        fill_mode = self.inpaintConfigPanel.fill_mode
        seed = (x, y, tolerance, radius, fill_mode, self._magic_wand_generation)
        if seed == self._magic_wand_hover_seed:
            return
        self.magic_wand_preview_item.hide()
        if self._magic_wand_future is not None:
            if not self._magic_wand_future.done():
                self._magic_wand_hover_timer.start()
                return
            future = self._magic_wand_future
            self._magic_wand_future = None
            if self._magic_wand_future_seed == seed:
                self._magic_wand_hover_seed = seed
                try:
                    overlay = future.result()
                except Exception:
                    LOGGER.exception('Failed to calculate magic wand preview.')
                    return
                if overlay is not None:
                    rgba, x1, y1 = overlay
                    self.magic_wand_preview_item.setPixmap(ndarray2pixmap(rgba))
                    self.magic_wand_preview_item.setPos(x1, y1)
                    self.magic_wand_preview_item.setParentItem(self.canvas.baseLayer)
                    self.magic_wand_preview_item.show()
                return
        if proj.inpainted_array is None:
            return
        # Keep one job in flight and sample the latest pointer position when
        # it finishes. Copy before dispatch so edits cannot race the worker.
        self._magic_wand_future_seed = seed
        self._magic_wand_future = self._magic_wand_executor.submit(
            _magic_wand_preview, proj.inpainted_array.copy(), seed[:5],
        )
        self._magic_wand_hover_timer.start()

    def clear_magic_wand_preview(self, clear_pos: bool = True) -> None:
        self._magic_wand_hover_timer.stop()
        self._magic_wand_generation += 1
        self._magic_wand_hover_seed = None
        if clear_pos:
            self._magic_wand_hover_pos = None
        if self.magic_wand_preview_item.scene() is not None:
            self.magic_wand_preview_item.hide()
            self.magic_wand_preview_item.setPixmap(QPixmap())
            if self.magic_wand_preview_item.parentItem() is not None:
                self.magic_wand_preview_item.setParentItem(None)

    def setPenToolWidth(self, width):
        self.pentool_pen.setWidthF(width)
        self.erasing_pen.setWidthF(width)
        pcfg.drawpanel.pentool_width = self.pentool_pen.widthF()
        if self.isVisible():
            self.setPenCursor()

    def setPenToolColor(self, color: Union[QColor, Tuple, List]):
        if not isinstance(color, QColor):
            color = QColor(*color)
        self.pentool_pen.setColor(color)
        pcfg.drawpanel.pentool_color = [color.red(), color.green(), color.blue(), color.alpha()]
        if self.isVisible():
            self.setPenCursor()
        self.penConfigPanel.colorPicker.setPickerColor(color)
        self.penConfigPanel.alphaSlider.setValue(color.alpha())

    def setPenShape(self, shape: int) -> None:
        if self.currentTool is self.penTool and self.canvas.painting_shape != shape:
            self.canvas.reset_brush_line()
        self.setPenCursor()
        self.canvas.painting_shape = shape
        pcfg.drawpanel.pentool_shape = shape

    def on_use_handtool(self) -> None:
        if self.currentTool is not None and self.currentTool != self.handTool:
            self.currentTool.setChecked(False)
        self.currentTool = self.handTool
        pcfg.drawpanel.current_tool = ImageEditMode.HandTool
        self.canvas.clear_canvas_cursor()
        self.canvas.gv.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.canvas.image_edit_mode = ImageEditMode.HandTool
        self._sync_magic_wand_hover_tracking()

    def on_use_inpainttool(self) -> None:
        if self.currentTool is not None and self.currentTool != self.inpaintTool:
            self.currentTool.setChecked(False)
        self.currentTool = self.inpaintTool
        pcfg.drawpanel.current_tool = ImageEditMode.InpaintTool
        self.canvas.image_edit_mode = ImageEditMode.InpaintTool
        self.canvas.painting_pen = self.inpaint_pen
        self.canvas.erasing_pen = self.inpaint_pen
        self.canvas.painting_shape = self.inpaintConfigPanel.shape
        self.toolConfigStackwidget.setCurrentWidget(self.inpaintConfigPanel)
        if self.isVisible():
            self.canvas.gv.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setInpaintCursor()
        self._sync_magic_wand_hover_tracking()

    def on_use_pentool(self) -> None:
        if self.currentTool is not None and self.currentTool != self.penTool:
            self.currentTool.setChecked(False)
        self.currentTool = self.penTool
        pcfg.drawpanel.current_tool = ImageEditMode.PenTool
        self.canvas.painting_pen = self.pentool_pen
        self.canvas.painting_shape = self.penConfigPanel.shape
        self.canvas.erasing_pen = self.erasing_pen
        self.canvas.image_edit_mode = ImageEditMode.PenTool
        self.toolConfigStackwidget.setCurrentWidget(self.penConfigPanel)
        if self.isVisible():
            self.canvas.gv.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setPenCursor()
        self._sync_magic_wand_hover_tracking()

    def on_use_recttool(self) -> None:
        if self.currentTool is not None and self.currentTool != self.rectTool:
            self.currentTool.setChecked(False)
        self.currentTool = self.rectTool
        pcfg.drawpanel.current_tool = ImageEditMode.RectTool
        self.toolConfigStackwidget.setCurrentWidget(self.rectPanel)
        self.canvas.gv.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.canvas.image_edit_mode = ImageEditMode.RectTool
        self.setCrossCursor()
        self._sync_magic_wand_hover_tracking()

    def on_use_shapetool(self) -> None:
        if self.currentTool is not None and self.currentTool != self.shapeTool:
            self.canvas.clear_states()
            self.currentTool.setChecked(False)
        self.currentTool = self.shapeTool
        pcfg.drawpanel.current_tool = ImageEditMode.ShapeFillTool
        self.toolConfigStackwidget.setCurrentWidget(self.shapePanel)
        self.canvas.gv.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.canvas.image_edit_mode = ImageEditMode.ShapeFillTool
        self.setCrossCursor()
        self.clearInpaintItems()

    def on_shapechecker_changed(self) -> None:
        if not self.shapeTool.isChecked():
            self.canvas.cancel_shape_fill()

    def on_brushchecker_changed(self) -> None:
        if not self.sender().isChecked():
            # A tool change ends its brush gesture, not the physical Ctrl hold.
            self.canvas.reset_brush_line()
            self.clearInpaintItems()

    def set_config(self, config: DrawPanelConfig) -> None:
        self.refreshInpainterSelection()
        self.setPenToolWidth(config.pentool_width)
        self.setPenToolColor(config.pentool_color)
        self.penConfigPanel.thicknessSlider.setValue(int(config.pentool_width))
        self.penConfigPanel.shapeCombobox.setCurrentIndex(config.pentool_shape)
        
        self.setInpaintToolWidth(config.inpainter_width)
        self.inpaintConfigPanel.thicknessSlider.setValue(int(config.inpainter_width))
        self.qwen_padding.set_padding(config.qwen_padding)
        with QSignalBlocker(self.inpaintConfigPanel.shapeCombobox):
            self.inpaintConfigPanel.shapeCombobox.setCurrentIndex(config.inpainter_shape)
        self.setInpaintShape(config.inpainter_shape)
        self.inpaintConfigPanel.toleranceSlider.setValue(config.magicwand_tolerance)
        self.inpaintConfigPanel.rangeSlider.setValue(config.magicwand_range)
        self.inpaintConfigPanel.set_fill_mode(config.magicwand_fill_mode)
        
        self.rectPanel.dilate_slider.setValue(config.recttool_dilate_ksize)
        self.rectPanel.autoChecker.setChecked(config.rectool_auto)
        self.rectPanel.methodComboBox.setCurrentIndex(config.rectool_method)
        self.rectPanel.use_mask_checker.setChecked(config.rectool_use_mask)
        self.shapePanel.shapeCombobox.setCurrentIndex(
            self.shapePanel.shapeCombobox.findData(config.shape_fill_shape)
        )
        self.shapePanel.colorPicker.setPickerColor(QColor(config.shape_fill_color))
        self.shapePanel.alphaSlider.setValue(config.shape_fill_alpha)
        self.shapePanel.borderChecker.setChecked(config.shape_border_enabled)
        self.shapePanel.set_border_width(config.shape_border_width)
        self.shapePanel.borderColorPicker.setPickerColor(QColor(config.shape_border_color))
        if config.current_tool == ImageEditMode.HandTool:
            self.handTool.setChecked(True)
        elif config.current_tool == ImageEditMode.InpaintTool:
            self.inpaintTool.setChecked(True)
        elif config.current_tool == ImageEditMode.PenTool:
            self.penTool.setChecked(True)
        elif config.current_tool == ImageEditMode.RectTool:
            self.rectTool.setChecked(True)
        elif config.current_tool == ImageEditMode.ShapeFillTool:
            self.shapeTool.setChecked(True)

    def get_pen_cursor(self, pen_color: QColor = None, pen_size = None, draw_shape=True, shape=PenShape.Circle) -> QCursor:
        cross_size = 31
        cross_len = cross_size // 4
        thickness = 3
        if pen_color is None:
            pen_color = self.pentool_pen.color()
        if pen_size is None:
            pen_size = self.pentool_pen.width()
        pen_size *= self.canvas.scale_factor
        map_size = max(cross_size+7, pen_size) if draw_shape else cross_size+7
        cursor_center = map_size // 2
        pen_radius = pen_size // 2
        pen_color.setAlpha(127)
        pen = QPen(pen_color, thickness, Qt.PenStyle.DotLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        pen.setDashPattern([3, 6])
        if pen_size < 20:
            pen.setStyle(Qt.PenStyle.SolidLine)

        cur_pixmap = QPixmap(QSizeF(map_size, map_size).toSize())
        cur_pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(cur_pixmap)
        painter.setPen(pen)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if draw_shape:
            shape_rect = QRectF(cursor_center-pen_radius + thickness, 
                                cursor_center-pen_radius + thickness, 
                                pen_size - 2*thickness, 
                                pen_size - 2*thickness)
            if shape == PenShape.Circle:
                painter.drawEllipse(shape_rect)
            elif shape == PenShape.Rectangle:
                painter.drawRect(shape_rect)
            elif shape == PenShape.MagicWand:
                pass
            else:
                raise NotImplementedError
            # elif shape == PenShape.Triangle:
                # painter.drawPolygon
        cross_left = (map_size  - 1 - cross_size) // 2 
        cross_right = map_size - cross_left

        pen = QPen(Qt.GlobalColor.white, 5, Qt.PenStyle.SolidLine)
        painter.setPen(pen)
        cross_hline0 = QLineF(cross_left, cursor_center, cross_left+cross_len, cursor_center)
        cross_hline1 = QLineF(cross_right-cross_len, cursor_center, cross_right, cursor_center)
        cross_vline0 = QLineF(cursor_center, cross_left, cursor_center, cross_left+cross_len)
        cross_vline1 = QLineF(cursor_center, cross_right-cross_len, cursor_center, cross_right)
        painter.drawLines([cross_hline0, cross_hline1, cross_vline0, cross_vline1])
        pen.setWidth(3)
        pen.setColor(Qt.GlobalColor.black)
        painter.setPen(pen)
        painter.drawLines([cross_hline0, cross_hline1, cross_vline0, cross_vline1])
        painter.end()
        return QCursor(cur_pixmap)

    def on_incre_pensize(self):
        self.scalePen(1.1)

    def on_decre_pensize(self):
        self.scalePen(0.9)
        pass

    def scalePen(self, scale_factor):
        if self.currentTool == self.penTool:
            val = self.pentool_pen.widthF()
            new_val = round(int(val * scale_factor))
            if scale_factor > 1:
                new_val = max(val+1, new_val)
            else:
                new_val = min(val-1, new_val)
            self.penConfigPanel.thicknessSlider.setValue(int(new_val))
            self.setPenToolWidth(self.penConfigPanel.thicknessSlider.value())

        elif self.currentTool == self.inpaintTool:
            if self.inpaintConfigPanel.is_magic_wand():
                return
            val = self.inpaint_pen.widthF()
            new_val = round(int(val * scale_factor))
            if scale_factor > 1:
                new_val = max(val+1, new_val)
            else:
                new_val = min(val-1, new_val)
            self.inpaintConfigPanel.thicknessSlider.setValue(int(new_val))
            self.setInpaintToolWidth(self.inpaintConfigPanel.thicknessSlider.value())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.currentTool is not None:
            self.currentTool.setChecked(False)
            self.currentTool.setChecked(True)
        self._sync_magic_wand_hover_tracking()

    def on_finish_painting(self, stroke_item: StrokeImgItem):
        stroke_item.finishPainting()
        if not self.canvas.imgtrans_proj.img_valid:
            self.canvas.removeItem(stroke_item)
            return
        if self.currentTool == self.penTool:
            rect, _, qimg = stroke_item.clip()
            if rect is not None:
                self.canvas.push_undo_command(StrokeItemUndoCommand(self.canvas.drawingLayer, rect, qimg))
            self.canvas.removeItem(stroke_item)
        elif self.currentTool == self.inpaintTool:
            self.inpaint_stroke = stroke_item
            if self.canvas.gv.ctrl_pressed:
                return
            else:
                self.runInpaint()

    def on_finish_erasing(self, stroke_item: StrokeImgItem):
        stroke_item.finishPainting()
        # inpainted-erasing logic is essentially the same as inpainting
        if self.currentTool == self.inpaintTool:
            rect, mask, _ = stroke_item.clip(mask_only=True)
            if mask is None:
                self.canvas.removeItem(stroke_item)
                return
            mask = 255 - mask
            mask_h, mask_w = mask.shape[:2]
            mask_x, mask_y = rect[0], rect[1]
            inpaint_rect = [mask_x, mask_y, mask_w + mask_x, mask_h + mask_y]
            origin = self.canvas.imgtrans_proj.img_array
            origin = origin[inpaint_rect[1]: inpaint_rect[3], inpaint_rect[0]: inpaint_rect[2]]
            inpainted = self.canvas.imgtrans_proj.inpainted_array
            inpainted = inpainted[inpaint_rect[1]: inpaint_rect[3], inpaint_rect[0]: inpaint_rect[2]]
            inpaint_mask = self.canvas.imgtrans_proj.mask_array[inpaint_rect[1]: inpaint_rect[3], inpaint_rect[0]: inpaint_rect[2]]
            # no inpainted need to be erased
            if inpaint_mask.sum() == 0:
                self.canvas.removeItem(stroke_item)
                return
            mask = cv2.bitwise_and(mask, inpaint_mask)
            inpaint_mask = np.zeros_like(inpainted)
            inpaint_mask[mask > 0] = 1
            erased_img = inpaint_mask * inpainted + (1 - inpaint_mask) * origin
            self.canvas.push_undo_command(InpaintUndoCommand(self.canvas, erased_img, mask, inpaint_rect))
            self.canvas.removeItem(stroke_item)

        elif self.currentTool == self.penTool:
            rect, _, qimg = stroke_item.clip()
            if self.canvas.erase_img_key is not None:
                self.canvas.drawingLayer.removeQImage(self.canvas.erase_img_key)
                self.canvas.erase_img_key = None
                self.canvas.stroke_img_item = None
            if rect is not None:
                self.canvas.push_undo_command(StrokeItemUndoCommand(self.canvas.drawingLayer, rect, qimg, True))
        

    def _masked_draw_request(self, edit_rect: list[int], mask: np.ndarray) -> dict:
        """Include surrounding pixels for inference while keeping rectangle edits inside the selection."""
        page = self.canvas.imgtrans_proj.inpainted_array
        draw = pcfg.drawpanel
        padding = None
        alpha_bounds = None
        if draw.inpainter == 'qwen-image-2-1-turbo':
            padding = draw.qwen_padding
            if page.shape[2:] == (4,):
                # Preserve each tool's original alpha neighborhood as RGB padding changes.
                h, w = page.shape[:2]
                alpha_bounds = (qwen_inpaint_window(edit_rect, w, h, _RECT_PADDING)
                                if self.currentTool is self.rectTool else enlarge_window(edit_rect, w, h))
        elif self.currentTool is self.rectTool:
            # Clip each side independently so even corner selections get RGB context.
            # Keep transparent neighbors outside the original alpha sampling bounds.
            padding = _RECT_PADDING
            alpha_bounds = edit_rect
        image, padded, bounds, alpha_region = inpaint_crop(page, mask, edit_rect, padding, alpha_bounds=alpha_bounds)
        request = {'img': image, 'mask': padded, 'inpaint_rect': bounds}
        if padding is not None:
            request['edit_rect'] = edit_rect
        if alpha_region is not None:
            request['alpha_region'] = alpha_region
        return request

    def runInpaint(self, inpaint_dict: dict | None = None) -> None:
        if self.currentTool is self.inpaintTool and (
            not self.isVisible()
            or self.canvas.image_edit_mode != ImageEditMode.InpaintTool
        ):
            return

        if inpaint_dict is None:
            if self.inpaint_stroke is None:
                return
            elif self.inpaint_stroke.parentItem() is None:
                logger.warning("inpainting goes wrong")
                self.clearInpaintItems()
                return
                
            rect, mask, _ = self.inpaint_stroke.clip(mask_only=True)
            if mask is None:
                self.clearInpaintItems()
                return
            x, y = rect[:2]
            height, width = mask.shape[:2]
            inpaint_dict = self._masked_draw_request([x, y, x + width, y + height], mask)

        self.canvas.image_edit_mode = ImageEditMode.NONE
        self._sync_magic_wand_hover_tracking()
        self.canvas.set_canvas_cursor(Qt.CursorShape.WaitCursor)
        self.module_manager.canvas_inpaint(inpaint_dict)

    def on_inpaint_finished(self, inpaint_dict: dict) -> None:
        inpainted = inpaint_dict['inpainted']
        inpaint_rect = inpaint_dict['inpaint_rect']
        mask_array = self.canvas.imgtrans_proj.mask_array
        mask = cv2.bitwise_or(inpaint_dict['mask'], mask_array[inpaint_rect[1]: inpaint_rect[3], inpaint_rect[0]: inpaint_rect[2]])
        self.canvas.push_undo_command(InpaintUndoCommand(self.canvas, inpainted, mask, inpaint_rect))
        self._finish_inpaint()

    def on_inpaint_failed(self) -> None:
        self._finish_inpaint()

    def _finish_inpaint(self) -> None:
        self.clearInpaintItems()
        # Completion may arrive after the user hid the drawing panel or
        # switched tools. Only restore the tool that is still active.
        if self.isVisible() and self.canvas.drawMode():
            if self.currentTool is self.inpaintTool:
                self.canvas.image_edit_mode = ImageEditMode.InpaintTool
                self.setInpaintCursor()
            elif self.currentTool is self.rectTool:
                self.canvas.image_edit_mode = ImageEditMode.RectTool
                self.setCrossCursor()
        self._sync_magic_wand_hover_tracking()

    def on_canvasctrl_released(self) -> None:
        if self.isVisible() and self.currentTool == self.inpaintTool:
            # Releasing Ctrl during a held segment must wait for mouse release.
            if self.canvas.stroke_img_item is not None and self.canvas.stroke_img_item.is_painting:
                return
            self.runInpaint()

    def on_begin_scale_tool(self, pos: QPointF):
        if self.currentTool == self.inpaintTool and self.inpaintConfigPanel.is_magic_wand():
            return
        if self.currentTool == self.penTool:
            circle_pen = QPen(self.pentool_pen)
        elif self.currentTool == self.inpaintTool:
            circle_pen = QPen(self.inpaint_pen)
        else:
            return
        pen_radius = circle_pen.widthF() / 2 * self.canvas.scale_factor
        
        r, g, b, a = circle_pen.color().getRgb()

        circle_pen.setWidth(3)
        circle_pen.setStyle(Qt.PenStyle.DashLine)
        circle_pen.setDashPattern([3, 6])
        self.scale_circle.setPen(circle_pen)
        self.scale_circle.setBrush(QBrush(QColor(r, g, b, 127)))
        self.scale_circle.setPos(pos - QPointF(pen_radius, pen_radius))
        pen_size = 2 * pen_radius
        self.scale_circle.setRect(0, 0, pen_size, pen_size)
        self.scale_tool_pos = pos - QPointF(pen_size, pen_size)
        self.scale_circle.setCursor(self.get_pen_cursor(draw_shape=False))
        self.canvas.addItem(self.scale_circle)
        
    def setCrossCursor(self) -> None:
        if not self.isVisible() or self.currentTool not in (self.rectTool, self.shapeTool):
            return
        self.canvas.set_canvas_cursor(self.get_pen_cursor(draw_shape=False))

    def on_scale_tool(self, pos: QPointF):
        if self.scale_tool_pos is None:
            return
        radius = pos.x() - self.scale_tool_pos.x()
        radius = max(min(radius, MAX_PEN_SIZE * self.canvas.scale_factor), MIN_PEN_SIZE * self.canvas.scale_factor)
        self.scale_circle.setRect(0, 0, radius, radius)

    def on_end_scale_tool(self):
        if self.scale_tool_pos is None:
            return
        circle_size = int(self.scale_circle.rect().width() / self.canvas.scale_factor)
        self.scale_tool_pos = None
        self.canvas.removeItem(self.scale_circle)

        if self.currentTool == self.penTool:
            self.setPenToolWidth(circle_size)
            self.penConfigPanel.thicknessSlider.setValue(circle_size)
            self.setPenCursor()
        elif self.currentTool == self.inpaintTool:
            self.setInpaintToolWidth(circle_size)
            self.inpaintConfigPanel.thicknessSlider.setValue(circle_size)
            self.setInpaintCursor()

    def on_canvas_scalefactor_changed(self):
        if not self.isVisible():
            return
        if self.currentTool == self.penTool:
            self.setPenCursor()
        elif self.currentTool == self.inpaintTool:
            self.setInpaintCursor()

    def setPenCursor(self) -> None:
        if not self.isVisible() or self.currentTool != self.penTool:
            return
        self.canvas.set_canvas_cursor(
            self.get_pen_cursor(shape=self.penConfigPanel.shape)
        )

    def setInpaintCursor(self) -> None:
        if not self.isVisible() or self.currentTool != self.inpaintTool:
            return
        if self.canvas.image_edit_mode == ImageEditMode.NONE:
            self.canvas.set_canvas_cursor(Qt.CursorShape.WaitCursor)
            return
        if self.inpaintConfigPanel.is_magic_wand():
            self.canvas.set_canvas_cursor(magic_wand_cursor())
            return
        self.canvas.set_canvas_cursor(
            self.get_pen_cursor(
                INPAINT_BRUSH_COLOR,
                self.inpaint_pen.width(),
                shape=self.inpaintConfigPanel.shape,
            )
        )

    def on_handchecker_changed(self) -> None:
        self.toolConfigStackwidget.setVisible(not self.handTool.isChecked())
        self._sync_padding_visibility()

    def on_end_create_rect(self, rect: QRectF, mode: int) -> None:
        if self.currentTool == self.rectTool:
            self.canvas.image_edit_mode = ImageEditMode.NONE
            img = self.canvas.imgtrans_proj.inpainted_array
            im_h, im_w = img.shape[:2]

            xyxy = [rect.x(), rect.y(), rect.x() + rect.width(), rect.y() + rect.height()]
            xyxy = np.array(xyxy)
            xyxy[[0, 2]] = np.clip(xyxy[[0, 2]], 0, im_w - 1)
            xyxy[[1, 3]] = np.clip(xyxy[[1, 3]], 0, im_h - 1)
            x1, y1, x2, y2 = xyxy.astype(np.int64)
            if y2 - y1 < 2 or x2 - x1 < 2:
                self.canvas.image_edit_mode = ImageEditMode.RectTool
                return
            if mode == 0:
                auto = self.rectPanel.auto()
                im = img[y1:y2, x1:x2]
                # Manual previews need a snapshot and masked flat fills write to
                # their crop. An immediate full edit is frozen by canvas_inpaint.
                if not auto or self.rectPanel.use_mask_checker.isChecked():
                    im = im.copy()
                self.rect_inpaint_dict = {'img': im, 'inpaint_rect': [x1, y1, x2, y2]}
                self._update_rect_mask()
                self.inpaint_mask_item.setParentItem(self.canvas.baseLayer)
                self.inpaint_mask_item.setPos(x1, y1)
                if auto:
                    self.inpaintRect(self.rect_inpaint_dict, immediate=True)
                    return
            else:   # erasing
                mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                erased = self.canvas.imgtrans_proj.img_array[y1: y2, x1: x2]
                self.canvas.push_undo_command(InpaintUndoCommand(self.canvas, erased, mask, [x1, y1, x2, y2]))
                self.canvas.image_edit_mode = ImageEditMode.RectTool
            self.setCrossCursor()

    def fill_shape(self, rect: QRectF, erasing: bool = False) -> None:
        """Commit one filled or erased shape to the existing drawing history.

        >>> DrawingPanel.fill_shape.__annotations__['rect']
        'QRectF'
        """
        if not self.canvas.imgtrans_proj.img_valid:
            return
        rect = rect.normalized()
        bounds = rect.intersected(self.canvas.baseLayer.rect()).toAlignedRect()
        if rect.isEmpty() or bounds.isEmpty():
            return
        config = pcfg.drawpanel
        color = QColor(config.shape_fill_color)
        # Match the pen eraser: fill opacity does not weaken erasing.
        color.setAlpha(255 if erasing else config.shape_fill_alpha)
        # Erasing clears the whole shape, so the border only applies to fills.
        border = not erasing and config.shape_border_enabled
        if color.alpha() == 0 and not border:
            return
        image = shape_fill_image(
            rect, bounds, config.shape_fill_shape, color,
            config.shape_border_width if border else 0, QColor(config.shape_border_color),
        )
        command = StrokeItemUndoCommand(
            self.canvas.drawingLayer, bounds.getRect(), image, erasing,
        )
        command.setText(self.tr('Shape Erase') if erasing else self.tr('Shape Fill'))
        self.canvas.push_undo_command(command)

    def _update_rect_mask(self) -> None:
        if self.rect_inpaint_dict is None:
            return
        request = self.rect_inpaint_dict
        x1, y1, x2, y2 = request['inpaint_rect']
        use_mask = self.rectPanel.use_mask_checker.isChecked()
        method = get_maskseg_method() if use_mask else region_mask
        self.inpaint_mask_array, balloon_mask, info = method(
            request['img'], mask=self.canvas.imgtrans_proj.mask_array[y1:y2, x1:x2],
        )
        request.update(use_mask=use_mask, need_inpaint=info['need_inpaint'],
                       bground_rgb=info['bground_rgb'], ballon_mask=balloon_mask)
        self._update_rect_mask_preview()

    def inpaintRect(self, inpaint_dict: dict, *, immediate: bool = False) -> None:
        # Consume the selection before dispatch. Space can repeat while the
        # preview is still visible, including during module preparation.
        self.rect_inpaint_dict = None
        self.inpaint_mask_array = None
        img = inpaint_dict['img']
        mask = inpaint_dict['mask']
        inpainter = pcfg.drawpanel.inpainter
        # A masked rectangle is a hard crop, including for the alpha sampler.
        # Transparent pixels outside it must not erase an opaque selection.
        full_local_rect = not inpaint_dict['use_mask'] and inpainter != LLM_INPAINT_KEY
        flat_fill = (inpaint_dict['use_mask'] and not inpaint_dict['need_inpaint']
                     and pcfg.module.check_need_inpaint and not is_promptable_inpainter(inpainter))
        if not immediate and (full_local_rect or flat_fill):
            page = self.canvas.imgtrans_proj.inpainted_array
            x1, y1, x2, y2 = inpaint_dict['inpaint_rect']
            if not np.array_equal(img, page[y1:y2, x1:x2]):
                LOGGER.info('Draw inpaint result discarded: source image changed, rectangle=%s',
                            inpaint_dict['inpaint_rect'])
                self._finish_inpaint()
                return
        if full_local_rect:
            # The staged mask covers the rectangle. Forwarding use_mask=False
            # would make the worker mask the surrounding context as well.
            self.runInpaint(inpaint_dict=self._masked_draw_request(inpaint_dict['inpaint_rect'], mask))
        elif flat_fill:
            bground_rgb = inpaint_dict['bground_rgb']
            ballon_mask = inpaint_dict['ballon_mask']
            bg_pixel_value = [bground_rgb[ii] for ii in range(3)]
            balloon_areas = np.where(ballon_mask > 0)
            if len(img.shape) == 3 and img.shape[2] == 4:
                avg_alpha = np.mean(img[balloon_areas][..., 3])
                avg_alpha = 0 if avg_alpha < 127 else avg_alpha
                bg_pixel_value.append(avg_alpha)
            bg_pixel_value = np.array(np.round(bg_pixel_value), dtype=np.uint8)
            img[balloon_areas] = bg_pixel_value
            self.canvas.push_undo_command(InpaintUndoCommand(self.canvas, img, mask, inpaint_dict['inpaint_rect'], merge_existing_mask=True))
            LOGGER.info('Draw inpaint completed: background fill, rectangle=%s, use_mask=True',
                        inpaint_dict['inpaint_rect'])
            self._finish_inpaint()
        else:
            self.runInpaint(inpaint_dict=inpaint_dict)

    def on_rect_inpaintbtn_clicked(self) -> None:
        if self.rect_inpaint_dict is not None:
            self.inpaintRect(self.rect_inpaint_dict)

    def on_rect_deletebtn_clicked(self) -> None:
        self._finish_inpaint()

    def on_rectool_ksize_changed(self) -> None:
        pcfg.drawpanel.recttool_dilate_ksize = self.rectPanel.dilate_slider.value()
        self._update_rect_mask_preview()

    def _update_rect_mask_preview(self) -> None:
        if self.rect_inpaint_dict is None or self.inpaint_mask_array is None:
            return
        mask = self.inpaint_mask_array
        if self.rect_inpaint_dict['use_mask']:
            mask = self.rectPanel.post_process_mask(mask)
            user_preview_mask = np.zeros((*mask.shape, 4), dtype=np.uint8)
            user_preview_mask[:, :, [0, 2, 3]] = mask[:, :, np.newaxis] // 2
            preview = ndarray2pixmap(user_preview_mask)
        else:
            # A full rectangle needs only a solid overlay, even on large pages.
            preview = QPixmap(mask.shape[1], mask.shape[0])
            preview.fill(INPAINT_BRUSH_COLOR)
        self.rect_inpaint_dict['mask'] = mask
        self.inpaint_mask_item.setPixmap(preview)

    def on_rectchecker_changed(self):
        if not self.rectTool.isChecked():
            self.clearInpaintItems()

    def hideEvent(self, e) -> None:
        self.canvas.reset_brush_line()
        self.canvas.cancel_shape_fill()
        self.canvas.set_magic_wand_hover_tracking(False)
        self.clear_magic_wand_preview()
        self.clearInpaintItems()
        return super().hideEvent(e)

    def clearInpaintItems(self) -> None:

        self.rect_inpaint_dict = None
        self.inpaint_mask_array = None
        if self.inpaint_mask_item is not None:
            if self.inpaint_mask_item.scene() == self.canvas:
                self.canvas.removeItem(self.inpaint_mask_item)
            
        if self.inpaint_stroke is not None:
            if self.inpaint_stroke.scene() == self.canvas:
                self.canvas.removeItem(self.inpaint_stroke)
            self.inpaint_stroke = None
        self._sync_magic_wand_hover_tracking()

    def handle_page_changed(self) -> None:
        self.clear_magic_wand_preview()
        self._finish_inpaint()
