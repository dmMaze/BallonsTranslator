"""The current page as it was before editing, shown beside the page being edited."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QPainter, QPixmap, QResizeEvent, QShowEvent, QWheelEvent
from qtpy.QtWidgets import (
    QApplication,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QSplitter,
    QWidget,
)

from .misc import ndarray2pixmap

if TYPE_CHECKING:
    from .canvas import Canvas


class OriginalPageView(QGraphicsView):
    """Show the current page as it came, at the editor's zoom and scroll position.

    It is read-only and shows the original image only: no text, mask or
    drawing. Canvas scales its page inside the scene (the base layer's
    scale and a matching scene rectangle), so this view scales its picture
    the same way and takes the same scene rectangle; equal scroll bar
    values then show the same part of the page. Scrolling either view
    moves the other, and Ctrl with the wheel zooms the editor. While
    hidden it does no work, and it catches up when shown.

    >>> OriginalPageView.__name__
    'OriginalPageView'
    """

    def __init__(self, canvas: 'Canvas', parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.canvas = canvas
        self.setObjectName('OriginalPageView')
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._picture = QGraphicsPixmapItem()
        self._picture.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._picture)
        # The page shown. Holding it keeps the identity check in showPage sound.
        self._page: Optional[np.ndarray] = None
        self._syncing = False
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        # The editor's scroll bars stand for both views. Bars here would sit
        # beside the divider between the two pages and look like its own.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(80)
        self.caption = QLabel(self.tr('Original'), self)
        self.caption.setObjectName('OriginalPageCaption')

        canvas.sceneRectChanged.connect(self.followScale)
        canvas.image_layers_updated.connect(self.showPage)
        for theirs, mine in (
            (canvas.gv.horizontalScrollBar(), self.horizontalScrollBar()),
            (canvas.gv.verticalScrollBar(), self.verticalScrollBar()),
        ):
            theirs.valueChanged.connect(self.followScroll)
            theirs.rangeChanged.connect(self.followScroll)
            mine.valueChanged.connect(self.leadScroll)

    def showPage(self, *_args) -> None:
        """Show the editor's current page; a page already shown is not converted again."""
        if not self.isVisible():
            return
        project = self.canvas.imgtrans_proj
        page = project.img_array if project.img_valid else None
        if page is not self._page:
            self._page = page
            self._picture.setPixmap(QPixmap() if page is None else ndarray2pixmap(page))
        self.followScale()

    def followScale(self, *_args) -> None:
        """Be as large as the editor shows its page."""
        if not self.isVisible():
            return
        if self._picture.scale() != self.canvas.scale_factor:
            self._picture.setScale(self.canvas.scale_factor)
        self._scene.setSceneRect(self.canvas.sceneRect())
        self.followScroll()
        # After a zoom the editor's scroll range changes a moment later.
        QTimer.singleShot(0, self.followScroll)

    def followScroll(self, *_args) -> None:
        """Show the part of the page the editor shows."""
        if self._syncing or not self.isVisible():
            return
        view = self.canvas.gv
        self._syncing = True
        try:
            self.horizontalScrollBar().setValue(view.horizontalScrollBar().value())
            self.verticalScrollBar().setValue(view.verticalScrollBar().value())
        finally:
            self._syncing = False

    def leadScroll(self, *_args) -> None:
        """Scrolled or dragged here: the editor shows the same part."""
        if self._syncing or not self.isVisible():
            return
        view = self.canvas.gv
        self._syncing = True
        try:
            view.horizontalScrollBar().setValue(self.horizontalScrollBar().value())
            view.verticalScrollBar().setValue(self.verticalScrollBar().value())
        finally:
            self._syncing = False

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            # Zoom the editor, as over its own view; this view follows.
            view = self.canvas.gv
            signal = view.scale_up_signal if event.angleDelta().y() > 0 else view.scale_down_signal
            signal.emit()
            return
        super().wheelEvent(event)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.showPage()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        # Sized here, once the stylesheet's padding applies, then placed at
        # the top right, clear of the editor's labels in the middle.
        self.caption.adjustSize()
        margin = 8
        self.caption.move(max(margin, self.viewport().width() - self.caption.width() - margin), margin)


class SideBySideSplitter(QSplitter):
    """Hold the page being edited and, when asked for, the original page beside it.

    It stands where the page view stood in the window's splitter, so side
    panels and the window resize the two pages together and their share
    of the room stays as it was. The share starts at half and half each
    time the original is shown. The divider between them can be dragged,
    and with Shift held it stops at a third, half or two thirds. The
    original cannot be dragged shut; it is switched off from the View menu.

    >>> SideBySideSplitter.SHARE_STOPS
    (0.3333333333333333, 0.5, 0.6666666666666666)
    """

    SHARE_STOPS = (1 / 3, 1 / 2, 2 / 3)

    def __init__(self, page_view: QWidget, original_view: OriginalPageView, parent: Optional[QWidget] = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setObjectName('SideBySideSplitter')
        self.setChildrenCollapsible(False)
        self.page_view = page_view
        self.original_view = original_view
        self.addWidget(page_view)
        self.addWidget(original_view)
        original_view.hide()
        self._original_share = 0.5
        self.splitterMoved.connect(self.onDividerMoved)

    def setOriginalSide(self, side: str) -> None:
        """Show the original left or right of the page being edited, or hide it with 'off'."""
        if side not in ('left', 'right'):
            self.original_view.hide()
            return
        # Moves the view if it is in the splitter already.
        self.insertWidget(0 if side == 'left' else 1, self.original_view)
        if self.original_view.isHidden():
            self._original_share = 0.5
            self.original_view.show()
        self._applyShare()

    def _applyShare(self) -> None:
        # Before the first layout the sizes are 0; they then act as proportions.
        total = sum(self.sizes()) or 1000
        original = round(total * self._original_share)
        sizes = [0, 0]
        sizes[self.indexOf(self.original_view)] = original
        sizes[self.indexOf(self.page_view)] = total - original
        self.setSizes(sizes)

    def onDividerMoved(self, _position: int, _index: int) -> None:
        sizes = self.sizes()
        total = sum(sizes)
        if total <= 0 or self.original_view.isHidden():
            return
        share = sizes[self.indexOf(self.original_view)] / total
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._original_share = min(self.SHARE_STOPS, key=lambda stop: abs(stop - share))
            # setSizes does not emit splitterMoved, so this does not recurse.
            self._applyShare()
        else:
            self._original_share = share
