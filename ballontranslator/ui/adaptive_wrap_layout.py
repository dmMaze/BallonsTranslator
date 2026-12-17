"""Height-for-width wrapping layouts for indivisible UI control units."""

from __future__ import annotations

from itertools import combinations
from typing import NamedTuple, Optional, Sequence

from qtpy.QtCore import QRect, QSize, Qt
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLayout,
    QLayoutItem,
    QSizePolicy,
    QStackedLayout,
    QStyle,
    QVBoxLayout,
    QWidget,
)


def _pack_preferred_widths(
    preferred_widths: Sequence[int],
    available_width: int,
    spacing: int,
) -> list[tuple[int, ...]]:
    """Return greedy rows of indexes without splitting an atomic item.

    An over-wide item occupies a row by itself; geometry assignment later gives
    it the available width instead of allowing horizontal overflow.

    >>> _pack_preferred_widths([40, 30, 50], 75, 5)
    [(0, 1), (2,)]
    >>> _pack_preferred_widths([100, 20], 60, 5)
    [(0,), (1,)]
    """
    available_width = max(0, int(available_width))
    spacing = max(0, int(spacing))
    rows = []
    row = []
    used_width = 0
    for index, preferred_width in enumerate(preferred_widths):
        preferred_width = max(0, int(preferred_width))
        next_width = (
            preferred_width
            if not row
            else used_width + spacing + preferred_width
        )
        if row and next_width > available_width:
            rows.append(tuple(row))
            row = [index]
            used_width = preferred_width
        else:
            row.append(index)
            used_width = next_width
    if row:
        rows.append(tuple(row))
    return rows


def _balanced_rows(
    widths: Sequence[int],
    available_width: int,
    spacing: int,
) -> list[tuple[int, ...]]:
    """Return as few rows as greedy packing needs, with the widest row as narrow as possible.

    Greedy packing can leave one small item alone on the last row. For the
    same number of rows, breaking earlier evens the rows out; of equally
    wide choices, earlier rows keep more items. Rows hold a handful of
    controls, so trying every break is cheap.

    >>> _balanced_rows([92, 82, 80, 45], 285, 12)
    [(0, 1), (2, 3)]
    >>> _balanced_rows([92, 82, 80, 45], 400, 12)
    [(0, 1, 2, 3)]
    """
    count = len(widths)
    row_count = len(_pack_preferred_widths(widths, available_width, spacing))
    if row_count <= 1:
        return [tuple(range(count))]

    def bounds(cuts: tuple[int, ...]) -> list[tuple[int, int]]:
        return list(zip((0,) + cuts, cuts + (count,)))

    def row_width(start: int, end: int) -> int:
        return sum(widths[start:end]) + spacing * (end - start - 1)

    best = min(
        combinations(range(1, count), row_count - 1),
        key=lambda cuts: (
            max(row_width(start, end) for start, end in bounds(cuts)),
            [-cut for cut in cuts],
        ),
    )
    return [tuple(range(start, end)) for start, end in bounds(best)]


def _wrapped_row_widths(
    minimums: Sequence[int],
    hints: Sequence[int],
    maximums: Sequence[int],
    weights: Sequence[int],
    available_width: int,
) -> list[int]:
    """Share one wrapped row's width among its items.

    Every item gets its minimum, then the rest brings items toward their
    size hints in equal shares. Whatever is left after that goes to the
    items with a weight (a stretch factor, or 1 for an expanding item), in
    proportion and up to their maximum widths.

    >>> _wrapped_row_widths([20, 20], [50, 30], [100, 100], [0, 1], 120)
    [50, 70]
    >>> _wrapped_row_widths([20, 20], [50, 30], [100, 100], [0, 0], 60)
    [30, 30]
    """
    widths = list(minimums)
    spare = max(0, available_width - sum(widths))
    needs = [max(0, hint - width) for hint, width in zip(hints, widths)]
    waiting = len(widths)
    # Smallest needs first, so a share one item cannot use passes to the rest.
    for index in sorted(range(len(widths)), key=needs.__getitem__):
        given = min(needs[index], spare // waiting)
        widths[index] += given
        spare -= given
        waiting -= 1
    total_weight = sum(weights)
    if spare and total_weight:
        for index, weight in enumerate(weights):
            if weight:
                room = max(0, maximums[index] - widths[index])
                widths[index] += min(room, spare * weight // total_weight)
    return widths


class AdaptiveWrapLayout(QLayout):
    """Height-for-width layout that never splits an atomic control unit.

    The layout owns only ``QLayoutItem`` objects and changes only their
    geometries. It never reparents or recreates widgets.

    >>> _pack_preferred_widths([30, 30, 30], 65, 5)
    [(0, 1), (2,)]
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        horizontal_spacing: int = -1,
        vertical_spacing: int = -1,
    ) -> None:
        super().__init__(parent)
        self._items = []
        self._horizontal_spacing = horizontal_spacing
        self._vertical_spacing = vertical_spacing

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def hasHeightForWidth(self) -> bool:
        return True

    def _style_spacing(self, horizontal: bool) -> int:
        explicit = (
            self._horizontal_spacing if horizontal else self._vertical_spacing
        )
        if explicit >= 0:
            return explicit
        inherited = self.spacing()
        if inherited >= 0:
            return inherited
        parent = self.parentWidget()
        if parent is not None:
            metric_name = (
                'PM_LayoutHorizontalSpacing'
                if horizontal
                else 'PM_LayoutVerticalSpacing'
            )
            pixel_metrics = getattr(QStyle, 'PixelMetric', QStyle)
            metric = getattr(pixel_metrics, metric_name)
            value = parent.style().pixelMetric(metric)
            if value >= 0:
                return value
        return 6

    def horizontalSpacing(self) -> int:
        return self._style_spacing(True)

    def verticalSpacing(self) -> int:
        return self._style_spacing(False)

    @staticmethod
    def _item_height(item: QLayoutItem, width: int) -> int:
        if item.hasHeightForWidth():
            height = item.heightForWidth(width)
        else:
            height = item.sizeHint().height()
        return max(item.minimumSize().height(), height)

    def _visible_items(self) -> list[QLayoutItem]:
        return [item for item in self._items if not item.isEmpty()]

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        left, top, right, bottom = self.getContentsMargins()
        content_x = rect.x() + left
        content_y = rect.y() + top
        available_width = max(0, rect.width() - left - right)
        items = self._visible_items()
        if not items:
            return top + bottom

        horizontal_spacing = self.horizontalSpacing()
        vertical_spacing = self.verticalSpacing()
        preferred_widths = [
            max(item.minimumSize().width(), item.sizeHint().width())
            for item in items
        ]
        rows = _pack_preferred_widths(
            preferred_widths, available_width, horizontal_spacing
        )

        y = content_y
        for row_index, row in enumerate(rows):
            widths = [
                min(preferred_widths[index], available_width)
                for index in row
            ]
            expanding = [
                position
                for position, index in enumerate(row)
                if items[index].widget() is not None
                and items[index].widget().sizePolicy().horizontalPolicy()
                in (
                    QSizePolicy.Policy.Expanding,
                    QSizePolicy.Policy.MinimumExpanding,
                )
            ]
            spare_width = max(
                0,
                available_width
                - sum(widths)
                - horizontal_spacing * (len(row) - 1),
            )
            if expanding and spare_width:
                extra, remainder = divmod(spare_width, len(expanding))
                for offset, position in enumerate(expanding):
                    widths[position] += extra + (offset < remainder)
            heights = [
                self._item_height(items[index], width)
                for index, width in zip(row, widths)
            ]
            row_height = max(heights, default=0)
            x = content_x
            for index, width in zip(row, widths):
                if not test_only:
                    items[index].setGeometry(
                        QRect(x, y, width, row_height)
                    )
                x += width + horizontal_spacing
            y += row_height
            if row_index + 1 < len(rows):
                y += vertical_spacing
        return (y - rect.y()) + bottom

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, max(0, width), 0), True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def minimumSize(self) -> QSize:
        items = self._visible_items()
        left, top, right, bottom = self.getContentsMargins()
        width = max(
            (item.minimumSize().width() for item in items),
            default=0,
        )
        width += left + right
        return QSize(width, self.heightForWidth(width))

    def sizeHint(self) -> QSize:
        items = self._visible_items()
        left, _top, right, _bottom = self.getContentsMargins()
        spacing = self.horizontalSpacing()
        width = sum(
            max(item.minimumSize().width(), item.sizeHint().width())
            for item in items
        )
        if items:
            width += spacing * (len(items) - 1)
        width += left + right
        return QSize(width, self.heightForWidth(width))


class _RowItem(NamedTuple):
    """An item of a ``WrappingHBoxLayout`` with the sizes it had when cached."""

    item: QLayoutItem
    minimum: QSize
    hint: QSize
    maximum_width: int
    weight: int  # its stretch factor, or 1 if it expands without one


class WrappingHBoxLayout(QHBoxLayout):
    """A ``QHBoxLayout`` that moves items to further rows when they cannot fit.

    While every item fits at its minimum width this is an ordinary
    ``QHBoxLayout``: Qt places the items, so stretch factors, alignment
    and the look at existing widths stay exactly as they were. Narrower
    than that, the items are broken into rows instead of being squeezed
    on top of each other. A nested layout moves as one item and is never
    split. The minimum width is that of the widest item, and the extra
    height comes through height-for-width, so the parent layout must not
    pin this row to its size hint (an alignment on the parent does that).

    In wrapped rows, horizontal centring and right alignment are kept
    and spacer items are dropped.

    >>> _balanced_rows([60, 60, 30], 130, 5)
    [(0,), (1, 2)]
    """

    def __init__(self, row_spacing: int = 4) -> None:
        super().__init__()
        self._row_spacing = row_spacing
        self._items: Optional[list[_RowItem]] = None

    def invalidate(self) -> None:
        # The items' sizes are cached like QBoxLayout's own. Asking the
        # items at other times, such as while a parent is reparented and
        # restyled, makes some widgets (QCheckBox) keep a size hint from
        # the wrong style.
        self._items = None
        super().invalidate()

    def _row_items(self) -> list[_RowItem]:
        if self._items is None:
            self._items = []
            for index in range(self.count()):
                item = self.itemAt(index)
                if item.isEmpty():
                    continue
                expanding = bool(item.expandingDirections() & Qt.Orientation.Horizontal)
                self._items.append(_RowItem(
                    item,
                    item.minimumSize(),
                    item.sizeHint(),
                    item.maximumSize().width(),
                    self.stretch(index) or int(expanding),
                ))
        return self._items

    def single_row_minimum_width(self) -> int:
        """Return the narrowest width at which every item fits in one row."""
        return super().minimumSize().width()

    def _fits_in_one_row(self, width: int) -> bool:
        return width >= self.single_row_minimum_width()

    def _item_spacing(self) -> int:
        spacing = self.spacing()
        # A negative value means Qt picks spacing per pair of controls,
        # which only applies inside one QBoxLayout row.
        return spacing if spacing >= 0 else 6

    def minimumSize(self) -> QSize:
        one_row = super().minimumSize()
        widest = max((row_item.minimum.width() for row_item in self._row_items()), default=0)
        left, _top, right, _bottom = self.getContentsMargins()
        return QSize(min(one_row.width(), widest + left + right), one_row.height())

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        if not self._fits_in_one_row(width):
            return self._layout_rows(QRect(0, 0, width, 0), apply=False)
        if super().hasHeightForWidth():
            return super().heightForWidth(width)
        return self.sizeHint().height()

    def setGeometry(self, rect: QRect) -> None:
        if self._fits_in_one_row(rect.width()):
            super().setGeometry(rect)
            return
        # Record the rectangle as every layout does, but skip QBoxLayout's
        # one-row placement: its alignment would squeeze the rows to the
        # one-row height.
        QLayout.setGeometry(self, rect)
        self._layout_rows(rect, apply=True)

    def _layout_rows(self, rect: QRect, apply: bool) -> int:
        """Place the items in balanced rows within ``rect`` and return the height used."""
        left, top, right, bottom = self.getContentsMargins()
        available_width = max(0, rect.width() - left - right)
        items = self._row_items()
        spacing = self._item_spacing()
        rows = _balanced_rows(
            [row_item.minimum.width() for row_item in items],
            available_width,
            spacing,
        )
        alignment = self.alignment()
        y = rect.y() + top
        for row_index, row in enumerate(rows):
            row_items = [items[index] for index in row]
            row_width = available_width - spacing * (len(row) - 1)
            widths = _wrapped_row_widths(
                [row_item.minimum.width() for row_item in row_items],
                [row_item.hint.width() for row_item in row_items],
                [row_item.maximum_width for row_item in row_items],
                [row_item.weight for row_item in row_items],
                row_width,
            )
            row_height = max(
                (
                    max(row_item.minimum.height(), row_item.hint.height())
                    if not row_item.item.hasHeightForWidth()
                    else AdaptiveWrapLayout._item_height(row_item.item, width)
                    for row_item, width in zip(row_items, widths)
                ),
                default=0,
            )
            spare = max(0, row_width - sum(widths))
            x = rect.x() + left
            if alignment & Qt.AlignmentFlag.AlignHCenter:
                x += spare // 2
            elif alignment & Qt.AlignmentFlag.AlignRight:
                x += spare
            for row_item, width in zip(row_items, widths):
                if apply:
                    row_item.item.setGeometry(QRect(x, y, width, row_height))
                x += width + spacing
            y += row_height
            if row_index + 1 < len(rows):
                y += self._row_spacing
        return y - rect.y() + bottom


def unwrapped_minimum_width(widget: QWidget) -> int:
    """Return the narrowest width at which no ``WrappingHBoxLayout`` in ``widget`` wraps.

    Only layouts are read: each row's own single-row minimum and the
    margins around it. Widgets are not asked for sizes, so this is safe
    while the window is still being built and styled. Rows are found
    through vertical box and stacked layouts, which give every item their
    full width less margins; rows behind any other kind of layout are not
    counted. All pages of a stacked layout count, as they do for its
    minimum size. Returns 0 when no row is found.
    """
    layout = widget.layout()
    if layout is None:
        return 0
    width = _unwrapped_layout_width(layout)
    if not width:
        return 0
    margins = widget.contentsMargins()
    return width + margins.left() + margins.right()


def _unwrapped_layout_width(layout: QLayout) -> int:
    if isinstance(layout, WrappingHBoxLayout):
        return layout.single_row_minimum_width()
    stacked = isinstance(layout, QStackedLayout)
    if not stacked and not isinstance(layout, QVBoxLayout):
        return 0
    widest = 0
    for index in range(layout.count()):
        item = layout.itemAt(index)
        if item.layout() is not None:
            widest = max(widest, _unwrapped_layout_width(item.layout()))
        elif item.widget() is not None and (stacked or not item.isEmpty()):
            widest = max(widest, unwrapped_minimum_width(item.widget()))
    if not widest or stacked:
        # A stacked layout gives its pages its whole rectangle.
        return widest
    left, _top, right, _bottom = layout.getContentsMargins()
    return widest + left + right
