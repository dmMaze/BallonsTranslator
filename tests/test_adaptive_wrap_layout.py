import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QEvent, QRect, Qt
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ballontranslator.ui.adaptive_wrap_layout import (
    AdaptiveWrapLayout,
    WrappingHBoxLayout,
    _balanced_rows,
    unwrapped_minimum_width,
)
from ballontranslator.ui.text_engine.formatting.advanced import _atomic_unit


class AdaptiveWrapLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_expanding_units_fill_available_row_width(self):
        host = QWidget()
        layout = AdaptiveWrapLayout(
            host, horizontal_spacing=5, vertical_spacing=5
        )
        first = _atomic_unit(host, QLabel('First'))
        second = _atomic_unit(host, QLabel('Second'))
        layout.addWidget(first)
        layout.addWidget(second)

        layout.setGeometry(QRect(0, 0, 300, 40))

        self.assertEqual(second.geometry().right(), layout.contentsRect().right())


def _overlapping_pairs(widgets):
    rects = [widget.geometry() for widget in widgets if widget.isVisible()]
    return [
        (first, second)
        for index, first in enumerate(rects)
        for second in rects[index + 1:]
        if first.intersects(second)
    ]


class WrappingHBoxLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _row(self, layout_class):
        """A row like the text panel's: a stretched box, a group kept together, a button.

        The host is a child widget, as the panels are, so it can be given
        less than its minimum width; a window would refuse.
        """
        window = QWidget()
        host = QWidget(window)
        outer = QVBoxLayout(host)
        outer.setContentsMargins(0, 0, 0, 0)
        row = layout_class()
        row.setSpacing(7)
        row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box = QComboBox(host)
        box.addItems(['A rather long entry for a combo box'])
        box.setMinimumWidth(80)
        group = QHBoxLayout()
        group.setSpacing(3)
        group.setContentsMargins(0, 0, 0, 0)
        label = QLabel('Label', host)
        button = QPushButton('Button', host)
        group.addWidget(label)
        group.addWidget(button)
        tail = QPushButton('Another button', host)
        for widget in (label, button, tail):
            # Like the stylesheet's min-width: a fixed row cannot squeeze these.
            widget.setMinimumWidth(widget.sizeHint().width())
        row.addWidget(box, 1)
        row.addLayout(group)
        row.addWidget(tail)
        outer.addLayout(row)
        outer.addStretch()
        window.resize(1000, 400)
        window.show()
        self.addCleanup(window.deleteLater)
        return host, row, [box, label, button, tail]

    def _resize(self, host, width):
        host.setGeometry(0, 0, width, 400)
        host.layout().activate()
        self.app.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        self.app.processEvents()

    def test_a_row_that_fits_is_laid_out_exactly_as_qhboxlayout(self):
        plain_host, plain_row, plain = self._row(QHBoxLayout)
        wrapping_host, wrapping_row, wrapping = self._row(WrappingHBoxLayout)
        single_row = wrapping_row.single_row_minimum_width()
        self.assertEqual(single_row, plain_row.minimumSize().width())

        for width in (single_row, single_row + 37, 900):
            self._resize(plain_host, width)
            self._resize(wrapping_host, width)
            self.assertEqual(
                [widget.geometry() for widget in wrapping],
                [widget.geometry() for widget in plain],
                f'at {width} pixels',
            )

    def test_a_row_too_narrow_for_one_line_wraps_instead_of_overlapping(self):
        plain_host, _plain_row, plain = self._row(QHBoxLayout)
        host, row, widgets = self._row(WrappingHBoxLayout)
        narrow = row.single_row_minimum_width() - 60
        one_row_height = row.heightForWidth(900)

        self._resize(plain_host, narrow)
        self._resize(host, narrow)

        self.assertTrue(_overlapping_pairs(plain), 'a fixed row overlaps when too narrow')
        self.assertEqual(_overlapping_pairs(widgets), [])
        self.assertGreater(row.heightForWidth(narrow), one_row_height)
        # The label and its button were grouped, so they stay on one line.
        self.assertEqual(widgets[1].geometry().center().y(), widgets[2].geometry().center().y())
        # It can be as narrow as its widest item.
        self.assertEqual(
            row.minimumSize().width(),
            max(row.itemAt(index).minimumSize().width() for index in range(row.count())),
        )

    def test_the_minimum_width_is_measured_again_after_invalidation(self):
        host, row, widgets = self._row(WrappingHBoxLayout)
        before = row.minimumSize().width()
        widgets[3].setMinimumWidth(before + 50)
        row.invalidate()
        self.assertEqual(row.minimumSize().width(), before + 50)

    def test_balanced_rows_avoid_a_lone_item_on_the_last_row(self):
        self.assertEqual(_balanced_rows([92, 82, 80, 45], 285, 12), [(0, 1), (2, 3)])
        self.assertEqual(_balanced_rows([92, 82, 80, 45], 400, 12), [(0, 1, 2, 3)])
        self.assertEqual(_balanced_rows([80, 80, 80], 200, 6), [(0, 1), (2,)])
        self.assertEqual(_balanced_rows([80, 80, 80], 50, 6), [(0,), (1,), (2,)])

    def test_unwrapped_width_follows_vertical_and_stacked_layouts(self):
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(5, 0, 7, 0)
        row = WrappingHBoxLayout()
        row.addWidget(QPushButton('One button', page))
        row.addWidget(QPushButton('Two buttons', page))
        page_layout.addLayout(row)
        hidden_row_host = QWidget(page)
        hidden_row_host.hide()
        hidden_row = WrappingHBoxLayout(row_spacing=4)
        hidden_row_host.setLayout(hidden_row)
        hidden_row.addWidget(QPushButton('A much wider button than the others', hidden_row_host))
        page_layout.addWidget(hidden_row_host)
        beside = QHBoxLayout()
        beside_row = WrappingHBoxLayout()
        beside_row.addWidget(QPushButton('Behind a horizontal layout, not counted', page))
        beside.addLayout(beside_row)
        page_layout.addLayout(beside)

        other_page = QWidget()
        QVBoxLayout(other_page).setContentsMargins(0, 0, 0, 0)
        stack = QStackedWidget()
        stack.addWidget(other_page)
        stack.addWidget(page)
        self.addCleanup(stack.deleteLater)

        expected = row.single_row_minimum_width() + 5 + 7
        self.assertEqual(unwrapped_minimum_width(page), expected)
        # Every page of a stacked layout counts, with no margins of its own.
        self.assertEqual(unwrapped_minimum_width(stack), expected)
        self.assertEqual(unwrapped_minimum_width(other_page), 0)


if __name__ == '__main__':
    unittest.main()
