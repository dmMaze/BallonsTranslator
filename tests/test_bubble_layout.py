import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from typing import Optional
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
from shapely.geometry import LinearRing
from qtpy.QtCore import QCoreApplication, QEvent, QPointF, QRectF, Qt, QTextBoundaryFinder
from qtpy.QtGui import (
    QAbstractTextDocumentLayout, QColor, QFont, QFontInfo, QImage, QPainter,
    QPainterPath, QTextCharFormat, QTextCursor, QTransform,
)
from qtpy.QtWidgets import QApplication, QGraphicsScene

from ballontranslator.utils.bubble_shape import (
    BubbleShape, _cover_text_region, _text_mask_path, bubble_path,
    expand_shared_bubble_shapes, load_bubble_shape, partition_bubble, trace_bubble,
)
from ballontranslator.utils import shared
from ballontranslator.utils.config import ProgramConfig, json_dump_program_config, pcfg
from ballontranslator.utils.fontformat import FontFormat, VerticalAlignment, LOGGER as FONT_LOGGER
from ballontranslator.utils.proj_imgtrans import TextBlkEncoder
from ballontranslator.utils.textblock import TextBlock
from ballontranslator.ui.text_engine.bubble_layout import (
    BubbleProfile, FlowUnit, TextFit, _flow_break_penalty, balanced_flow_breaks, fit_text_in_shape,
    limit_dialogue_sizes, measure_flow_units,
)
from ballontranslator.ui.text_engine.editing.commands import AutoLayoutCommand
from ballontranslator.ui.text_engine.editing.manager import SceneTextManager
from ballontranslator.ui.text_engine.editing.widgets import TransTextEdit
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.ui.text_engine import koharu_layout
from ballontranslator.ui.text_engine.koharu_words import chinese_word_ranges
from ballontranslator.ui.text_engine.rendering.glyph import glyph_geometry
from ballontranslator.ui.text_engine.annotations import (
    apply_letter_spacing,
    apply_ruby,
    apply_text_combine_upright,
    letter_spacing_value,
    ruby_containers,
)


class BubbleLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    @staticmethod
    def shape(angle: float = 0) -> BubbleShape:
        mask = np.zeros((160, 200), np.uint8)
        cv2.ellipse(mask, (100, 80), (90, 70), 0, 0, 360, 1, -1)
        return trace_bubble(mask, (600, 480), angle)

    def item(self, text: str, *, vertical: bool = False, shape: bool = True) -> TextBlkItem:
        block = TextBlock(
            [10, 20, 310, 220], _bounding_rect=[10, 20, 300, 200],
            translation=text, det_model='koharu',
            bubble_shape=self.shape() if shape else None,
            bubble_layout=shape,
            fontformat=FontFormat(font_family='Arial', font_size=24, vertical=vertical, alignment=1),
            text_layout_version=1,
        )
        item = TextBlkItem(block, 0)
        self.addCleanup(item.deleteLater)
        return item

    @staticmethod
    def column_ink(item: TextBlkItem) -> dict[float, QRectF]:
        columns = {}
        block = item.document().firstBlock()
        while block.isValid():
            for number in range(block.layout().lineCount()):
                source = block.layout().lineAt(number)
                placement = item.layout.vertical_line_placement(block, number)
                if placement is None:
                    continue
                line, offset, orientation = placement
                ink = glyph_geometry(line, line.textStart(), line.textLength(), offset, orientation, 0.).bounds
                if not ink.isEmpty():
                    columns[source.x()] = columns.get(source.x(), QRectF()).united(ink)
            block = block.next()
        return columns

    def test_primitives_use_four_editable_nodes_and_round_trip(self) -> None:
        for ellipse in (False, True):
            mask = np.zeros((160, 200), np.uint8)
            if ellipse:
                cv2.ellipse(mask, (100, 80), (90, 70), 0, 0, 360, 1, -1)
            else:
                mask[10:150, 10:190] = 1
            shape = trace_bubble(mask, (2000, 1600))
            self.assertEqual(len(shape.nodes), 4)
            self.assertEqual(any(node[:2] != node[2:4] for node in shape.nodes), ellipse)
            block = TextBlock(bubble_shape=shape, bubble_layout=True)
            restored = TextBlock(**json.loads(json.dumps(block, cls=TextBlkEncoder)))
            self.assertEqual(restored.bubble_shape, shape)
            self.assertTrue(restored.bubble_layout)
            block.adjust_pos(15, -10)
            self.assertEqual(block.bubble_shape.nodes, shape.nodes)
            self.assertEqual(block.bubble_shape.frame[0], shape.frame[0] + 15)
            self.assertLess(len(json.dumps(shape.to_serializable_dict())), 600)

    def test_anchor_insertion_preserves_cubics_including_the_closing_segment(self) -> None:
        original = self.shape()
        def evaluate(shape, index, t):
            a = shape.nodes[index]
            b = shape.nodes[(index + 1) % len(shape.nodes)]
            points = np.array((a[:2], a[4:], b[2:4], b[:2]))
            return np.array(((1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3)) @ points
        for index in (0, len(original.nodes) - 1):
            divided = original.split_segment(index, .37)
            self.assertEqual(divided.frame, original.frame)
            self.assertEqual(len(divided.nodes), len(original.nodes) + 1)
            for t in np.linspace(0, 1, 41):
                actual = (evaluate(divided, index, t / .37) if t <= .37
                          else evaluate(divided, index + 1, (t - .37) / .63))
                np.testing.assert_allclose(actual, evaluate(original, index, t), atol=1e-12)

    def test_invalid_optional_shape_preserves_translation(self) -> None:
        for payload in (None, {'nodes': []}, {'frame': [0, 0, -1, 3], 'nodes': self.shape().nodes},
                        {'frame': [10**400, 0, 30, 30], 'nodes': self.shape().nodes},
                        {'frame': [0, 0, 30, 30], 'nodes': [[float('nan')] * 6] * 4}, 'bad'):
            with self.subTest(payload=payload), patch('ballontranslator.utils.bubble_shape.LOGGER.warning') as warning:
                block = TextBlock(translation='keep me', bubble_shape=payload, bubble_layout=True)
                self.assertEqual(block.translation, 'keep me')
                self.assertIsNone(block.bubble_shape)
                self.assertFalse(block.bubble_layout)
                warning.assert_called()
        self.assertIsNone(TextBlock().bubble_shape)
        value = self.shape().to_serializable_dict() | {'future_field': True}
        with patch('ballontranslator.utils.bubble_shape.LOGGER.warning') as warning:
            self.assertEqual(load_bubble_shape(value), self.shape())
            warning.assert_called_once()

    def test_invalid_shared_group_preserves_the_shape_and_translation(self) -> None:
        shape = self.shape()
        self.assertIsNone(TextBlock(bubble_shape=shape).bubble_group)
        for invalid in (5, [], '', 'a' * 33, 'q' * 32):
            with self.subTest(invalid=invalid), patch('ballontranslator.utils.textblock.LOGGER.warning') as warning:
                block = TextBlock(translation='retained', bubble_shape=shape, bubble_layout=True, bubble_group=invalid)
                warning.assert_called_once()
                self.assertIsNone(block.bubble_group)
                self.assertEqual(block.bubble_shape, shape)
                self.assertTrue(block.bubble_layout)
                self.assertEqual(block.translation, 'retained')
                block.bubble_group = invalid
                with self.assertRaises(ValueError):
                    json.dumps(block, cls=TextBlkEncoder)

    def test_source_size_load_is_permissive_and_save_is_strict(self) -> None:
        self.assertIsNone(TextBlock()._source_font_size)
        for value in (False, 0, -1, '12', [], float('nan'), float('inf'), 10**400):
            with self.subTest(value=value), patch('ballontranslator.utils.textblock.LOGGER.warning') as warning:
                block = TextBlock(translation='keep', _source_font_size=value)
                warning.assert_called_once()
                self.assertEqual(block.translation, 'keep')
                self.assertIsNone(block._source_font_size)
                block._source_font_size = value
                with self.assertRaises(ValueError):
                    json.dumps(block, cls=TextBlkEncoder)

    def test_clipped_bubbles_do_not_extrapolate_beyond_the_page(self) -> None:
        mask = np.zeros((160, 200), np.uint8)
        cv2.ellipse(mask, (30, 15), (90, 70), 0, 0, 360, 1, -1)
        shape = trace_bubble(mask, (200, 160))
        self.assertLessEqual(len(shape.nodes), 6)
        x, y, width, height = shape.frame
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)
        self.assertLessEqual(x + width, 200)
        self.assertLessEqual(y + height, 160)
        path = bubble_path(shape.nodes, QRectF(*shape.frame))
        self.assertTrue(path.contains(QPointF(30, 30)))
        self.assertFalse(path.contains(QPointF(115, 80)))

    def test_tracing_covers_text_cells_after_scaling_rotation_and_save(self) -> None:
        mask = np.zeros((160, 200), np.uint8)
        cv2.ellipse(mask, (100, 80), (80, 60), 0, 0, 360, 1, -1)
        # Text extends below the bubble, including isolated pixels on page edges.
        for box in ((35, 20, 165, 155), (0, 0, 165, 160)):
            text_mask = np.zeros_like(mask)
            x1, y1, x2, y2 = box
            text_mask[y1:y2, 95:105] = 1
            text_mask[y1, x1] = text_mask[y2 - 1, x2 - 1] = 1
            required = QTransform().scale(10, 7.5).translate(.5, .5).map(_text_mask_path(text_mask))
            for angle in (0, 27, -73.5):
                with self.subTest(box=box, angle=angle):
                    shape = trace_bubble(mask, (2000, 1200), angle, text_mask)
                    restored = TextBlock(**json.loads(json.dumps(TextBlock(
                        angle=angle, bubble_shape=shape, bubble_layout=True,
                    ), cls=TextBlkEncoder)))
                    shape = restored.bubble_shape
                    self.assertLessEqual(len(shape.nodes), 8)
                    path = bubble_path(shape.nodes, QRectF(*shape.frame))
                    center = QRectF(*shape.frame).center()
                    transform = QTransform().translate(center.x(), center.y()).rotate(restored.angle)
                    transform.translate(-center.x(), -center.y())
                    self.assertTrue(required.subtracted(transform.map(path)).isEmpty())

    def test_text_mask_coverage_includes_thin_strokes_and_disconnected_components(self) -> None:
        mask = np.zeros((120, 160), np.uint8)
        cv2.fillPoly(mask, [np.array([[10, 10], [150, 10], [150, 40], [80, 40],
                                     [80, 80], [150, 80], [150, 110], [10, 110]])], 1)
        text_mask = np.zeros_like(mask)
        text_mask[25, 25:136] = text_mask[95, 25:136] = 1
        text_mask[60, 25:136] = 1
        required = _text_mask_path(text_mask).translated(.5, .5)
        original = trace_bubble(mask, (160, 120))
        original_path = bubble_path(original.nodes, QRectF(*original.frame))
        self.assertTrue(all(original_path.contains(QPointF(x, y))
                            for x in (25, 135) for y in (25, 95)))
        self.assertFalse(required.subtracted(original_path).isEmpty())
        shape = trace_bubble(mask, (160, 120), text_mask=text_mask)
        self.assertTrue(required.subtracted(bubble_path(shape.nodes, QRectF(*shape.frame))).isEmpty())
        self.assertLessEqual(len(shape.nodes), len(original.nodes) + 4)

    def test_tracing_rejects_mismatched_text_masks(self) -> None:
        mask = np.ones((30, 30), np.uint8)
        for shape in ((30,), (30, 29), (30, 30, 1)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                trace_bubble(mask, (30, 30), text_mask=np.zeros(shape, np.uint8))

    def test_text_mask_path_covers_full_pixels_without_filling_empty_centers(self) -> None:
        for bits in range(16):
            mask = np.array([(bits >> i) & 1 for i in range(4)], np.uint8).reshape(2, 2)
            path = _text_mask_path(mask)
            for y in range(2):
                for x in range(2):
                    self.assertEqual(path.contains(QPointF(x, y)), bool(mask[y, x]))
                    if mask[y, x]:
                        cell = QPainterPath()
                        cell.addRect(QRectF(x - .5, y - .5, 1, 1))
                        self.assertTrue(cell.subtracted(path).isEmpty())
        ring = np.ones((5, 5), np.uint8)
        ring[1:4, 1:4] = 0
        self.assertFalse(_text_mask_path(ring).contains(QPointF(2, 2)))

    def test_mask_coverage_does_not_require_empty_bounding_box_corners(self) -> None:
        mask = np.zeros((160, 200), np.uint8)
        cv2.ellipse(mask, (100, 80), (80, 60), 0, 0, 360, 1, -1)
        text_mask = np.zeros_like(mask)
        text_mask[25:136, 97:104] = 1
        text_mask[77:84, 30:171] = 1
        original = trace_bubble(mask, (200, 160))
        self.assertEqual(trace_bubble(mask, (200, 160), text_mask=text_mask), original)
        self.assertEqual(trace_bubble(mask, (200, 160), text_mask=np.zeros_like(mask)), original)
        required = _text_mask_path(text_mask).translated(.5, .5)
        path = bubble_path(original.nodes, QRectF(*original.frame))
        self.assertTrue(required.subtracted(path).isEmpty())
        self.assertFalse(path.contains(required.boundingRect()))

    def test_coverage_preserves_smooth_joins(self) -> None:
        mask = np.zeros((160, 200), np.uint8)
        cv2.ellipse(mask, (100, 80), (80, 60), 0, 0, 360, 1, -1)
        original = trace_bubble(mask, (200, 160))
        text_mask = np.zeros_like(mask)
        text_mask[20:155, 35:165] = 1
        adjusted = trace_bubble(mask, (200, 160), text_mask=text_mask)
        self.assertEqual(len(adjusted.nodes), len(original.nodes))
        self.assertEqual(len(adjusted.nodes), 4)
        nodes = np.array(adjusted.nodes).reshape(-1, 3, 2)
        incoming, outgoing = nodes[:, 1] - nodes[:, 0], nodes[:, 2] - nodes[:, 0]
        self.assertTrue(np.all(np.linalg.norm(incoming, axis=1) > .01))
        self.assertTrue(np.all(np.linalg.norm(outgoing, axis=1) > .01))
        np.testing.assert_allclose(incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0],
                                   0, atol=1e-5)
        self.assertTrue(np.all(np.sum(incoming * outgoing, axis=1) < 0))

    def test_coverage_keeps_polygon_order_and_adds_at_most_four_anchors(self) -> None:
        notch = np.array([[10, 10], [150, 10], [150, 40], [80, 40],
                          [80, 80], [150, 80], [150, 110], [10, 110]])
        triangle = np.array([[20, 10], [160, 90], [10, 110]])
        angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        radii = np.where(np.arange(64) % 2, 25, 70)
        star = np.column_stack((80 + radii * np.cos(angles), 60 + radii * np.sin(angles)))
        required = QPainterPath()
        required.addRect(QRectF(25, 25, 110, 70))
        for anchors in (notch, triangle, star):
            for reverse in (False, True):
                with self.subTest(count=len(anchors), reverse=reverse):
                    original = np.tile(anchors[::-1] if reverse else anchors, (1, 3))
                    saved = original.copy()
                    nodes = _cover_text_region(original, required)
                    np.testing.assert_array_equal(original, saved)
                    self.assertGreaterEqual(len(nodes), len(original))
                    self.assertLessEqual(len(nodes), min(64, len(original) + 4))
                    self.assertTrue(required.subtracted(bubble_path(nodes)).isEmpty())

    def test_tracing_and_coverage_preserve_a_simple_outline_at_deep_notches(self) -> None:
        notch = np.zeros((103, 159), np.uint8)
        notch[2:-2, 2:-2] = 1
        cv2.fillPoly(notch, [np.array([[53, 34], [159, 51], [53, 68]])], 0)
        cutouts = np.zeros((40, 53), np.uint8)
        cutouts[2:-2, 2:-2] = 1
        for center in ((15, 13), (19, 17), (32, 23), (12, 26)):
            cv2.circle(cutouts, center, 10, 0, -1)
        for mask in (notch, cutouts):
            page_size = mask.shape[::-1]
            original = trace_bubble(mask, page_size)
            for sparse in (False, True):
                with self.subTest(grid=mask.shape, sparse=sparse):
                    text_mask = mask.copy()
                    if sparse:
                        text_mask[np.arange(len(mask)) % 8 > 1] = 0
                    adjusted = trace_bubble(mask, page_size, text_mask=text_mask)
                    for shape in (original, adjusted):
                        path = bubble_path(shape.nodes, QRectF(*shape.frame))
                        outline = [path.pointAtPercent(t) for t in np.linspace(0, 1, 513)]
                        self.assertTrue(LinearRing([(p.x(), p.y()) for p in outline]).is_simple)
                    required = _text_mask_path(text_mask).translated(.5, .5)
                    self.assertTrue(required.subtracted(path).isEmpty())
                    self.assertLessEqual(len(adjusted.nodes), len(original.nodes) + 4)

    def test_concave_mask_coverage_on_a_detection_worker(self) -> None:
        # Isolate native crashes: the main thread's larger stack hides this regression.
        program = textwrap.dedent('''
            import cv2
            import numpy as np
            from qtpy.QtCore import QCoreApplication, QThread, QRectF
            from ballontranslator.utils.bubble_shape import trace_bubble, bubble_path, _text_mask_path

            class Worker(QThread):
                completed = False

                def run(self) -> None:
                    mask = np.zeros((120, 180), np.uint8)
                    cv2.fillPoly(mask, [np.array([[10, 10], [150, 10], [150, 40], [80, 40],
                                                 [80, 80], [150, 80], [150, 110], [10, 110]])], 1)
                    text = np.zeros_like(mask)
                    text[25:96, 25:136] = 1
                    original = trace_bubble(mask, (180, 120))
                    shape = trace_bubble(mask, (180, 120), text_mask=text)
                    assert shape is not None and len(shape.nodes) <= len(original.nodes) + 4
                    required = _text_mask_path(text).translated(.5, .5)
                    assert required.subtracted(bubble_path(shape.nodes, QRectF(*shape.frame))).isEmpty()
                    self.completed = True

            app = QCoreApplication([])
            worker = Worker()
            worker.start()
            assert worker.wait(10000) and worker.completed
        ''')
        result = subprocess.run(
            [sys.executable, '-X', 'faulthandler', '-c', program],
            cwd=os.path.dirname(os.path.dirname(__file__)),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tails_and_spikes_keep_compact_body_primitives(self) -> None:
        for kind in ('rectangle', 'ellipse', 'spikes'):
            with self.subTest(kind=kind):
                body = np.zeros((200, 240), np.uint8)
                if kind == 'rectangle':
                    body[25:130, 30:200] = 1
                else:
                    cv2.ellipse(body, (120, 100), (85, 65), 0, 0, 360, 1, -1)
                mask = body.copy()
                if kind == 'spikes':
                    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
                    radii = np.where(np.arange(48) % 2, 1., 1.12)
                    points = np.column_stack((120 + 85 * radii * np.cos(angles),
                                              100 + 65 * radii * np.sin(angles)))
                    cv2.fillPoly(mask, [points.astype(np.int32)], 1)
                else:
                    cv2.fillPoly(mask, [np.array([[170, 110], [225, 190], [183, 110]])], 1)
                shape = trace_bubble(mask, (240, 200))
                self.assertEqual(len(shape.nodes), 4)
                path = bubble_path(shape.nodes, QRectF(*shape.frame))
                self.assertTrue(path.contains(QPointF(120, 100)))
                self.assertFalse(path.contains(QPointF(222, 185)))
                polygon = np.rint([(p.x(), p.y()) for p in path.toFillPolygon()]).astype(np.int32)
                raster = np.zeros_like(mask)
                cv2.fillPoly(raster, [polygon], 1)
                self.assertGreater(np.count_nonzero(raster & body) / np.count_nonzero(body), .9)
                self.assertLess(np.count_nonzero(raster & (mask == 0)) / np.count_nonzero(raster), .06)

    def test_compound_curves_keep_lobes_and_merge_unneeded_anchors(self) -> None:
        for scale in (1, 2):
            with self.subTest(scale=scale):
                mask = np.zeros((200 * scale, 260 * scale), np.uint8)
                cv2.ellipse(mask, (85 * scale, 95 * scale), (60 * scale, 70 * scale), 0, 0, 360, 1, -1)
                cv2.ellipse(mask, (180 * scale, 95 * scale), (60 * scale, 80 * scale), 0, 0, 360, 1, -1)
                shape = trace_bubble(mask, (260, 200))
                self.assertLessEqual(len(shape.nodes), 8)
                self.assertTrue(any(node[:2] != node[2:4] for node in shape.nodes))
                path = bubble_path(shape.nodes, QRectF(*shape.frame))
                self.assertTrue(path.contains(QPointF(85, 95)))
                self.assertTrue(path.contains(QPointF(180, 95)))
                self.assertFalse(path.contains(QPointF(130, 22)))

    def test_narrow_neck_does_not_discard_a_second_usable_lobe(self) -> None:
        for axes in ((40, 45), (20, 20)):
            with self.subTest(axes=axes):
                mask = np.zeros((120, 240), np.uint8)
                cv2.ellipse(mask, (55, 60), (40, 45), 0, 0, 360, 1, -1)
                cv2.ellipse(mask, (180, 60), axes, 0, 0, 360, 1, -1)
                mask[59:62, 90:165] = 1
                shape = trace_bubble(mask, (240, 120))
                self.assertLessEqual(len(shape.nodes), 12)
                self.assertTrue(any(node[:2] != node[2:4] for node in shape.nodes))
                path = bubble_path(shape.nodes, QRectF(*shape.frame))
                self.assertTrue(path.contains(QPointF(55, 60)))
                self.assertTrue(path.contains(QPointF(180, 60)))
                self.assertFalse(path.contains(QPointF(115, 30)))

    def test_profiles_preserve_taper_and_concavity_and_are_reused(self) -> None:
        profile = BubbleProfile(self.shape())
        low, high = profile.band(.45, .55)
        top_low, top_high = profile.band(.1, .2)
        self.assertGreater(high - low, top_high - top_low)
        mask = np.zeros((120, 160), np.uint8)
        cv2.fillPoly(mask, [np.array([[10, 10], [150, 10], [150, 40], [80, 40],
                                     [80, 80], [150, 80], [150, 110], [10, 110]])], 1)
        shape = trace_bubble(mask, (160, 120))
        self.assertLessEqual(len(shape.nodes), 12)
        path = bubble_path(shape.nodes, QRectF(*shape.frame))
        self.assertTrue(path.contains(QPointF(40, 60)))
        self.assertFalse(path.contains(QPointF(140, 60)))
        item = self.item('Editable bubble text')
        fit_text_in_shape(item, auto_size=True, use_bubble_frame=True)
        saved = item.layout.flow_profile
        item.setRect([0, 0, 500, 400])
        item.setFontSize(18)
        self.assertIs(item.layout.flow_profile, saved)

    def test_joined_flows_split_at_the_neck_before_source_bisectors(self) -> None:
        mask = np.zeros((100, 110), np.uint8)
        cv2.fillPoly(mask, [np.array([(0, 20), (40, 20), (50, 30), (60, 20),
                                     (100, 20), (100, 80), (60, 80), (50, 70),
                                     (40, 80), (0, 80)])], 1)
        anchors = np.array([[15., 50.], [65., 50.]])
        for scale in ((1, 1), (2, 3)):
            cells = partition_bubble(mask, (110 * scale[0], 100 * scale[1]), anchors * scale)
            self.assertTrue(cells[0][50, 45])  # Source bisectors would cut at x=40.
            self.assertTrue(cells[1][50, 55])
            self.assertFalse(np.any(cells[0] & cells[1]))
            self.assertFalse(np.any((cells[0] | cells[1]) & (mask == 0)))

    def test_coincident_bubble_anchors_keep_separate_nonempty_flows(self) -> None:
        mask = np.zeros((80, 100), np.uint8)
        cv2.ellipse(mask, (50, 40), (45, 35), 0, 0, 360, 1, -1)
        cells = partition_bubble(mask, (100, 80), np.array([[50., 40.], [50., 40.]]))
        self.assertGreater(np.count_nonzero(cells[0]), 1000)
        self.assertGreater(np.count_nonzero(cells[1]), 1000)
        self.assertFalse(np.any(cells[0] & cells[1]))
        np.testing.assert_array_equal(cells[0] | cells[1], mask != 0)

    def test_shared_neck_search_is_bounded_and_discards_incomplete_splits(self) -> None:
        # Nine lobes admit many equivalent cut orders. An extra source in
        # the smooth end lobe cannot be isolated by any of those cuts.
        mask = np.zeros((72, 462), np.uint8)
        anchors = np.array([[x, 35.] for x in range(27, 450, 50)])
        for x, _ in anchors.astype(int):
            cv2.rectangle(mask, (x - 20, 5), (x + 20, 65), 1, -1)
        cv2.rectangle(mask, (30, 29), (425, 41), 1, -1)

        # Guard the amount of geometry work instead of timing the machine.
        hull = cv2.convexHull
        rankings = 0

        def bounded_hull(points: np.ndarray) -> np.ndarray:
            nonlocal rankings
            rankings += 1
            self.assertLess(rankings, 512, 'neck search kept retrying failed cuts')
            return hull(points)

        with patch.object(cv2, 'convexHull', bounded_hull):
            coincident = partition_bubble(mask, mask.shape[::-1], np.vstack((anchors, anchors[0])))
            self.assertEqual(rankings, 0)
            np.testing.assert_array_equal(np.sum(coincident, axis=0), mask)
            self.assertTrue(coincident[0][12, 27] and coincident[-1][56, 27])

            sites = np.vstack((anchors, [14., 55.]))
            cells = partition_bubble(mask, mask.shape[::-1], sites)
            np.testing.assert_array_equal(np.sum(cells, axis=0), mask)
            # No partly solved physical lobes may survive the fallback.
            y, x = np.nonzero(mask)
            points = np.column_stack((x, y)) + .5
            nearest = np.linalg.norm(points[:, None] - sites, axis=2).argmin(axis=1)
            np.testing.assert_array_equal(np.argmax(cells, axis=0)[y, x], nearest)

            # The budget belongs to a single bubble. A complete split still
            # uses the physical neck even with the sources shifted right.
            complete = partition_bubble(mask, mask.shape[::-1], anchors + (13., 0.))
            np.testing.assert_array_equal(np.sum(complete, axis=0), mask)
            self.assertTrue(complete[1][35, 60])  # A bisector would cut at x=65.

    def test_both_modes_fit_preserve_paragraphs_and_repeat(self) -> None:
        for vertical, text in ((False, 'Hello 😀 cafe\u0301! This is a longer paragraph.\n\nKeep this paragraph too.'),
                               (True, 'これはテストです。新しい形の吹き出しに文章を配置します。')):
            with self.subTest(vertical=vertical):
                item = self.item(text, vertical=vertical)
                result = fit_text_in_shape(item, auto_size=True, use_bubble_frame=True)
                self.assertFalse(result.overflow)
                self.assertGreater(result.font_size, 9)
                self.assertEqual(item.toPlainText(), text)
                self.assertEqual(item.layout.flow_line, len(item.layout.flow_slots))
                rect = item.absBoundingRect(qrect=True)
                again = fit_text_in_shape(item, auto_size=True)
                self.assertAlmostEqual(result.font_size, again.font_size, delta=.2)
                self.assertEqual(item.absBoundingRect(qrect=True), rect)
                self.assertEqual(item.toPlainText(), text)

    def test_single_band_auto_fit_reserves_bubble_margins_in_both_modes(self) -> None:
        for vertical in (False, True):
            frame = (0, 0, 110, 500) if vertical else (0, 0, 500, 110)
            item = self.item('A', vertical=vertical)
            item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
            sizes = []
            for ratio in (0., 0.5, 0.75, 1.):
                with self.subTest(vertical=vertical, ratio=ratio), patch.object(pcfg, 'bubble_margin_ratio', ratio):
                    result = fit_text_in_shape(item, auto_size=True)
                    self.assertFalse(result.overflow)
                    slot = item.layout.flow_slots[0]
                    extent = slot.width() if vertical else slot.height()
                    self.assertGreaterEqual(slot.left() if vertical else slot.top(), max(4., ratio * extent))
                    sizes.append(result.font_size)
            self.assertTrue(all(a > b for a, b in zip(sizes, sizes[1:])))

    def test_fitting_reserves_margin_for_overhanging_glyphs(self) -> None:
        if QFontInfo(QFont('DejaVu Sans')).family() != 'DejaVu Sans':
            self.skipTest('The negative bearing depends on DejaVu Sans.')
        for ratio in (0., .75):
            with self.subTest(ratio=ratio), patch.object(pcfg, 'bubble_margin_ratio', ratio):
                item = self.item('Jelly', shape=False)
                item.setFontFamily('DejaVu Sans')
                item.setLetterSpacing(1.)
                shape = BubbleShape.rectangle((0, 0, 120, 220))
                item.set_bubble_shape(shape, True, QRectF(*shape.frame))
                self.assertFalse(fit_text_in_shape(item, auto_size=True).overflow)
                line = item.document().firstBlock().layout().lineAt(0)
                ink = glyph_geometry(line, 0, line.textLength(), QPointF(), QTransform(), 0.).bounds
                slot = item.layout.flow_slots[0].translated(item.layout.effectPadding(), 0.)
                self.assertGreaterEqual(ink.left(), slot.left() - .1)
                self.assertLessEqual(ink.right(), slot.right() + .1)

    @staticmethod
    def pinched_shape(width: float, height: float, depth: float, outer: float, inner: float) -> BubbleShape:
        points = (
            (0, 0), (1, 0), (1, .5 - outer), (1 - depth, .5 - inner),
            (1 - depth, .5 + inner), (1, .5 + outer), (1, 1), (0, 1),
            (0, .5 + outer), (depth, .5 + inner), (depth, .5 - inner), (0, .5 - outer),
        )
        return BubbleShape((0, 0, width, height), tuple(point * 3 for point in points))

    @patch.object(pcfg, 'bubble_margin_ratio', .75)
    def test_larger_pitch_can_clear_an_inward_pinch_after_a_failed_fit(self) -> None:
        if QFontInfo(QFont('DejaVu Sans')).family() != 'DejaVu Sans':
            self.skipTest('This pinch is sized for DejaVu Sans.')
        shape = self.pinched_shape(240, 180, .14, .024, .021)
        with patch.object(shared, 'LDPI', self.app.primaryScreen().logicalDotsPerInch()):
            item = self.item('Hello there', shape=False)
            item.setFontFamily('DejaVu Sans')
            item.set_bubble_shape(shape, True, QRectF(*shape.frame))
            for pixels, overflows in ((39, False), (46, True), (54, False)):
                item.setFontSize(pixels * 72 / shared.LDPI)
                self.assertEqual(item.layout.flow_overflow, overflows)
            result = fit_text_in_shape(item, auto_size=True)
            self.assertFalse(result.overflow)
            self.assertGreaterEqual(result.font_size, 54.)
            item.setFontSize((result.font_size + 1) * 72 / shared.LDPI)
            self.assertTrue(item.layout.flow_overflow)

    def test_corner_cuts_do_not_lower_the_font_search_ceiling(self) -> None:
        # Filling these cuts can move the median centering axis. A slanted
        # edge also changes which sideways column origins are feasible.
        cases = (
            (301, 272, ((0, 0), (1, 0), (1, .372), (.464, .264), (.37, 1), (0, 1)), 'Hello there!', False, 1, .5, 28),
            (332, 174, ((0, 1), (1, 1), (1, .789), (.705, .379), (.356, 0), (0, 0)), 'これはテストです。', True, 1, .75, 28),
            (301, 187, ((0, 0), (1, 0), (1, .22), (.39, .793), (.34, 1), (0, 1)), '明天\n再见吧。', True, 0, .75, 37),
            (152, 162, ((0, 0), (1, 0), (1, .385), (.825, .791), (.7, 1), (0, 1)), '我想你了', True, 0, 0, 56),
        )
        for w, h, points, text, vertical, alignment, margin, pixels in cases:
            family = 'Noto Sans CJK SC' if vertical else 'DejaVu Sans'
            with self.subTest(text=text), patch.object(pcfg, 'bubble_margin_ratio', margin), \
                    patch.object(shared, 'LDPI', self.app.primaryScreen().logicalDotsPerInch()):
                if QFontInfo(QFont(family)).family() != family:
                    self.skipTest(f'This cut is sized for {family}.')
                shape = BubbleShape((0, 0, w, h), tuple(point * 3 for point in points))
                item = self.item(text, vertical=vertical, shape=False)
                item.setFontFamily(family)
                if vertical:
                    item.setVerticalAlignment(alignment)
                item.set_bubble_shape(shape, True, QRectF(*shape.frame))
                item.setFontSize(pixels * 72 / shared.LDPI)
                self.assertFalse(fit_text_in_shape(item, auto_size=False).overflow)
                item.setFontSize(22 * 72 / shared.LDPI)
                result = fit_text_in_shape(item, auto_size=True)
                self.assertFalse(result.overflow)
                self.assertGreaterEqual(result.font_size, pixels)
                item.setFontSize((result.font_size + 1) * 72 / shared.LDPI)
                self.assertTrue(fit_text_in_shape(item, auto_size=False).overflow)

    def dialogue_fit(self, text: str, width: int, height: int, *, vertical: bool = False,
                     source: Optional[float] = None) -> TextFit:
        item = self.item(text, vertical=vertical, shape=False)
        frame = (0, 0, width, height)
        item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
        item.blk._source_font_size = source
        return TextFit(item, auto_size=True)

    @patch.object(pcfg, 'bubble_margin_ratio', .75)
    def test_sparse_dialogue_can_grow_but_small_asides_and_punctuation_stay_capped(self) -> None:
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                small = (96, 146) if vertical else (146, 96)
                large = (300, 490) if vertical else (490, 300)
                ordinary = [self.dialogue_fit('AB', *small, vertical=vertical, source=20) for _ in range(5)]
                short, aside, shout, punctuation = [
                    self.dialogue_fit(text, *large, vertical=vertical, source=source)
                    for text, source in [('Hi', None), ('Hi', 12), ('Hi', 60), ('...', None)]
                ]
                median_size = ordinary[0].fitted
                maximum = short.fitted
                fits = ordinary + [short, aside, shout, punctuation]
                limit_dialogue_sizes(fits)
                self.assertGreater(short.fitted, median_size)
                self.assertGreaterEqual(shout.fitted, short.fitted)
                self.assertLess(shout.fitted, maximum)
                self.assertAlmostEqual(aside.fitted, median_size, delta=.1)
                self.assertAlmostEqual(punctuation.fitted, median_size, delta=.1)
                for fit in fits:
                    result = fit.apply()
                    self.assertFalse(result.overflow)
                    self.assertAlmostEqual(fit.item.blk.font_size, result.font_size, delta=.1)
                before = [(fit.item.toHtml(), fit.item.document().availableUndoSteps()) for fit in fits]
                repeated = [TextFit(fit.item, auto_size=True) for fit in fits]
                limit_dialogue_sizes(repeated)
                for fit, state in zip(repeated, before):
                    fit.apply()
                    self.assertEqual((fit.item.toHtml(), fit.item.document().availableUndoSteps()), state)
                self.assertAlmostEqual(fit_text_in_shape(short.item, auto_size=True).font_size, maximum, delta=.1)

    def test_typing_at_the_start_uses_the_fitted_run_after_undo_and_redo(self) -> None:
        item = self.item('Hello')
        doc = item.document()
        original = item.layout.max_font_size()
        fit_text_in_shape(item, auto_size=True)
        fitted = item.layout.max_font_size()
        self.assertGreater(fitted, original)
        self.assertAlmostEqual(item.textCursor().charFormat().font().pointSizeF(), fitted)
        doc.undo()
        self.assertAlmostEqual(item.textCursor().charFormat().font().pointSizeF(), original)
        doc.redo()
        item.startEdit()
        item.insert_plain_text_at_cursor('A')
        self.assertEqual(item.toPlainText(), 'AHello')
        self.assertAlmostEqual(doc.find('A').charFormat().font().pointSizeF(), fitted)

    @patch.object(pcfg, 'bubble_margin_ratio', .75)
    def test_growth_requires_clearance_and_a_stable_center(self) -> None:
        # The larger line crosses the notch, shifting its center to the right.
        points = ((0, 0), (1, 0), (1, 1), (0, 1), (0, .72), (.25, .72), (.25, .59), (0, .59))
        shape = BubbleShape((0, 0, 490, 300), tuple(point * 3 for point in points))
        item = self.item('Hi', shape=False)
        item.set_bubble_shape(shape, True, QRectF(*shape.frame))
        shifted = TextFit(item, auto_size=True)
        shallow = self.dialogue_fit('Hi', 490, 115)
        roomy = self.dialogue_fit('Hi', 490, 300)
        ordinary = [self.dialogue_fit('AB', 146, 96) for _ in range(4)]
        median_size = ordinary[0].fitted
        for fit in (shallow, shifted, roomy):
            self.assertGreater(fit.fitted, median_size)
        limit_dialogue_sizes(ordinary + [shallow, shifted, roomy])
        self.assertGreater(roomy.fitted, median_size)
        for fit in (shallow, shifted):
            self.assertAlmostEqual(fit.fitted, median_size, delta=.1)
            self.assertFalse(fit.apply().overflow)

    def test_shared_bubble_preserves_source_size_order(self) -> None:
        for first, second, together in ((None, None, True), (18, 20, True), (10, 20, False),
                                        (20, 10, True), (20, None, False)):
            with self.subTest(first=first, second=second):
                small = self.dialogue_fit('Hi', 160, 100, source=first)
                large = self.dialogue_fit('Hi', 320, 260, source=second)
                small.item.blk.bubble_group = large.item.blk.bubble_group = 'a' * 32
                initial = large.fitted
                self.assertGreater(initial, small.fitted)
                limit_dialogue_sizes([small, large])
                self.assertAlmostEqual(large.fitted, small.fitted if together else initial, delta=.1)

    @patch.object(pcfg, 'bubble_margin_ratio', .75)
    def test_shared_size_crosses_a_gap_in_the_larger_members_valid_sizes(self) -> None:
        if QFontInfo(QFont('DejaVu Sans')).family() != 'DejaVu Sans':
            self.skipTest('This pinch is sized for DejaVu Sans.')
        shapes = (self.pinched_shape(240, 180, .14, .024, .021), BubbleShape.rectangle((0, 0, 195, 180)))
        with patch.object(shared, 'LDPI', self.app.primaryScreen().logicalDotsPerInch()):
            fits = []
            for shape in shapes:
                item = self.item('Hello there', shape=False)
                item.setFontFamily('DejaVu Sans')
                item.set_bubble_shape(shape, True, QRectF(*shape.frame))
                item.blk.bubble_group = 'a' * 32
                before = item.toHtml(), item.layout.flow_slots.copy(), item.layout.flow_overflow
                fits.append(TextFit(item, auto_size=True))
                self.assertEqual((item.toHtml(), item.layout.flow_slots, item.layout.flow_overflow), before)
            self.assertGreater(fits[0].fitted, 53)
            self.assertTrue(42 < fits[1].fitted < 51)
            limit_dialogue_sizes(fits)
            results = [fit.apply() for fit in fits]
            self.assertFalse(any(result.overflow for result in results))
            self.assertAlmostEqual(results[0].font_size, results[1].font_size)
            self.assertTrue(39 < results[0].font_size < 41)

    @patch.object(pcfg, 'bubble_margin_ratio', .75)
    def test_mixed_size_search_preserves_run_ratios_and_repeated_fit(self) -> None:
        if QFontInfo(QFont('Noto Sans CJK SC')).family() != 'Noto Sans CJK SC':
            self.skipTest('This mixed-size regression requires Noto Sans CJK SC.')
        shape = self.pinched_shape(306, 310, .248, .034, .025)
        with patch.object(shared, 'LDPI', self.app.primaryScreen().logicalDotsPerInch()):
            item = self.item('我想你了', vertical=True, shape=False)
            item.setFontFamily('Noto Sans CJK SC')
            item.setVerticalAlignment(1)
            item.setFontSize(22 * 72 / shared.LDPI)
            item.set_bubble_shape(shape, True, QRectF(*shape.frame))
            cursor = QTextCursor(item.document())
            cursor.setPosition(1)
            cursor.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
            fmt = QTextCharFormat()
            fmt.setFontPointSize(11.35)
            fmt.setFontItalic(True)
            cursor.mergeCharFormat(fmt)
            ratio = 11.35 / item.layout.max_font_size()
            result = fit_text_in_shape(item, auto_size=True)
            self.assertFalse(result.overflow)
            self.assertGreaterEqual(result.font_size, 73.)
            self.assertAlmostEqual(cursor.charFormat().fontPointSize() / item.layout.max_font_size(),
                                   ratio, delta=.0002)
            self.assertTrue(cursor.charFormat().fontItalic())
            html, steps = item.toHtml(), item.document().availableUndoSteps()
            self.assertEqual(fit_text_in_shape(item, auto_size=True), result)
            self.assertEqual((item.toHtml(), item.document().availableUndoSteps()), (html, steps))

    def test_fitting_imported_pixel_sizes_preserves_proportions_after_reload(self) -> None:
        with patch.object(shared, 'LDPI', self.app.primaryScreen().logicalDotsPerInch()):
            item = self.item('placeholder', shape=False)
            shape = BubbleShape.rectangle((0, 0, 250, 140))
            item.set_bubble_shape(shape, True, QRectF(*shape.frame))
            item.load_rich_text_html(
                '<p><span style="font-size:30px">Big</span> '
                '<span style="font-size:12px">small</span> simple</p>'
            )
            self.assertAlmostEqual(item.layout.max_font_size(to_px=True), 30.)
            self.assertAlmostEqual(item.minFontSize(), 12.)
            self.assertTrue(item.isMultiFontSize())
            result = fit_text_in_shape(item, auto_size=True)
            self.assertFalse(result.overflow)
            item.load_rich_text_html(item.toHtml())
            self.assertEqual(item.toPlainText(), 'Big small simple')
            big = item.document().find('Big').charFormat().fontPointSize()
            small = item.document().find('small').charFormat().fontPointSize()
            self.assertAlmostEqual(big / small, 30 / 12, delta=.002)
            self.assertAlmostEqual(item.layout.max_font_size(to_px=True), result.font_size)

    def test_narrow_glyph_font_size_can_exceed_inline_dimension(self) -> None:
        item = self.item('.')
        item.setRect([0, 0, 100, 160])
        result = fit_text_in_shape(item, auto_size=True)
        self.assertFalse(result.overflow)
        self.assertGreater(result.font_size, item.logical_unpadded_rect().width())

    @patch.object(pcfg, 'bubble_margin_ratio', .75)
    def test_balancing_prefers_three_equal_rows_when_two_still_fit(self) -> None:
        if QFontInfo(QFont('DejaVu Sans')).family() != 'DejaVu Sans':
            self.skipTest('This two-row threshold requires DejaVu Sans.')
        with patch.object(shared, 'LDPI', self.app.primaryScreen().logicalDotsPerInch()):
            item = self.item('Hello Hello Hello', shape=False)
            item.setFontFamily('DejaVu Sans')
            frame = (0, 0, 195, 106)
            item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
            block = item.document().firstBlock()
            self.assertEqual(block.layout().lineCount(), 2)
            before = item.toHtml(), item.document().availableUndoSteps()
            # Both existing rows still have their full width. The narrower
            # ends make three equally occupied text rows a better fit.
            points = ((.2, 0), (.8, 0), (.8, .24), (1, .24), (1, .76), (.8, .76),
                      (.8, 1), (.2, 1), (.2, .76), (0, .76), (0, .24), (.2, .24))
            shape = BubbleShape(frame, tuple(point * 3 for point in points))
            item.set_bubble_shape(shape, True, QRectF(*frame))
            self.assertFalse(item.layout.flow_overflow)
            self.assertEqual(block.layout().lineCount(), 3)
            self.assertEqual([block.layout().lineAt(i).textStart() for i in range(3)], [0, 6, 12])
            self.assertEqual((item.toHtml(), item.document().availableUndoSteps()), before)

    @patch.object(pcfg, 'bubble_margin_ratio', .75)
    def test_vertical_columns_move_clear_of_a_cut_corner_without_shrinking(self) -> None:
        if QFontInfo(QFont('Noto Sans CJK SC')).family() != 'Noto Sans CJK SC':
            self.skipTest('This column width requires Noto Sans CJK SC.')
        for alignment in (0, 2):
            with self.subTest(alignment=alignment), patch.object(
                    shared, 'LDPI', self.app.primaryScreen().logicalDotsPerInch()):
                points = [(0, 0), (1, 0), (1, .55), (.6, .55), (.6, 1), (0, 1)]
                if alignment == 0:
                    points = [(x, 1 - y) for x, y in points]
                shape = BubbleShape((0, 0, 126, 290), tuple(point * 3 for point in points))
                item = self.item('文' * 15, vertical=True, shape=False)
                item.setFontFamily('Noto Sans CJK SC')
                item.setFontSize(21 * 72 / shared.LDPI)
                item.setVerticalAlignment(alignment)
                item.set_bubble_shape(shape, True, QRectF(*shape.frame))
                for auto in (False, True):
                    result = fit_text_in_shape(item, auto_size=auto)
                    self.assertFalse(result.overflow)
                    self.assertGreaterEqual(result.font_size, 20.99)
                    ink = item.layout.base_ink_bounds()
                    self.assertLess(ink.right(), shape.frame[2] * .6)
                    self.assertAlmostEqual(ink.center().y(), item.logical_unpadded_rect().center().y(), delta=1.)

    def test_off_center_flow_uses_the_available_body_in_both_modes(self) -> None:
        for vertical in (False, True):
            points = [(0.6, 0), (1, 0), (1, 1), (0.6, 1)]
            if vertical:
                points = [(y, x) for x, y in points]
            shape = BubbleShape((0, 0, 300, 300), tuple(tuple(point) * 3 for point in points))
            item = self.item('这里有文字', vertical=vertical)
            item.blk.bubble_shape = shape
            result = fit_text_in_shape(item, auto_size=True, use_bubble_frame=True)
            self.assertFalse(result.overflow)
            self.assertGreater(result.font_size, 30)
            slots = item.layout.flow_slots
            centers = [slot.center().y() if vertical else slot.center().x() for slot in slots]
            self.assertTrue(all(abs(center - 240) < 2 for center in centers))

    def test_vertical_flow_centers_short_column_ink_and_keeps_hit_testing(self) -> None:
        item = self.item('長い縦の文章。\n短い。', vertical=True)
        item.setVerticalAlignment(1)
        result = fit_text_in_shape(item, auto_size=True, use_bubble_frame=True)
        self.assertFalse(result.overflow)
        columns = self.column_ink(item)
        self.assertGreaterEqual(len(columns), 2)
        centers = [bounds.center().y() for bounds in columns.values()]
        self.assertLess(max(centers) - min(centers), .1)
        caret = item.layout.source_cursor_rect(0)
        self.assertEqual(item.layout.hitTest(QPointF(caret.center().x(), caret.top()), Qt.HitTestAccuracy.FuzzyHit), 0)

    def test_horizontal_shared_edge_centers_used_advances_and_keeps_space_carets(self) -> None:
        text = 'A wider line\nHi   \n  Begin'
        item = self.item(text, shape=False)
        frame = (0, 0, 400, 240)
        shape = BubbleShape.rectangle(frame)
        item.set_bubble_shape(shape, True, QRectF(*frame))
        for alignment in (0, 1, 2, 0):
            with self.subTest(alignment=alignment):
                item.setAlignment(alignment)
                self.assertFalse(item.layout.flow_overflow)
                rows = []
                for index, content in enumerate(text.splitlines()):
                    block = item.document().findBlockByNumber(index)
                    line = block.layout().lineAt(0)
                    left = item.layout._cursor_x(line, 0)
                    right = item.layout._cursor_x(line, len(content.rstrip()))
                    rows.append((left, (left + right) / 2, right))
                    point = QPointF(item.layout._cursor_x(line, len(content)), line.naturalTextRect().center().y())
                    self.assertEqual(item.layout.hitTest(point, Qt.HitTestAccuracy.FuzzyHit),
                                     block.position() + len(content))
                self.assertAlmostEqual(rows[0][1], item.logical_unpadded_rect().center().x(), delta=.05)
                for row in rows[1:]:
                    self.assertAlmostEqual(row[alignment], rows[0][alignment], delta=.05)
        item.set_bubble_shape(shape, False, QRectF(*frame))
        self.assertAlmostEqual(item.document().firstBlock().layout().lineAt(0).naturalTextRect().left(),
                               item.logical_unpadded_rect().left(), delta=.05)

    @patch.object(pcfg, 'bubble_margin_ratio', .75)
    def test_shared_edge_is_clamped_by_each_lines_own_far_margin(self) -> None:
        # The second band is only half as long. The longer first line can
        # extend beyond its neighbor's far edge while both keep their margin.
        for vertical, text in ((False, 'A wider line\nA wide line'), (True, '天地玄黄宇宙\n天地玄黄宇')):
            for alignment in (0, 2):
                with self.subTest(vertical=vertical, alignment=alignment):
                    points = [(0, 0), (1, 0), (1, .5), (.5, .5), (.5, 1), (0, 1)]
                    if alignment == 2:
                        points = [(1 - x, y) for x, y in points]
                    if vertical:
                        points = [(1 - y, x) for x, y in points]
                    frame = (0, 0, 200, 400) if vertical else (0, 0, 400, 200)
                    item = self.item(text, vertical=vertical, shape=False)
                    item.setAlignment(alignment)
                    item.setVerticalAlignment(alignment)
                    shape = BubbleShape(frame, tuple(point * 3 for point in points))
                    item.set_bubble_shape(shape, True, QRectF(*frame))
                    self.assertFalse(item.layout.flow_overflow)
                    self.assertEqual(item.layout.flow_line, 2)
                    if vertical:
                        ranges = [(ink.top(), ink.bottom()) for ink in self.column_ink(item).values()]
                    else:
                        rows = [item.document().findBlockByNumber(i).layout().lineAt(0).naturalTextRect()
                                for i in (0, 1)]
                        ranges = [(row.left(), row.right()) for row in rows]
                    if alignment == 2:
                        ranges = [(400 - high, 400 - low) for low, high in ranges]
                    (first, far), (second, near) = ranges
                    self.assertAlmostEqual(first, second, delta=.05)
                    self.assertGreater(far, near)
                    slot = item.layout.flow_slots[1]
                    margin = max(4., .75 * (slot.width() if vertical else slot.height()))
                    self.assertAlmostEqual(near, 200 - margin, delta=1.)

    def test_continuation_rows_keep_distinct_selected_space_cells_after_centering(self) -> None:
        item = self.item('AAAA' + ' ' * 44 + 'B', shape=False)
        frame = (0, 0, 120, 320)
        item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
        for alignment in (0, 2):
            item.setAlignment(alignment)
            self.assertFalse(item.layout.flow_overflow)
            caret = item.layout.source_cursor_rect(17)
            self.assertGreater(item.layout.source_cursor_rect(32).top(), caret.top())
            point = caret.center() + QPointF(2., 0.)
            self.assertEqual(item.layout.hitTest(point, Qt.HitTestAccuracy.FuzzyHit), 17)
            selection = QAbstractTextDocumentLayout.Selection()
            cursor = QTextCursor(item.document())
            cursor.setPosition(17)
            cursor.setPosition(18, QTextCursor.MoveMode.KeepAnchor)
            selection.cursor = cursor
            selection.format = QTextCharFormat()
            selection.format.setBackground(Qt.GlobalColor.red)
            context = QAbstractTextDocumentLayout.PaintContext()
            context.selections = [selection]
            image = QImage(120, 320, QImage.Format.Format_ARGB32)
            image.fill(0)
            painter = QPainter(image)
            try:
                item.layout.draw(painter, context)
            finally:
                painter.end()
            self.assertEqual(image.pixelColor(point.toPoint()), Qt.GlobalColor.red)

    def test_vertical_alignment_defaults_and_round_trip(self) -> None:
        for horizontal in (0, 1, 2):
            old = TextBlock(fontformat={'vertical': True, 'alignment': horizontal})
            self.assertEqual(old.fontformat.vertical_alignment, VerticalAlignment.Top)
        for value in (None, 'bottom', [], {}, True, 1.0, -1, 3):
            with self.subTest(value=value), self.assertLogs(FONT_LOGGER, 'WARNING'):
                fmt = FontFormat(vertical_alignment=value, font_size=37)
                self.assertEqual(fmt.vertical_alignment, VerticalAlignment.Top)
                self.assertEqual(fmt.font_size, 37)
            with self.assertRaises(ValueError):
                fmt.vertical_alignment = value
        for alignment in VerticalAlignment:
            fmt = FontFormat(vertical_alignment=alignment)
            loaded = FontFormat(**json.loads(json.dumps(fmt.to_serializable_dict())))
            self.assertEqual(loaded.vertical_alignment, alignment)

    def test_vertical_top_center_bottom_keeps_ink_and_carets_together(self) -> None:
        for shape in (False, True):
            item = self.item('天地玄黄\n宇宙', vertical=True, shape=shape)
            self.assertFalse(fit_text_in_shape(item, auto_size=False, use_bubble_frame=shape).overflow)
            original = None
            for alignment in (0, 1, 2, 0):
                with self.subTest(shape=shape, alignment=alignment):
                    item.setVerticalAlignment(alignment)
                    columns = self.column_ink(item)
                    self.assertEqual(len(columns), 2)
                    padding = item.layout.effectPadding()
                    top, bottom = padding, padding + item.layout.available_height
                    if shape:
                        center = item.logical_unpadded_rect().center().y()
                        longest = max(columns.values(), key=QRectF.height)
                        self.assertAlmostEqual(longest.center().y(), center, delta=.05)
                        top, bottom = longest.top(), longest.bottom()
                    if alignment == 1:
                        self.assertTrue(all(abs(ink.center().y() - (top + bottom) / 2) < .05 for ink in columns.values()))
                    elif alignment == 2:
                        self.assertTrue(all(abs(ink.bottom() - bottom) < .05 for ink in columns.values()))
                    elif shape:
                        self.assertTrue(all(abs(ink.top() - top) < .05 for ink in columns.values()))
                    if alignment == 0:
                        if original is not None:
                            self.assertEqual(columns, original)
                        original = columns
                    for position in (0, 5):
                        caret = item.layout.source_cursor_rect(position)
                        self.assertEqual(item.layout.hitTest(QPointF(caret.center().x(), caret.top()), Qt.HitTestAccuracy.FuzzyHit), position)
                    caret = item.layout.source_cursor_rect(0)
                    for _ in range(3):
                        item.layout.reLayout()
                        self.assertEqual(item.layout.source_cursor_rect(0), caret)

    def test_overflow_columns_keep_vertical_alignment_after_resize(self) -> None:
        block = TextBlock(
            _bounding_rect=[0, 0, 315, 477], translation='刚才那位是……雨宫雫小姐吧？',
            bubble_shape=self.shape(), bubble_layout=True, text_layout_version=1,
            fontformat=FontFormat(font_family='Arial', font_size=96, vertical=True, alignment=1),
        )
        item = TextBlkItem(block, 0)
        self.addCleanup(item.deleteLater)
        item.setRect([0, 0, 483, 345])
        original_text = item.toPlainText()
        original_size = item.layout.max_font_size(to_px=True)
        for alignment in (0, 1, 2):
            with self.subTest(alignment=alignment):
                item.setVerticalAlignment(alignment)
                self.assertTrue(item.layout.flow_overflow)
                columns = self.column_ink(item)
                self.assertGreaterEqual(len(columns), 3)
                positions = [(ink.top(), ink.center().y(), ink.bottom())[alignment]
                             for ink in columns.values()]
                self.assertLess(max(positions) - min(positions), .05)
                # The final overflow column must remain editable after moving.
                position = len(original_text) - 1
                caret = item.layout.source_cursor_rect(position)
                self.assertEqual(item.layout.hitTest(QPointF(caret.center().x(), caret.top()),
                                                    Qt.HitTestAccuracy.FuzzyHit), position)
                self.assertEqual(item.toPlainText(), original_text)
                self.assertEqual(item.layout.max_font_size(to_px=True), original_size)
                item.layout.reLayout()
                self.assertEqual(self.column_ink(item), columns)

    def test_overflow_group_alignment_and_paint_bounds_follow_all_columns(self) -> None:
        block = TextBlock(
            _bounding_rect=[0, 0, 315, 477], translation='刚才那位是……雨宫雫小姐吧？',
            bubble_shape=self.shape(), bubble_layout=True, text_layout_version=1,
            fontformat=FontFormat(font_family='Arial', font_size=96, vertical=True,
                                  alignment=1, vertical_alignment=1),
        )
        item = TextBlkItem(block, 0)
        self.addCleanup(item.deleteLater)
        item.setRect([40, 80, 184, 246])
        frame = list(item.blk._bounding_rect)
        scene = QGraphicsScene()
        scene.addItem(item)
        try:
            for alignment in (0, 1, 2):
                with self.subTest(alignment=alignment):
                    item.setAlignment(alignment)
                    self.assertTrue(item.layout.flow_overflow)
                    ink = QRectF()
                    for column in self.column_ink(item).values():
                        ink = ink.united(column)
                    logical = item.logical_unpadded_rect()
                    self.assertAlmostEqual(ink.center().x(), logical.center().x(), delta=.05)
                    self.assertTrue(item.boundingRect().contains(ink))
                    self.assertTrue(item.shape().boundingRect().contains(ink))
                    self.assertEqual(item.blk._bounding_rect, frame)
                    item.layout.reLayout()
                    settled = QRectF()
                    for column in self.column_ink(item).values():
                        settled = settled.united(column)
                    self.assertEqual(settled, ink)
        finally:
            scene.removeItem(item)

    def test_overflow_scene_render_keeps_every_glyph(self) -> None:
        block = TextBlock(
            _bounding_rect=[40, 80, 184, 246], translation='刚才那位是……雨宫雫小姐吧？',
            bubble_shape=self.shape(), bubble_layout=True, text_layout_version=1,
            fontformat=FontFormat(font_family='Arial', font_size=96, vertical=True,
                                  alignment=1, vertical_alignment=1),
        )
        item = TextBlkItem(block, 0)
        self.addCleanup(item.deleteLater)
        scene = QGraphicsScene()
        scene.addItem(item)
        try:
            for width in (394, 184, 394):
                item.setRect([40, 80, width, 246])
                self.assertTrue(item.layout.flow_overflow)
                ink = QRectF()
                for column in self.column_ink(item).values():
                    ink = ink.united(column)
                area = ink.united(item.logical_unpadded_rect()).adjusted(-10, -10, 10, 10).toAlignedRect()
                images = []
                for direct in (False, True):
                    image = QImage(area.size(), QImage.Format.Format_ARGB32)
                    image.fill(Qt.GlobalColor.white)
                    painter = QPainter(image)
                    if direct:
                        painter.translate(-area.left(), -area.top())
                        item.layout.draw(painter, QAbstractTextDocumentLayout.PaintContext())
                    else:
                        scene.render(painter, QRectF(0, 0, area.width(), area.height()),
                                     QRectF(area).translated(item.pos()))
                    painter.end()
                    images.append(image)
                self.assertEqual(images[0], images[1])
        finally:
            scene.removeItem(item)

    def test_vertical_fit_accepts_native_font_ink_wider_than_ordinary_bounds(self) -> None:
        # CoreText can report wider tight ink than ordinary bounds at these sizes.
        with patch.object(shared, 'LDPI', self.app.primaryScreen().logicalDotsPerInch()):
            for family in ('Microsoft YaHei UI', 'Arial'):
                for size in (9., 24., 30., 40.):
                    with self.subTest(family=family, size=size):
                        item = self.item('我今天一大早就遇到一个怪人……', vertical=True)
                        item.setFontFamily(family)
                        item.setFontSize(size * 72 / shared.LDPI)
                        result = fit_text_in_shape(item, auto_size=False, use_bubble_frame=True)
                        self.assertFalse(result.overflow)
                        self.assertAlmostEqual(result.font_size, size, delta=.1)

    def test_vertical_inline_alignment_tracks_height_resize(self) -> None:
        for alignment in (0, 1, 2):
            with self.subTest(alignment=alignment):
                item = self.item('天地玄黄\n宇宙', vertical=True, shape=False)
                item.setVerticalAlignment(alignment)
                before = item.layout.source_cursor_rect(0)
                rect = QRectF(*item.blk._bounding_rect)
                rect.setHeight(rect.height() + 120)
                item.setRect(rect)
                after = item.layout.source_cursor_rect(0)
                self.assertAlmostEqual(after.top() - before.top(), alignment * 60, delta=.05)
                rect.setWidth(rect.width() + 80)
                item.setRect(rect)
                self.assertAlmostEqual(item.layout.source_cursor_rect(0).top(), after.top(), delta=.05)
                self.assertEqual(item.toPlainText(), '天地玄黄\n宇宙')

    def test_free_text_fit_tolerates_subpixel_font_bearings(self) -> None:
        with patch.object(shared, 'LDPI', self.app.primaryScreen().logicalDotsPerInch()):
            item = self.item('如果母亲非常勤劳，女儿最终可能什么都做不了，这确实是事实。',
                             vertical=True, shape=False)
            item.setFontFamily('Microsoft YaHei UI')
            item.setFontSize(14 * 72 / shared.LDPI)
            result = fit_text_in_shape(item, auto_size=False, bounding_rect=QRectF(0, 0, 114, 138))
            self.assertFalse(result.overflow)
            self.assertAlmostEqual(result.font_size, 14, delta=.1)

    def test_balanced_breaks_fit_without_shrinking_or_changing_translation(self) -> None:
        mask = np.zeros((200, 200), np.uint8)
        cv2.ellipse(mask, (100, 100), (90, 90), 0, 0, 360, 1, -1)
        block = TextBlock(
            _bounding_rect=[0, 0, 220, 300], translation='我今天一大早就遇到一个怪人……',
            bubble_shape=trace_bubble(mask, (200, 200)), bubble_layout=True,
            fontformat=FontFormat(font_family='Arial', font_size=30, alignment=1, letter_spacing=1.15),
        )
        item = TextBlkItem(block, 0)
        self.addCleanup(item.deleteLater)
        result = fit_text_in_shape(item, auto_size=False)
        self.assertFalse(result.overflow)
        self.assertAlmostEqual(result.font_size, 30, delta=.1)
        self.assertEqual(item.toPlainText(), block.translation)
        layout = item.document().firstBlock().layout()
        lengths = [layout.lineAt(i).textLength() for i in range(layout.lineCount())]
        self.assertLessEqual(max(lengths) - min(lengths), 1)
        result = fit_text_in_shape(item, auto_size=True)
        self.assertFalse(result.overflow)
        layout = item.document().firstBlock().layout()
        ends = {layout.lineAt(i).textStart() + layout.lineAt(i).textLength()
                for i in range(layout.lineCount())}
        self.assertTrue(ends.isdisjoint({13, 14}))  # Keep the final ellipsis run attached.

    def test_native_bubble_fitting_rejects_emergency_word_breaks(self) -> None:
        for vertical in (False, True):
            for suffix in ('مرحبا', '東京'):
                with self.subTest(vertical=vertical, suffix=suffix):
                    text = 'abcdefghij ' + suffix
                    item = self.item(text, vertical=vertical, shape=False)
                    frame = (0, 0, 340, 220) if vertical else (0, 0, 110, 340)
                    item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
                    if suffix == '東京':
                        apply_ruby(item.document().find(suffix), 'group', 'とうきょう')
                    result = fit_text_in_shape(item, auto_size=True)
                    self.assertFalse(result.overflow)
                    self.assertEqual(item.toPlainText(), text)
                    self.assertGreaterEqual(item.layout.flow_actual_ends[0], len('abcdefghij '))

    def test_long_documents_keep_native_wrapping_when_balancing_is_bounded(self) -> None:
        text = '文' * 1100
        item = self.item(text)
        item.setRect([0, 0, 1700, 1700])
        item.setFontSize(9)
        result = fit_text_in_shape(item, auto_size=False)
        self.assertFalse(result.overflow)
        self.assertEqual(item.toPlainText(), text)

    def test_balanced_capacity_keeps_discardable_line_end_spacing(self) -> None:
        units = [FlowUnit(1, 15., 5., True, False, 0.), FlowUnit(2, 15., 5., True, True, 0.)]
        self.assertEqual(balanced_flow_breaks(units, [10., 10.]).ends, [1, 2])
        self.assertIsNone(balanced_flow_breaks(units, [9., 9.]))
        self.assertIsNone(balanced_flow_breaks(units, [19.]))

    def test_english_breaks_score_phrases_across_spaces_and_emoji(self) -> None:
        item = self.item('Stop! Now, go and find the notebook. 😀 Go home.')
        item.setFontSize(14)
        text = item.toPlainText().encode('utf-16-le')
        scores = {text[:unit.end * 2].decode('utf-16-le').rstrip(): unit.penalty
                  for unit in measure_flow_units(item.layout, False)}
        self.assertLess(scores['Stop!'], scores['Stop! Now,'])
        self.assertLess(scores['Stop! Now,'], scores['Stop! Now, go'])
        self.assertLess(scores['Stop! Now, go'], scores['Stop! Now, go and find'])
        self.assertLess(scores['Stop! Now, go and find'], scores['Stop! Now, go and find the'])
        self.assertEqual(scores['Stop! Now, go and find the notebook.'], scores['Stop!'])
        self.assertEqual(scores['Stop! Now, go and find the notebook. 😀 Go home.'], scores['Stop!'])

    def test_english_word_measurements_keep_hanging_spaces_when_reflowing(self) -> None:
        item = self.item('one two three four seven eight nine ten')
        item.setFontSize(14)
        item.setLetterSpacing(1.15)
        measurements = []
        for width in (180, 700):
            item.setRect([0, 0, width, 500])
            units = measure_flow_units(item.layout, False)
            measurements.append([(unit.end, unit.advance, unit.trailing) for unit in units])
        np.testing.assert_allclose(measurements[0], measurements[1], atol=.05)
        self.assertTrue(all(trailing > 0 for _, _, trailing in measurements[0][:-1]))

    def test_phrase_scoring_keeps_whole_words_after_long_mixed_script_tokens(self) -> None:
        prefix = 'x' * 10000 + '文'
        for word, expected in (('', 100.), ('within', 100.), ('thereof', 100.),
                               (' FROM ', 300.), ('with', 300.), ('the', 300.)):
            with self.subTest(word=word):
                self.assertEqual(_flow_break_penalty(prefix + word, 'book'), expected)

    def test_horizontal_free_text_fit_does_not_gain_capacity_by_splitting_words(self) -> None:
        for family in ('Arial', 'Times New Roman', 'Comic Sans MS'):
            with self.subTest(family=family):
                item = self.item('Put the notebook beside the refrigerator.', shape=False)
                item.setFontFamily(family)
                item.setRect([0, 0, 140, 400])
                original = item.toPlainText()
                result = fit_text_in_shape(item, auto_size=True)
                self.assertFalse(result.overflow)
                self.assertEqual(item.toPlainText(), original)
                item.layout.reLayout()
                block = item.document().firstBlock()
                finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Line, block.text())
                for index in range(block.layout().lineCount()):
                    line = block.layout().lineAt(index)
                    finder.setPosition(line.textStart() + line.textLength())
                    self.assertTrue(finder.isAtBoundary())

    def test_horizontal_word_that_cannot_fit_reports_overflow_at_the_floor(self) -> None:
        text = 'supercalifragilisticexpialidocious'
        item = self.item(text, shape=False)
        item.setRect([0, 0, 20, 400])
        with patch('ballontranslator.ui.text_engine.bubble_layout.LOGGER.warning') as warning:
            result = fit_text_in_shape(item, auto_size=True)
        self.assertTrue(result.overflow)
        self.assertAlmostEqual(result.font_size, 9., delta=.1)
        self.assertEqual(item.toPlainText(), text)
        warning.assert_called_once()

    def test_word_insertion_keeps_occupied_flow_bands_and_editing_history(self) -> None:
        text = 'Hey, what do you think of Sakamoto, Mei?'

        def positions(item: TextBlkItem) -> tuple[QPointF, ...]:
            layout = item.document().firstBlock().layout()
            return tuple(layout.lineAt(i).position() for i in range(layout.lineCount()))

        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                item = self.item(text, vertical=vertical)
                if not vertical:
                    shape = BubbleShape.rectangle((10, 20, 248, 342))
                    item.set_bubble_shape(shape, True, QRectF(*shape.frame))
                self.assertFalse(fit_text_in_shape(item, auto_size=True).overflow)
                frame = item.absBoundingRect(qrect=True)
                size = item.layout.max_font_size(to_px=True)
                before = positions(item)
                cursor = QTextCursor(item.document())
                cursor.setPosition(text.index('Sakamoto') + 3)
                cursor.insertText('s')
                after = positions(item)
                self.assertTrue(item.layout.flow_overflow)
                self.assertEqual(item.layout.flow_line, len(item.layout.flow_slots))
                self.assertEqual(item.absBoundingRect(qrect=True), frame)
                self.assertEqual(item.layout.max_font_size(to_px=True), size)
                self.assertLess((after[0] - before[0]).manhattanLength(),
                                item.layout.flow_step)
                if vertical:
                    point = item.layout.source_cursor_rect(0).center()
                else:
                    line = item.document().firstBlock().layout().lineAt(0)
                    point = QPointF(item.layout._cursor_x(line, 0), line.y() + line.height() / 2)
                self.assertEqual(item.layout.hitTest(point, Qt.HitTestAccuracy.FuzzyHit), 0)
                item.undo()
                self.assertEqual(item.toPlainText(), text)
                self.assertEqual(positions(item), before)
                item.redo()
                self.assertEqual(item.toPlainText(), text.replace('Sakamoto', 'Saksamoto'))
                self.assertEqual(positions(item), after)
                item.blk.rich_text = item.toHtml()
                restored = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
                loaded = TextBlkItem(restored, 0)
                self.addCleanup(loaded.deleteLater)
                self.assertEqual(positions(loaded), after)
                self.assertTrue(loaded.layout.flow_overflow)
                self.assertFalse(fit_text_in_shape(loaded, auto_size=True).overflow)
                self.assertLess(loaded.layout.max_font_size(to_px=True), size)

    def test_vertical_word_overflow_keeps_columns_in_their_bubble_slots(self) -> None:
        text = 'Hey, what do you think of Sakamoto, Mei?'
        for alignment in (0, 2):
            with self.subTest(alignment=alignment):
                item = self.item(text, vertical=True)
                shape = BubbleShape.rectangle((10, 20, 248, 342))
                item.set_bubble_shape(shape, True, QRectF(*shape.frame))
                item.setAlignment(alignment)
                self.assertFalse(fit_text_in_shape(item, auto_size=True).overflow)
                columns = item.layout.flow_line
                first_x = item.layout.source_cursor_rect(0).x()
                cursor = QTextCursor(item.document())
                cursor.setPosition(text.index('Sakamoto') + 3)
                cursor.insertText('s')
                self.assertTrue(item.layout.flow_overflow)
                self.assertEqual(item.layout.flow_line, columns)
                self.assertEqual(item.layout.flow_line, len(item.layout.flow_slots))
                self.assertAlmostEqual(item.layout.source_cursor_rect(0).x(), first_x, delta=.05)

    def test_horizontal_bubble_fits_and_centers_actual_ink_across_fonts(self) -> None:
        for family in ('Arial', 'Times New Roman', 'Comic Sans MS'):
            with self.subTest(family=family):
                shape = BubbleShape.rectangle((0, 0, 260, 130))
                block = TextBlock(
                    _bounding_rect=list(shape.frame), translation='...',
                    bubble_shape=shape, bubble_layout=True,
                    fontformat=FontFormat(font_family=family, font_size=24, alignment=1),
                )
                item = TextBlkItem(block, 0)
                self.addCleanup(item.deleteLater)
                result = fit_text_in_shape(item, auto_size=True)
                self.assertFalse(result.overflow)
                self.assertGreater(result.font_size, shape.frame[3])
                line = item.document().firstBlock().layout().lineAt(0)
                ink = glyph_geometry(line, 0, line.textLength(), QPointF(), QTransform(), 0.).bounds
                frame = item.logical_unpadded_rect()
                self.assertTrue(frame.contains(ink))
                self.assertAlmostEqual(ink.center().y(), frame.center().y(), delta=2.)

    def test_inline_hard_breaks_and_emoji_keep_their_authored_rows(self) -> None:
        item = self.item('placeholder')
        item.load_rich_text_html('<p>A😀<br/><br/>B</p>')
        before = item.toPlainText()
        result = fit_text_in_shape(item, auto_size=True, use_bubble_frame=True)
        self.assertFalse(result.overflow)
        self.assertEqual(item.toPlainText(), before)
        self.assertEqual(item.document().blockCount(), 1)
        self.assertEqual(item.document().firstBlock().layout().lineCount(), 3)

    def test_manual_size_and_frame_survive_fit_and_overflow_is_reported(self) -> None:
        item = self.item('Keep the chosen size. ' * 12)
        item.setRect([30, 40, 100, 50])
        rect = item.absBoundingRect(qrect=True)
        size = item.layout.max_font_size(to_px=True)
        with patch('ballontranslator.ui.text_engine.bubble_layout.LOGGER.warning') as warning:
            result = fit_text_in_shape(item, auto_size=False)
        self.assertTrue(result.overflow)
        warning.assert_called()
        self.assertEqual(item.layout.max_font_size(to_px=True), size)
        self.assertEqual(item.absBoundingRect(qrect=True), rect)
        layout = item.document().firstBlock().layout()
        self.assertGreater(len({layout.lineAt(i).y() for i in range(layout.lineCount())}), 1)

    def test_ruby_and_combined_runs_survive_fitting(self) -> None:
        for vertical in (False, True):
            item = self.item('東京で12人に会いました。', vertical=vertical)
            cursor = QTextCursor(item.document())
            cursor.setPosition(0)
            cursor.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
            apply_ruby(cursor, 'group', 'とうきょう')
            if vertical:
                cursor.setPosition(3)
                cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
                apply_text_combine_upright(cursor, True)
            for alignment in ((0, 1, 2) if vertical else (0,)):
                item.setVerticalAlignment(alignment)
                result = fit_text_in_shape(item, auto_size=True, use_bubble_frame=True)
                self.assertFalse(result.overflow)
                self.assertEqual(item.toPlainText(), '東京で12人に会いました。')
                self.assertEqual(len(ruby_containers(item.document())), 1)
                if vertical:
                    self.assertTrue(any(item.layout.text_combine_ranges))

    def test_free_text_has_resolution_dependent_size_and_keeps_text(self) -> None:
        item = self.item('Large free text', shape=False)
        item.setRect([0, 0, 800, 300])
        result = fit_text_in_shape(item, auto_size=True)
        self.assertFalse(result.overflow)
        self.assertGreater(result.font_size, 24)
        self.assertEqual(item.toPlainText(), 'Large free text')

    def test_vertical_fitting_excludes_trailing_tracking_from_ink(self) -> None:
        item = self.item('似乎有些东西起到了弯曲的缠绕机制的作用，而且还有倾斜、松弛和末端的情况。', vertical=True, shape=False)
        item.setLetterSpacing(1.15)
        result = fit_text_in_shape(item, auto_size=True, bounding_rect=QRectF(0, 0, 562, 173))
        self.assertFalse(result.overflow)
        self.assertGreater(result.font_size, 9)

    def test_vertical_bubble_centers_columns_including_blank_paragraphs(self) -> None:
        item = self.item('我们\n\n中', vertical=True)
        original = None
        for alignment in (0, 1, 2):
            item.setAlignment(alignment)
            self.assertFalse(item.layout.flow_overflow)
            self.assertEqual(item.layout.flow_line, 3)
            columns = list(self.column_ink(item).values())
            self.assertEqual(len(columns), 2)
            self.assertAlmostEqual(columns[0].united(columns[1]).center().x(),
                                   item.logical_unpadded_rect().center().x(), delta=2.)
            if original is not None:
                self.assertEqual(columns, original)
            original = columns

    def test_formatting_after_emoji_and_undo_round_trip(self) -> None:
        item = self.item('A😀B\n\nThis stays a paragraph.')
        cursor = QTextCursor(item.document())
        cursor.setPosition(3)
        cursor.setPosition(4, QTextCursor.MoveMode.KeepAnchor)
        fmt = cursor.charFormat()
        fmt.setForeground(QColor('red'))
        cursor.setCharFormat(fmt)
        old_html, old_rect = item.toHtml(), item.absBoundingRect(qrect=True)
        old_flow = (item.blk.bubble_layout, item.fontformat.font_size)
        editor = TransTextEdit(0, None)
        self.addCleanup(editor.deleteLater)
        editor.setPlainText(item.toPlainText())
        def layout(target: TextBlkItem) -> bool:
            fit_text_in_shape(target, auto_size=True, use_bubble_frame=True)
            return True
        command = AutoLayoutCommand([item], [editor], layout)
        new_html = item.toHtml()
        cursor.setPosition(3)
        cursor.setPosition(4, QTextCursor.MoveMode.KeepAnchor)
        self.assertEqual(cursor.charFormat().foreground().color(), QColor('red'))
        command.redo()
        command.undo()
        self.assertEqual(item.blk.bubble_layout, old_flow[0])
        self.assertEqual(item.toHtml(), old_html)
        self.assertEqual(item.absBoundingRect(qrect=True), old_rect)
        command.redo()
        self.assertTrue(item.blk.bubble_layout)
        self.assertEqual(item.toHtml(), new_html)
        self.assertEqual(editor.toPlainText(), item.toPlainText())

    def test_legacy_format_restoration_uses_utf16_positions(self) -> None:
        item = self.item('A😀B')
        cursor = QTextCursor(item.document())
        cursor.setPosition(3)
        cursor.setPosition(4, QTextCursor.MoveMode.KeepAnchor)
        fmt = cursor.charFormat()
        fmt.setForeground(QColor('red'))
        cursor.setCharFormat(fmt)
        formats = item.get_char_fmts()
        item.setPlainText('A😀\nB')
        SceneTextManager.restore_charfmts(None, item, 'A😀B', 'A😀\nB', formats)
        cursor.setPosition(4)
        cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
        self.assertEqual(cursor.charFormat().foreground().color(), QColor('red'))

    def test_project_reload_and_export_share_flow(self) -> None:
        item = self.item('A persisted bubble with enough text to wrap.')
        fit_text_in_shape(item, auto_size=True, use_bubble_frame=True)
        item.blk.rich_text = item.toHtml()
        restored = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
        loaded = TextBlkItem(restored, 0)
        self.addCleanup(loaded.deleteLater)
        self.assertEqual(loaded.toPlainText(), item.toPlainText())
        self.assertEqual(loaded.layout.flow_line, item.layout.flow_line)
        scene = QGraphicsScene()
        scene.addItem(loaded)
        image = QImage(800, 600, QImage.Format.Format_ARGB32)
        image.fill(QColor('white'))
        painter = QPainter(image)
        scene.render(painter, QRectF(0, 0, 800, 600), QRectF(0, 0, 800, 600))
        painter.end()
        self.assertTrue(any(image.pixelColor(x, y) != QColor('white')
                            for y in range(0, 500, 5) for x in range(0, 600, 5)))
        scene.removeItem(loaded)

    def test_rendered_ink_stays_inside_ellipse_in_both_modes(self) -> None:
        for vertical in (False, True):
            item = self.item('形の中に翻訳した文章を配置します。複数の行も確認します。', vertical=vertical)
            self.assertFalse(fit_text_in_shape(item, auto_size=True, use_bubble_frame=True).overflow)
            rect = item.absBoundingRect(qrect=True)
            width, height = int(rect.width()), int(rect.height())
            image = QImage(width, height, QImage.Format.Format_ARGB32)
            image.fill(0)
            scene = QGraphicsScene()
            scene.addItem(item)
            painter = QPainter(image)
            scene.render(painter, QRectF(0, 0, width, height), rect)
            painter.end()
            scene.removeItem(item)
            bits = image.constBits()
            if hasattr(bits, 'setsize'):
                bits.setsize(image.sizeInBytes())
            ink = np.frombuffer(bits, np.uint8).reshape(height, width, 4)[..., 3] > 40
            allowed = np.zeros((height, width), np.uint8)
            cv2.ellipse(allowed, (width // 2, height // 2), (width // 2, height // 2), 0, 0, 360, 1, -1)
            allowed = cv2.dilate(allowed, np.ones((3, 3), np.uint8))
            self.assertTrue(ink.any())
            self.assertFalse(np.any(ink & (allowed == 0)))

    @staticmethod
    def _tracking_signature(item: TextBlkItem) -> tuple:
        if item.fontformat.vertical:
            spaces = tuple(
                (
                    int(trailing),
                    int(leading),
                    tuple(float(value) for value in offsets),
                    int(position),
                )
                for trailing, leading, offsets, position
                in item.layout.line_spaces_lst[0]
            )
            return spaces
        line = item.document().firstBlock().layout().lineAt(0)
        return (
            float(line.naturalTextWidth()),
            float(line.x()),
            float(line.y()),
        )

    def test_koharu_margin_schedule_uses_configured_final_stop(self) -> None:
        from ballontranslator.ui.text_engine.koharu_layout import koharu_margins

        cases = (
            (.75, (1.0, .875, .75)),
            (.8, (1.0, .875, .8)),
            (.875, (1.0, .875)),
            (.9, (1.0, .9)),
            (.5, (1.0, .875, .75, .5)),
            (1.0, (1.0,)),
            (0.0, (1.0, .875, .75, 0.0)),
        )
        for configured, expected in cases:
            with self.subTest(configured=configured), \
                    patch.object(pcfg, 'bubble_margin_ratio', configured):
                self.assertEqual(koharu_margins(), expected)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_overflow_keeps_set_size_reflows_and_reloads(self) -> None:
        frames = ((0, 0, 200, 180), (350, 0, 140, 200), (900, 0, 90, 130))
        texts = ('你好', '今天天气不错', '这是一段很长很长的自动排版测试文字需要溢出气泡')
        items = []
        for frame, text in zip(frames, texts):
            item = self.item(text, vertical=True, shape=False)
            item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
            item.blk._source_font_size = 24.
            items.append(item)
        fits = [TextFit(item, auto_size=True) for item in items]
        limit_dialogue_sizes(fits)
        self.assertEqual([fit.plan.overflowed for fit in fits], [False, False, True])
        self.assertTrue(fits[2].plan.overflowed)
        self.assertAlmostEqual(fits[2].margin_ratio, .75)
        results = [fit.apply() for fit in fits]
        self.assertEqual([result.overflow for result in results], [False, False, True])
        self.assertTrue(items[2].layout.flow_overflow)
        self.assertEqual([item.toPlainText() for item in items], list(texts))
        self.assertAlmostEqual(items[2].blk.fontformat.font_size, results[2].font_size, delta=.05)

        restored = TextBlock(**json.loads(json.dumps(items[2].blk, cls=TextBlkEncoder)))
        loaded = TextBlkItem(restored, 0)
        self.addCleanup(loaded.deleteLater)
        self.assertTrue(loaded.layout.flow_overflow)
        self.assertTrue(loaded.layout.koharu_plan.overflowed)
        self.assertEqual(len(loaded.layout.koharu_plan.slots), len(fits[2].plan.slots))
        self.assertAlmostEqual(loaded.blk.fontformat.font_size, results[2].font_size, delta=.05)
        self.assertEqual(loaded.toPlainText(), texts[2])

        # Re-running the page policy settles on the same overflowing plan.
        again = [TextFit(item, auto_size=True) for item in items]
        limit_dialogue_sizes(again)
        rerun = [fit.apply() for fit in again]
        self.assertEqual([result.overflow for result in rerun], [False, False, True])
        self.assertEqual([fit.plan.overflowed for fit in again], [False, False, True])
        self.assertEqual(again[2].plan.breaks, fits[2].plan.breaks)
        self.assertAlmostEqual(again[2].fitted, fits[2].fitted, delta=.05)

    def test_koharu_tracking_matches_identity_and_preserves_rich_text(self) -> None:
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                with patch.object(pcfg, 'koharu_font_sizing_flag', True):
                    plain = self.item('Koharu tracking', vertical=vertical)
                    tracked = self.item('Koharu tracking', vertical=vertical)
                    for item, spacing in ((plain, 1.0), (tracked, 1.15)):
                        item.fontformat.letter_spacing = spacing
                        item.layout.letter_spacing = spacing
                        if spacing != 1.0:
                            cursor = QTextCursor(item.document())
                            cursor.select(QTextCursor.SelectionType.Document)
                            apply_letter_spacing(
                                cursor, spacing, vertical=vertical
                            )
                        rich_text = tracked.toHtml()
                        item.layout.reLayoutEverything()

                    self.assertEqual(
                        self._tracking_signature(plain),
                        self._tracking_signature(tracked),
                    )
                    self.assertEqual(tracked.toHtml(), rich_text)
                    self.assertEqual(
                        tracked.fontformat.letter_spacing, 1.15
                    )
                    fragment = tracked.document().firstBlock().begin().fragment()
                    self.assertEqual(
                        letter_spacing_value(
                            fragment.charFormat(),
                            1.0,
                        ),
                        1.15,
                    )

    def test_disabled_koharu_mode_keeps_legacy_tracking(self) -> None:
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                with patch.object(pcfg, 'koharu_font_sizing_flag', False):
                    plain = self.item('Track', vertical=vertical)
                    tracked = self.item('Track', vertical=vertical)
                    for item, spacing in ((plain, 1.0), (tracked, 1.15)):
                        item.fontformat.letter_spacing = spacing
                        item.layout.letter_spacing = spacing
                        cursor = QTextCursor(item.document())
                        cursor.select(QTextCursor.SelectionType.Document)
                        apply_letter_spacing(
                            cursor, spacing, vertical=vertical
                        )
                        item.layout.reLayoutEverything()

                    if vertical:
                        plain_offsets = plain.layout.line_spaces_lst[0][0][2]
                        tracked_offsets = tracked.layout.line_spaces_lst[0][0][2]
                        self.assertGreater(
                            tracked_offsets[-1] - tracked_offsets[0],
                            plain_offsets[-1] - plain_offsets[0] + 1.0,
                        )
                    else:
                        plain_line = plain.document().firstBlock().layout().lineAt(0)
                        tracked_line = tracked.document().firstBlock().layout().lineAt(0)
                        self.assertGreater(
                            tracked_line.naturalTextWidth(),
                            plain_line.naturalTextWidth() + 5.0,
                        )

    def test_koharu_chinese_breaks_use_precise_words_and_utf16_offsets(self) -> None:
        self.assertEqual(chinese_word_ranges('已经去了吗'), ((0, 2),))
        self.assertEqual(chinese_word_ranges('这家伙也好像'), ((1, 3), (4, 6)))
        self.assertEqual(chinese_word_ranges('对了、好了、去了'), ())
        self.assertEqual(chinese_word_ranges('😀手交'), ((2, 4),))

    def test_koharu_invalid_initial_room_preserves_active_contour(self) -> None:
        shape = BubbleShape.rectangle((20, 10, 80, 100))
        with patch('ballontranslator.utils.textblock.LOGGER.warning') as warning:
            block = TextBlock(translation='保留', bubble_shape=shape, bubble_layout=True,
                              koharu_initial_shape=shape)
        warning.assert_called()
        self.assertEqual(block.translation, '保留')
        self.assertEqual(block.bubble_shape, shape)
        self.assertIsNone(block.koharu_initial_shape)
        block.koharu_initial_shape = shape
        with self.assertRaises(ValueError):
            block.to_dict()

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_vertical_cells_after_emoji_preserve_hit_positions(self) -> None:
        text = '😀甲12乙!?丙…'
        item = self.item(text, vertical=True, shape=False)
        rect = QRectF(0, 0, 210, 326)
        item.set_bubble_shape(BubbleShape.rectangle(rect.getRect()), True, rect)
        result = fit_text_in_shape(item, auto_size=True, use_bubble_frame=True)
        self.assertFalse(result.overflow)
        block = item.document().firstBlock()
        layout = item.layout
        self.assertEqual(layout.flow_actual_ends, layout.koharu_plan.breaks)
        self.assertEqual(layout.flow_actual_ends[-1], 10)
        hits = []
        for index in range(block.layout().lineCount()):
            rect = layout.tate_chu_yoko_cell_rect(block, index)
            if rect is not None:
                hits.append(layout.hitTest(rect.center(), Qt.HitTestAccuracy.FuzzyHit))
        self.assertEqual(hits, [4, 7])
        self.assertEqual(item.toPlainText(), text)
        cursor = QTextCursor(item.document())
        cursor.setPosition(4)
        cursor.insertText('3')
        self.assertEqual(item.toPlainText(), '😀甲132乙!?丙…')
        self.assertEqual(layout.koharu_plan.breaks[-1], 11)
        item.document().undo()
        self.assertEqual(layout.koharu_plan.breaks[-1], 10)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_clearance_respects_other_source_bounds_and_legacy_rooms(self) -> None:
        items = [self.item('AB', vertical=True, shape=False) for _ in range(3)]
        for index, item in enumerate(items):
            frame = (20, 10, 80, 100) if not index else (index * 300, 10, 150, 300)
            item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
            item.blk._source_font_size = 28.
        target = items[0]
        original = TextFit(target, auto_size=True, use_bubble_frame=True)
        limit_dialogue_sizes([original], page_items=items)
        items[-1].blk.lines = [[[0, 76], [100, 76], [100, 105], [0, 105]]]
        result = fit_text_in_shape(target, auto_size=True, use_bubble_frame=True, page_items=items)
        self.assertLess(result.font_size, original.fitted)
        self.assertFalse(result.overflow)
        items[-1].blk.lines = []
        for item in items:
            item.blk._source_font_size = None
            item.blk.koharu_base_px = 28.
        result = fit_text_in_shape(target, auto_size=True, use_bubble_frame=True, page_items=items)
        self.assertFalse(result.overflow)
        self.assertLess(result.font_size, original.fitted)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_shared_rooms_balance_and_reload_without_expanding_again(self) -> None:
        items = [self.item(text, shape=False) for text in ('Hello world', 'Short')]
        for index, item in enumerate(items):
            frame = (index * 150, 0, 150, 300)
            item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
            item.blk.bubble_group = 'a' * 32
            item.blk._source_font_size = 24.
        fits = [TextFit(item, auto_size=True, use_bubble_frame=True) for item in items]
        limit_dialogue_sizes(fits, page_items=items)
        for fit in fits:
            self.assertFalse(fit.apply().overflow)
        self.assertAlmostEqual(fits[0].fitted, fits[1].fitted, delta=.05)
        restored = []
        for item in items:
            self.assertGreater(item.blk.bubble_shape.frame[2], 150.)
            block = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
            loaded = TextBlkItem(block, len(restored))
            self.addCleanup(loaded.deleteLater)
            self.assertEqual(loaded.layout.koharu_plan.breaks, item.layout.koharu_plan.breaks)
            restored.append(loaded)
        fit_text_in_shape(restored[0], auto_size=True, use_bubble_frame=True, page_items=restored)
        self.assertEqual(restored[0].blk.bubble_shape, items[0].blk.bubble_shape)
        self.assertAlmostEqual(restored[0].layout.max_font_size(to_px=True), fits[0].fitted, delta=.05)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_page_census_includes_disabled_contours_and_untranslated_sources(self) -> None:
        wrapped = self.item('Koharu page text')
        measured = self.item('Measured only')
        measured.set_bubble_shape(measured.blk.bubble_shape, False, measured.absBoundingRect(qrect=True))
        free = self.item('Title', shape=False)
        empty = self.item('', shape=False)
        items = [wrapped, measured, free, empty]
        for item, size in zip(items, (24., 26., 40., 42.)):
            item.blk._source_font_size = size
        fit = TextFit(wrapped, auto_size=True)
        with patch.object(koharu_layout, '_measure', wraps=koharu_layout._measure) as measure:
            limit_dialogue_sizes([fit], page_items=items)
        census = [call.args for call in measure.call_args_list[:2]]
        self.assertEqual([args[0] for args in census], [wrapped, measured])
        self.assertEqual([args[3:5] for args in census], [(40., 1.), (40., 1.)])
        self.assertIsNone(measured.layout.flow_profile)
        self.assertIsNotNone(fit.plan)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_free_boxes_keep_source_and_breaks_after_html_reload(self) -> None:
        sheet = QRectF(0, 0, 600, 400)
        for text, frame in (('Hello world', (200, 20, 180, 55)),
                            ('Hello world this is my test', (40, 80, 50, 180))):
            with self.subTest(text=text):
                item = self.item(text, shape=False)
                item.setRect(QRectF(*frame))
                item.blk._source_font_size = 24.
                result = fit_text_in_shape(item, auto_size=True, sheet=sheet)
                self.assertFalse(result.overflow)
                rect = item.absBoundingRect(qrect=True)
                self.assertTrue(sheet.contains(rect))
                if frame[2] == 50:
                    self.assertGreater(rect.width(), frame[2])
                    self.assertLessEqual(rect.width(), 2.5 * frame[2])
                    self.assertEqual(item.blk.koharu_source_rect, list(frame))
                item.blk.rich_text = item.toHtml()
                restored = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
                loaded = TextBlkItem(restored, 0)
                self.addCleanup(loaded.deleteLater)
                self.assertEqual(loaded.layout.flow_actual_ends, item.layout.koharu_plan.breaks)
                self.assertFalse(loaded.layout.flow_overflow)
                repeated = fit_text_in_shape(loaded, auto_size=True, sheet=sheet)
                self.assertEqual(repeated.font_size, result.font_size)
                self.assertEqual(loaded.absBoundingRect(qrect=True), rect)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_free_box_respects_panel_and_neighbour(self) -> None:
        sheet = QRectF(0, 0, 600, 400)
        item = self.item('A long caption outside a balloon', shape=False)
        item.blk._source_font_size = 24.
        item.blk.koharu_panel_rect = [80, 0, 120, 300]
        item.setRect([100, 80, 50, 180])
        neighbour = self.item('', shape=False)
        neighbour.setRect([174, 80, 30, 180])
        fit_text_in_shape(item, auto_size=True, page_items=[item, neighbour], sheet=sheet)
        rect = item.absBoundingRect(qrect=True)
        self.assertGreater(rect.width(), 50.)
        self.assertGreaterEqual(rect.left(), 86.)
        self.assertLessEqual(rect.right(), 162.)
        saved = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
        self.assertEqual(saved.koharu_panel_rect, item.blk.koharu_panel_rect)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_sound_effect_in_a_balloon_uses_the_source_box(self) -> None:
        for saved in (None, [0, 0, 200, 300]):
            block = TextBlock([80, 80, 140, 140], _bounding_rect=saved, translation='BOOM',
                              det_model='koharu', label='onomatopoeia', bubble_layout=True,
                              bubble_shape=BubbleShape.rectangle((0, 0, 200, 300)),
                              fontformat=FontFormat(font_family='Arial', font_size=24))
            if saved:
                block.set_lines_by_xywh([80, 80, 60, 60])
            item = TextBlkItem(block, 0)
            self.addCleanup(item.deleteLater)
            fit_text_in_shape(item, auto_size=True, use_bubble_frame=True)
            self.assertEqual(item.absBoundingRect(qrect=True), QRectF(80, 80, 60, 60))
            self.assertEqual(item.layout.koharu_plan.margin, 0.)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_sound_effect_yields_to_overlapping_dialogue(self) -> None:
        sheet = QRectF(0, 0, 600, 400)
        sound = self.item('!?!', shape=False)
        sound.blk.label = 'onomatopoeia'
        sound.blk._source_font_size = 60.
        sound.setRect([60, 35, 100, 50])
        alone = TextFit(sound, auto_size=True)
        limit_dialogue_sizes([alone], sheet=sheet)
        other = self.item('Hello World', shape=False)
        other.blk._source_font_size = 24.
        other.setRect([20, 20, 100, 60])
        other.blk.set_lines_by_xywh([20, 20, 100, 60])
        fits = [TextFit(item, auto_size=True) for item in (sound, other)]
        limit_dialogue_sizes(fits, sheet=sheet)
        self.assertGreater(fits[0].fitted, 0.)
        self.assertLess(fits[0].fitted, alone.fitted)
        self.assertFalse(fits[0].apply().overflow)
        self.assertFalse(fits[1].apply().overflow)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_single_fit_avoids_only_the_visible_unselected_text(self) -> None:
        neighbour = self.item('WWW', shape=False)
        frame = (20, 20, 200, 200)
        neighbour.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
        neighbour.blk._source_font_size = 24.
        sound = self.item('Hi', shape=False)
        sound.blk.label = 'sfx'
        sound.blk._source_font_size = 50.
        sound.setRect([150, 85, 80, 60])
        sizes = []
        for font_size in (10., 130.):
            neighbour.setFontSize(font_size)
            original = neighbour.toHtml()
            fit = TextFit(sound, auto_size=True)
            limit_dialogue_sizes([fit], page_items=[sound, neighbour], sheet=QRectF(0, 0, 600, 400))
            sizes.append(fit.fitted)
            self.assertEqual(neighbour.toHtml(), original)
        self.assertGreater(sizes[1], 0.)
        self.assertGreater(sizes[0], sizes[1])

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_unsupported_text_uses_editor_metrics_and_sizing(self) -> None:
        for text in ('مرحبا بالعالم ' * 7, '東京 ' * 15):
            with self.subTest(text=text):
                item = self.item(text)
                if text.startswith('東京'):
                    apply_ruby(item.document().find('東京'), 'group', 'とうきょう')
                result = fit_text_in_shape(item, auto_size=True)
                self.assertIsNone(item.layout.koharu_plan)
                self.assertFalse(item.layout.koharu_active)
                self.assertFalse(result.overflow)

    def test_koharu_invalid_frame_is_discarded_on_read_and_rejected_on_write(self) -> None:
        for field in ('koharu_source_rect', 'koharu_panel_rect'):
            for invalid in ([1, 2, 3], [0, 0, -1, 2], [True, 1, 2, 3], [1, 2, 3, float('nan')]):
                with patch('ballontranslator.utils.textblock.LOGGER.warning') as warning:
                    block = TextBlock(translation='keep', **{field: invalid})
                    warning.assert_called()
                self.assertIsNone(getattr(block, field))
                self.assertEqual(block.translation, 'keep')
                setattr(block, field, invalid)
                with self.assertRaises(ValueError):
                    block.to_dict()

    def test_koharu_shared_room_expansion_stays_inside_union(self) -> None:
        left = BubbleShape.rectangle((20, 30, 50, 100))
        right = BubbleShape.rectangle((70, 30, 50, 100))
        expanded = expand_shared_bubble_shapes([left, right], 12.0)
        self.assertEqual(len(expanded), 2)
        left_x, left_y, left_w, left_h = expanded[0].frame
        right_x, right_y, right_w, right_h = expanded[1].frame
        self.assertGreaterEqual(left_x, 19.5)
        self.assertGreaterEqual(left_y, 29.5)
        self.assertGreater(left_w, left.frame[2])
        self.assertGreater(left_h, .98 * left.frame[3])
        self.assertLessEqual(right_x + right_w, 120.5)
        self.assertGreaterEqual(right_y, 29.5)
        self.assertGreater(right_w, right.frame[2])
        self.assertGreater(right_h, .98 * right.frame[3])

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_regrows_tiny_saved_vertical_text_with_ascii_punctuation(self) -> None:
        frame = (0, 0, 210, 326)
        item = self.item('这是什么??', vertical=True, shape=False)
        item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
        original = item.layout.max_font_size(to_px=True)
        item.setRelFontSize(9.0 / original)
        item.layout.reLayoutEverything()
        fit = TextFit(item, auto_size=True, use_bubble_frame=True)
        limit_dialogue_sizes([fit])
        # In standard Roman mode '?' and '!' stay upright cells; no missing
        # column or tiny 9 px fallback should survive.
        self.assertIsNotNone(fit.plan)
        result = fit.apply()
        self.assertFalse(result.overflow)
        self.assertGreater(result.font_size, 20.)
        self.assertAlmostEqual(item.blk.fontformat.font_size, result.font_size, delta=.1)
        restored = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
        self.assertEqual(restored.fontformat.font_size, item.blk.fontformat.font_size)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_real_plan_fits_reflows_and_reloads(self) -> None:
        for vertical, text in (
            (False, 'Hello world this is a test of Koharu sizing'),
            (True, 'これはテストです。新しい形の吹き出しに文章を配置します。'),
        ):
            with self.subTest(vertical=vertical):
                frame = (0, 0, 200, 300) if vertical else (0, 0, 300, 200)
                item = self.item(text, vertical=vertical, shape=False)
                item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
                configured_reference = item.layout.max_font_size(to_px=True)
                fit = TextFit(item, auto_size=True, use_bubble_frame=True)
                limit_dialogue_sizes([fit])
                self.assertIsNotNone(fit.plan)
                result = fit.apply()
                self.assertFalse(result.overflow)
                self.assertIn(item.blk.bubble_margin, (1.0, 0.875, 0.75))
                self.assertEqual(item.blk.bubble_margin, fit.margin_ratio)
                self.assertEqual(item.blk.koharu_base_px, configured_reference)
                self.assertIsNotNone(item.layout.koharu_plan)
                plan = item.layout.koharu_plan
                self.assertGreaterEqual(len(plan.slots), 1)
                self.assertEqual(plan.breaks, sorted(plan.breaks))
                # Re-running auto layout on the settled size is idempotent.
                again = TextFit(item, auto_size=True, use_bubble_frame=True)
                limit_dialogue_sizes([again])
                again.apply()
                self.assertAlmostEqual(again.fitted, fit.fitted, delta=.01)
                self.assertEqual(item.layout.koharu_plan.breaks, plan.breaks)
                # Rendering after save/reload rebuilds the same Koharu flow
                # from the persisted margin without a stored plan.
                restored = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
                loaded = TextBlkItem(restored, 0)
                self.addCleanup(loaded.deleteLater)
                self.assertEqual(restored.bubble_margin, fit.margin_ratio)
                self.assertIsNotNone(loaded.layout.koharu_plan)
                self.assertEqual(loaded.layout.koharu_plan.breaks, plan.breaks)
                self.assertFalse(loaded.layout.flow_overflow)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    @patch.object(pcfg, 'bubble_margin_ratio', 1.)
    def test_koharu_rounding_preserves_two_columns_on_reload(self) -> None:
        # At 26.25 px the contour holds 8 + 9 cells. Rounding up to the
        # nearest hundredth of a point fits only by adding a third column.
        shape = BubbleShape((0., 0., 165.375, 300.772), (
            (.5, 0., 1., 0., 0., 0.), (0., .5, 0., .25, 0., .75),
            (.5, 1., 0., 1., 1., 1.), (1., .5, 1., .75, 1., .25),
        ))
        item = self.item('春夏秋冬' * 4 + '春', vertical=True, shape=False)
        item.set_bubble_shape(shape, True, QRectF(*shape.frame))
        fit = TextFit(item, auto_size=True, use_bubble_frame=True)
        limit_dialogue_sizes([fit])
        result = fit.apply()
        self.assertFalse(result.overflow)
        self.assertAlmostEqual(result.font_size, 26.25, delta=.014)
        self.assertEqual(item.layout.koharu_plan.breaks, [8, 17])
        restored = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
        loaded = TextBlkItem(restored, 0)
        self.addCleanup(loaded.deleteLater)
        self.assertEqual(loaded.layout.koharu_plan.breaks, [8, 17])
        self.assertFalse(loaded.layout.flow_overflow)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_manual_line_breaks_survive_rounded_frame_reload(self) -> None:
        frame = (1084.798, 75.521, 187.453, 395.833)
        item = self.item('腰、腰停不下来\n啊啊啊', vertical=True, shape=False)
        item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
        fit = TextFit(item, auto_size=True, use_bubble_frame=True)
        limit_dialogue_sizes([fit])
        fit.apply()
        applied = item.layout.koharu_plan
        self.assertIsNotNone(applied)
        self.assertGreaterEqual(len(applied.breaks), 2)
        # This old project stored rounded corners in the rectangle field.
        item.blk._bounding_rect = [1084, 75, 1273, 472]
        restored = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
        loaded = TextBlkItem(restored, 0)
        self.addCleanup(loaded.deleteLater)
        self.assertAlmostEqual(loaded.layout.available_width,
                               item.layout.available_width, delta=.05)
        self.assertIsNotNone(loaded.layout.koharu_plan)
        self.assertEqual(loaded.layout.koharu_plan.breaks, applied.breaks)
        self.assertFalse(loaded.layout.flow_overflow)

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    def test_koharu_failed_measurement_never_calls_native_fitter(self) -> None:
        item = self.item('无法由 Koharu 验证的文字')
        with patch('ballontranslator.ui.text_engine.koharu_layout._koharu_maximum_size',
                   return_value=None), patch(
                       'ballontranslator.ui.text_engine.bubble_layout._maximum_size',
                       side_effect=AssertionError('legacy fitter was called')) as legacy:
            fit = TextFit(item, auto_size=True, use_bubble_frame=True)
            limit_dialogue_sizes([fit])
        self.assertTrue(fit.koharu)
        self.assertIsNone(fit.plan)
        self.assertEqual(fit.fitted, 0.)
        self.assertEqual(fit.target, fit.original)
        before = (item.absBoundingRect(qrect=True), item.blk.bubble_margin, item.toHtml())
        fit.apply()
        self.assertEqual((item.absBoundingRect(qrect=True), item.blk.bubble_margin, item.toHtml()), before)
        legacy.assert_not_called()

    @patch.object(pcfg, 'koharu_font_sizing_flag', True)
    @patch.object(pcfg, 'bubble_margin_ratio', 1.)
    def test_adaptive_bubble_margin_persists_and_reloads(self) -> None:
        item = self.item('测试文字', vertical=True)
        fit = TextFit(item, auto_size=True, use_bubble_frame=True)
        limit_dialogue_sizes([fit])
        fit.apply()
        self.assertEqual(item.blk.bubble_margin, 1.0)
        self.assertEqual(item.layout.flow_margin, 1.0)
        restored = TextBlock(**json.loads(json.dumps(item.blk, cls=TextBlkEncoder)))
        loaded = TextBlkItem(restored, 0)
        self.addCleanup(loaded.deleteLater)
        self.assertEqual(restored.bubble_margin, 1.0)
        self.assertEqual(loaded.layout.flow_margin, 1.0)
        with patch('ballontranslator.utils.textblock.LOGGER.warning') as warning:
            invalid = TextBlock(bubble_shape=self.shape(), bubble_layout=True,
                                bubble_margin=2.0)
            invalid_base = TextBlock(bubble_shape=self.shape(), bubble_layout=True,
                                     koharu_base_px=-1.0)
        self.assertIsNone(invalid.bubble_margin)
        self.assertIsNone(invalid_base.koharu_base_px)
        self.assertTrue(warning.called)

    def test_koharu_font_sizing_config_round_trip_and_validation(self) -> None:
        self.assertFalse(ProgramConfig().koharu_font_sizing_flag)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'config.json')
            with open(path, 'w', encoding='utf8') as stream:
                json.dump({'koharu_font_sizing_flag': True}, stream)
            loaded = ProgramConfig.load(path)
            self.assertTrue(loaded.koharu_font_sizing_flag)
            self.assertTrue(json.loads(json_dump_program_config(loaded))['koharu_font_sizing_flag'])
            with open(path, 'w', encoding='utf8') as stream:
                json.dump({'koharu_font_sizing_flag': 'yes'}, stream)
            with patch('ballontranslator.utils.config.LOGGER.warning') as warning:
                loaded = ProgramConfig.load(path)
            self.assertFalse(loaded.koharu_font_sizing_flag)
            self.assertTrue(warning.called)


if __name__ == '__main__':
    unittest.main()
