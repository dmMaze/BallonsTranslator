import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Optional
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
from PIL import Image

from qtpy import API
from qtpy.QtCore import QPointF, QRectF, QStandardPaths, Qt, qInstallMessageHandler
from qtpy.QtGui import (
    QAbstractTextDocumentLayout,
    QColor,
    QFontDatabase,
    QImage,
    QInputMethodEvent,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QTextCharFormat,
    QTextCursor,
    QTransform,
)
from qtpy.QtWidgets import (
    QApplication,
    QGraphicsScene,
    QGraphicsView,
    QStyle,
    QStyleOptionGraphicsItem,
)

from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.misc import pixmap2ndarray
from ballontranslator.ui.text_engine.bubble_layout import fit_text_in_shape
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.ui.text_engine.rendering import native_paint
from ballontranslator.ui.text_engine.rendering.native_paint import draw_native_layout
from ballontranslator.ui.text_engine.rendering.raster import (
    EFFECT_RASTER_GUARD,
    EffectRasterPlan,
    EffectRasterAllocationError,
)
from ballontranslator.ui.text_engine.effects.paint import (
    colorize_effect_paint_rgba,
    effect_paint_preview_image,
    rasterize_effect_paint,
)
from ballontranslator.ui.text_engine.effects.blend import (
    CUSTOM_BLEND_MODES,
    composite_custom_blend_rgba,
)
from ballontranslator.ui.text_engine.effects.shadow import (
    render_glow_alpha,
    render_shadow_alpha,
)
from ballontranslator.utils import shared
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.fontformat import (
    FontFormat,
    ProjectiveTextTransform,
    SineTextTransform,
    TextTransformStack,
    px2pt,
)
from ballontranslator.utils.bubble_shape import BubbleShape
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.raster_assets import RasterAssetRef
from ballontranslator.utils.text_effects import (
    FilterEffect,
    GlowEffect,
    TextFillEffect,
    GradientStop,
    HollowEffect,
    ImageEffect,
    LinearGradientPaint,
    ShadowEffect,
    SolidPaint,
    StrokeEffect,
    SyntheticBoldEffect,
    TEXT_EFFECT_BLEND_MODES,
    TextEffectStack,
    TexturePaint,
)
from ballontranslator.utils.textblock import TextBlock


class TypedShadowRasterTest(unittest.TestCase):
    def test_custom_blends_use_straight_rgba_source_over(self):
        destination = np.array(
            [[[100, 150, 200, 128]]], dtype=np.uint8
        )
        source = np.array([[[200, 50, 100, 128]]], dtype=np.uint8)
        expected = {
            'linear_burn': [115, 66, 115, 192],
            'darker_color': [167, 83, 133, 192],
            'linear_dodge': [185, 134, 185, 192],
            'lighter_color': [133, 117, 167, 192],
        }
        for blend_mode, pixel in expected.items():
            with self.subTest(blend_mode=blend_mode):
                result = composite_custom_blend_rgba(
                    destination, source, blend_mode
                )
                self.assertEqual(result[0, 0].tolist(), pixel)
                self.assertEqual(result[0, 0, 3], 192)

        transparent = np.zeros((1, 1, 4), dtype=np.uint8)
        for blend_mode in expected:
            with self.subTest(blend_mode=blend_mode, identity='source'):
                np.testing.assert_array_equal(
                    composite_custom_blend_rgba(
                        transparent, source, blend_mode
                    ),
                    source,
                )
            with self.subTest(blend_mode=blend_mode, identity='destination'):
                np.testing.assert_array_equal(
                    composite_custom_blend_rgba(
                        destination, transparent, blend_mode
                    ),
                    destination,
                )

        tie_destination = np.array(
            [[[10, 20, 30, 255]]], dtype=np.uint8
        )
        tie_source = np.array([[[30, 20, 10, 255]]], dtype=np.uint8)
        for blend_mode in ('darker_color', 'lighter_color'):
            with self.subTest(blend_mode=blend_mode, tie=True):
                np.testing.assert_array_equal(
                    composite_custom_blend_rgba(
                        tie_destination, tie_source, blend_mode
                    ),
                    tie_destination,
                )

        adversarial_destination = np.array(
            [[[166, 51, 173, 239]]], dtype=np.uint8
        )
        adversarial_source = np.array(
            [[[201, 229, 136, 244]]], dtype=np.uint8
        )
        self.assertEqual(
            composite_custom_blend_rgba(
                adversarial_destination,
                adversarial_source,
                'lighter_color',
            )[0, 0].tolist(),
            [200, 222, 137, 254],
        )
        half_destination = np.array(
            [[[204, 0, 0, 44]]], dtype=np.uint8
        )
        half_source = np.array([[[29, 0, 0, 44]]], dtype=np.uint8)
        self.assertEqual(
            composite_custom_blend_rgba(
                half_destination, half_source, 'linear_dodge'
            )[0, 0].tolist(),
            [128, 0, 0, 80],
        )

    def test_outer_and_inner_glow_alpha_clip_to_their_semantic_side(self):
        alpha = np.zeros((21, 21), dtype=np.uint8)
        alpha[7:14, 7:14] = 255

        outer = render_glow_alpha(alpha, 'outer', 2, 1)
        inner = render_glow_alpha(alpha, 'inner', 2, 1)

        self.assertGreater(np.count_nonzero(outer), 0)
        self.assertEqual(np.count_nonzero(outer[alpha > 0]), 0)
        self.assertGreater(np.count_nonzero(inner), 0)
        self.assertEqual(np.count_nonzero(inner[alpha == 0]), 0)
        with self.assertRaises(ValueError):
            render_glow_alpha(alpha, 'future', 1, 0)

        padding = 8
        padded = np.pad(alpha, padding)
        for glow_type in ('outer', 'inner'):
            with self.subTest(glow_type=glow_type):
                translated = render_glow_alpha(
                    padded, glow_type, 2, 1
                )[padding:padding + 21, padding:padding + 21]
                np.testing.assert_array_equal(
                    render_glow_alpha(alpha, glow_type, 2, 1),
                    translated,
                )

    def test_drop_blur_spread_and_inner_clipping(self):
        alpha = np.zeros((21, 21), dtype=np.uint8)
        alpha[8:13, 8:13] = 255

        hard = render_shadow_alpha(
            alpha, 'drop', 1.0, (4, -3), 0, 0
        )
        self.assertEqual(hard[5, 12], 255)
        self.assertEqual(hard[8, 8], 0)

        soft = render_shadow_alpha(
            alpha, 'drop', 1.0, (0, 0), 2, 2
        )
        self.assertGreater(np.count_nonzero(soft), np.count_nonzero(alpha))
        self.assertTrue(np.any((soft > 0) & (soft < 255)))

        inner = render_shadow_alpha(
            alpha, 'inner', 1.0, (2, 0), 1, 1
        )
        self.assertEqual(np.count_nonzero(inner[alpha == 0]), 0)
        self.assertGreater(np.count_nonzero(inner), 0)

        partial = np.array([[128]], dtype=np.uint8)
        partial_inner = render_shadow_alpha(
            partial, 'inner', 1.0, (0, 0), 0, 0
        )[0, 0]
        self.assertEqual(partial_inner, 64)

    def test_long_shadow_is_connected_for_large_diagonals(self):
        alpha = np.zeros((40, 40), dtype=np.uint8)
        alpha[5, 5] = 255

        long_alpha = render_shadow_alpha(
            alpha, 'long', 1.0, (23, 11), 9, 9, alpha
        )

        self.assertEqual(long_alpha[5, 5], 0)
        self.assertEqual(long_alpha[16, 28], 255)
        components, _labels = cv2.connectedComponents(
            (long_alpha > 0).astype(np.uint8), connectivity=8
        )
        self.assertEqual(components, 2)

    def test_drop_and_long_are_clipped_outside_canonical_alpha(self):
        alpha = np.zeros((21, 21), dtype=np.uint8)
        alpha[8:13, 8:13] = 255

        for shadow_type in ('drop', 'long'):
            with self.subTest(shadow_type=shadow_type):
                zero = render_shadow_alpha(
                    alpha, shadow_type, 1.0, (0, 0), 0, 0, alpha
                )
                self.assertEqual(np.count_nonzero(zero), 0)

                shifted = render_shadow_alpha(
                    alpha, shadow_type, 1.0, (4, 3), 0, 0, alpha
                )
                self.assertEqual(np.count_nonzero(shifted[alpha > 0]), 0)
                self.assertGreater(np.count_nonzero(shifted), 0)

    def test_blur_is_translation_invariant_at_array_edges(self):
        source = np.zeros((11, 13), dtype=np.uint8)
        source[:4, :5] = 255
        padding = 8
        padded = np.pad(source, padding)

        for shadow_type in ('drop', 'inner'):
            with self.subTest(shadow_type=shadow_type):
                direct = render_shadow_alpha(
                    source, shadow_type, 1.0, (0, 0), 2, 0,
                )
                translated = render_shadow_alpha(
                    padded, shadow_type, 1.0, (0, 0), 2, 0,
                )[padding:padding + 11, padding:padding + 13]
                np.testing.assert_array_equal(direct, translated)


class TypedTextEffectRendererTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        # The test runner skips the binding setup in launch.py.
        binding = patch.object(shared, 'USE_PYSIDE6', API == 'pyside6')
        binding.start()
        cls.addClassCleanup(binding.stop)
        # The Windows offscreen backend can start with an empty database.
        # Try the project default and the faces used by the pixel comparisons.
        db = QFontDatabase() if API == 'pyqt5' else QFontDatabase
        if not db.families():
            for name in ('msyh.ttc', 'arial.ttf', 'malgun.ttf'):
                path = QStandardPaths.locate(QStandardPaths.StandardLocation.FontsLocation, name)
                font_id = db.addApplicationFont(path) if path else -1
                if font_id >= 0:
                    cls.addClassCleanup(db.removeApplicationFont, font_id)
        # Share one bundled face for tests that depend on exact advances.
        # Removing it between cases flushes Qt's glyph cache and can change
        # which fallback font shapes surrounding CJK text.
        assets = Path(__file__).resolve().parents[1] / 'ballontranslator/assets'
        font_id = db.addApplicationFont(str(assets / 'font_refresh/Abel-Regular.ttf'))
        if font_id < 0:
            raise RuntimeError('Cannot load the bundled test font')
        cls.addClassCleanup(db.removeApplicationFont, font_id)
        cls._fixture_family = db.applicationFontFamilies(font_id)[0]
        # Latin samples exercise the same UTF-16 ranges without missing glyphs.
        cls._has_korean = bool(db.families(QFontDatabase.WritingSystem.Korean))

    @classmethod
    def _item(cls, stack: TextEffectStack, vertical: bool = False):
        block = TextBlock([0, 0, 320, 180])
        block._bounding_rect = [0, 0, 320, 180]
        block.translation = 'Typed effects'
        block.vertical = vertical
        block.fontformat.frgb = [240, 20, 20]
        block.fontformat.text_effects = stack
        return TextBlkItem(block, 1)

    _white_stroke = StrokeEffect(width=0.18, paint=SolidPaint((255, 255, 255)))

    def _black_text(self, text: str, *, vertical: bool = False) -> TextBlkItem:
        item = TextBlkItem(TextBlock(
            [0, 0, 320, 180], _bounding_rect=[0, 0, 320, 180],
            translation=text, text_layout_version=1,
            fontformat=FontFormat(
                font_size=32, alignment=1, vertical=vertical, frgb=[0, 0, 0],
            ),
        ), 0)
        scene = QGraphicsScene()
        self.addCleanup(scene.deleteLater)
        scene.addItem(item)
        return item

    @staticmethod
    def _render(item: TextBlkItem) -> np.ndarray:
        scene = item.scene()
        owns_scene = scene is None
        if owns_scene:
            scene = QGraphicsScene()
            scene.addItem(item)
        image = QImage(
            420, 260, QImage.Format.Format_ARGB32_Premultiplied
        )
        image.fill(QColor(0, 0, 0, 0))
        painter = QPainter(image)
        scene.render(
            painter,
            QRectF(0, 0, 420, 260),
            QRectF(-30, -30, 420, 260),
        )
        painter.end()
        if owns_scene:
            scene.removeItem(item)
        return pixmap2ndarray(image, keep_alpha=True)

    def test_bubble_stroke_and_bold_follow_live_shape_and_toggle(self) -> None:
        shape = BubbleShape((0, 0, 320, 240), (
            (.5, 0, .223858, 0, .776142, 0),
            (1, .5, 1, .223858, 1, .776142),
            (.5, 1, .776142, 1, .223858, 1),
            (0, .5, 0, .776142, 0, .223858),
        ))
        edited_shape = BubbleShape(shape.frame, tuple(
            (x, y) * 3 for x, y in ((0, 0), (.75, 0), (.75, 1), (0, 1))
        ))
        effects = (StrokeEffect(width=.1), SyntheticBoldEffect(x=.05, y=.05))
        for vertical in (False, True):
            for effect in effects:
                block = TextBlock(
                    [0, 0, 320, 240], _bounding_rect=[0, 0, 320, 240],
                    translation=('刚才那位是……雨宫雫小姐吧？你怎么会在这里？' if vertical
                                 else 'Hey, what do you think of Sakamoto, Mei?'),
                    fontformat=FontFormat(
                        font_family='Arial', font_size=24, vertical=vertical,
                        alignment=1, text_effects=TextEffectStack(effects=(effect,)),
                    ),
                    bubble_shape=shape, bubble_layout=True, text_layout_version=1,
                )
                item = TextBlkItem(block, 0)
                self.addCleanup(item.deleteLater)
                renderer = item.effect_renderer
                document = item.document()
                html, undo_steps = document.toHtml(), document.availableUndoSteps()
                bounds = QRectF(-40, -40, 400, 320)
                rendered = []
                previews = (
                    (shape, True), (edited_shape, True),
                    (shape, False), (shape, True),
                )
                for live_shape, enabled in previews:
                    with self.subTest(vertical=vertical, effect=effect,
                                      shape=live_shape, enabled=enabled):
                        # Anchor dragging changes the live shape before it is saved.
                        item.set_bubble_shape(live_shape, enabled, QRectF(*shape.frame), preview=True)
                        plain = renderer._capture_plain_effect_source(bounds, 1.0)
                        ink = pixmap2ndarray(plain, keep_alpha=True)[..., 3] > 128
                        if isinstance(effect, StrokeEffect):
                            source = renderer._new_effect_pixmap(1.0, bounds)
                            painter = renderer._begin_effect_layer_painter(source, bounds, 1.0)
                            try:
                                renderer.paint_stroke(painter, surface_rect=bounds)
                            finally:
                                painter.end()
                        else:
                            source = renderer._capture_effect_source(bounds, 1.0)
                        expanded = pixmap2ndarray(source, keep_alpha=True)[..., 3] > 128
                        nearby = cv2.dilate(ink.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
                        self.assertGreater(np.count_nonzero(ink), 0)
                        self.assertGreater(np.count_nonzero(expanded), np.count_nonzero(ink))
                        self.assertGreater(np.count_nonzero(ink & expanded) / np.count_nonzero(ink), .995)
                        self.assertEqual(np.count_nonzero(expanded & ~nearby), 0)
                        rendered.append(self._render(item))
                        self.assertEqual(document.toHtml(), html)
                        self.assertEqual(document.availableUndoSteps(), undo_steps)
                        self.assertEqual(item.blk.bubble_shape, shape)
                        self.assertTrue(item.blk.bubble_layout)
                # A failed subtest already reports which preview was wrong.
                if len(rendered) == len(previews):
                    np.testing.assert_array_equal(rendered[0], rendered[-1])
                    for pixels in rendered[1:-1]:
                        self.assertFalse(np.array_equal(pixels, rendered[0]))

    def test_first_outlined_emoji_fit_uses_settled_native_width(self) -> None:
        # A fresh Qt font cache is required: earlier glyph paint masks this bug.
        code = textwrap.dedent('''
            from qtpy.QtWidgets import QApplication
            from ballontranslator.ui.text_engine.item import TextBlkItem
            from ballontranslator.utils.textblock import TextBlock
            from ballontranslator.utils.text_effects import SolidPaint, StrokeEffect, TextEffectStack

            app = QApplication([])
            block = TextBlock([0, 0, 520, 400])
            block._bounding_rect = [0, 0, 520, 400]
            block.translation = '😀👩‍👩‍👧‍👦'
            block.fontformat.font_family = 'DejaVu Sans'
            block.fontformat.font_size = 24
            block.fontformat.line_spacing = 1.2
            block.fontformat.text_effects = TextEffectStack(effects=(
                StrokeEffect(width=0.2, paint=SolidPaint((80, 100, 200))),
            ))
            item = TextBlkItem(block, 0)
            minimum = item.layout.minSize()
            item.squeezeBoundingRect()
            first = item.logical_unpadded_rect()
            item.squeezeBoundingRect()
            second = item.logical_unpadded_rect()
            assert abs(first.width() - second.width()) < 0.02, (first, second)
            assert abs(minimum[1] - item.layout.minSize()[1]) < 0.02
            assert item.toPlainText() == block.translation
        ''')
        result = subprocess.run(
            [sys.executable, '-c', code],
            cwd=os.path.dirname(os.path.dirname(__file__)),
            env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'},
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_outline_transforms_and_dpr_match_qt_without_warnings(self) -> None:
        block = TextBlock([0, 0, 4000, 200])
        block._bounding_rect = [0, 0, 4000, 200]
        block.translation = 'Outline ' * 24
        block.fontformat.font_family = 'DejaVu Sans'
        block.fontformat.font_size = 24
        item = TextBlkItem(block, 0)
        layout = item.document().firstBlock().layout()

        def capture(transform: QTransform, ratio: float, native: bool) -> QImage:
            image = QImage(
                int(4200 * ratio), int(280 * ratio),
                QImage.Format.Format_ARGB32_Premultiplied,
            )
            image.setDevicePixelRatio(ratio)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            try:
                painter.translate(15.25, 40.5)
                painter.setWorldTransform(transform, True)
                if native:
                    layout.draw(painter, QPointF(), [], QRectF())
                else:
                    draw_native_layout(layout, painter, [], QRectF())
            finally:
                painter.end()
            return image

        warnings = []
        previous_handler = qInstallMessageHandler(
            lambda _kind, _context, message: warnings.append(message)
        )
        try:
            cursor = QTextCursor(item.document())
            cursor.select(QTextCursor.SelectionType.Document)
            for width in (0.0, 0.8):
                char_format = QTextCharFormat()
                char_format.setTextOutline(QPen(
                    QColor(20, 80, 140, 255 if width else 0), width,
                    Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                ))
                cursor.mergeCharFormat(char_format)
                for ratio in (1.0, 1.25, 2.0, 3.0):
                    for transform in (
                        QTransform(), QTransform().rotate(3.0),
                        QTransform().shear(0.1, 0.0),
                        QTransform(1, 0, 0.00001, 0, 1, 0, 0, 0, 1),
                    ):
                        with self.subTest(width=width, ratio=ratio, transform=transform):
                            # Warm Qt's glyph raster state before comparing paths.
                            capture(transform, ratio, True)
                            capture(transform, ratio, False)
                            self.assertEqual(
                                capture(transform, ratio, True),
                                capture(transform, ratio, False),
                            )
            self.assertFalse(
                [message for message in warnings if 'QPaintDevice::metrics' in message],
            )
        finally:
            qInstallMessageHandler(previous_handler)
            item.deleteLater()

    @staticmethod
    def _all_stroke_silhouette(
        renderer,
        canonical: QPixmap,
        canonical_alpha: np.ndarray,
        bounds: QRectF,
    ) -> QPixmap:
        silhouette = QPixmap(canonical)
        renderer._paint_stroke_silhouette(
            silhouette,
            canonical_alpha,
            tuple(reversed(renderer._active_strokes())),
            bounds,
            1.0,
            {},
        )
        return silhouette

    def test_inner_survives_public_paint_and_vertical_path(self):
        plain = self._item(TextEffectStack())
        inner_stack = TextEffectStack(effects=(ShadowEffect(
            shadow_type='inner',
            angle=0.0,
            distance=0.2,
            blur=0.12,
            spread=0.03,
        ),))
        inner = self._item(inner_stack)

        plain_pixels = self._render(plain)
        inner_pixels = self._render(inner)

        self.assertFalse(np.array_equal(plain_pixels, inner_pixels))
        foreground = inner_pixels[..., 3] > 0
        self.assertTrue(np.any(inner_pixels[..., 0][foreground] < 180))
        vertical = self._item(inner_stack, vertical=True)
        self.assertGreater(np.count_nonzero(self._render(vertical)[..., 3]), 0)

    def test_drop_and_long_preserve_face_and_tile_exact_in_both_layouts(self):
        black = SolidPaint((0, 0, 0))
        for vertical in (False, True):
            for shadow_type in ('drop', 'long'):
                with self.subTest(
                    vertical=vertical, shadow_type=shadow_type
                ):
                    zero_item = self._item(TextEffectStack(effects=(
                        ShadowEffect(
                            shadow_type=shadow_type,
                            angle=0.0,
                            distance=0.0,
                            blur=0.0,
                            spread=0.0,
                            paint=black,
                        ),
                    )), vertical=vertical)
                    zero_renderer = zero_item.effect_renderer
                    zero_bounds = zero_renderer.boundingRect()
                    base = pixmap2ndarray(
                        zero_renderer._render_effect_base(
                            zero_bounds, 1.0
                        ),
                        keep_alpha=True,
                    )
                    zero = pixmap2ndarray(
                        zero_renderer._render_effect_surface(
                            zero_bounds, 1.0
                        ),
                        keep_alpha=True,
                    )
                    opaque_face = base[..., 3] == 255
                    self.assertGreater(np.count_nonzero(opaque_face), 0)
                    np.testing.assert_array_equal(
                        zero[..., :3][opaque_face],
                        base[..., :3][opaque_face],
                    )

                    shifted_item = self._item(TextEffectStack(effects=(
                        ShadowEffect(
                            shadow_type=shadow_type,
                            angle=33.69,
                            distance=0.288,
                            blur=0.0,
                            spread=0.0,
                            paint=black,
                        ),
                    )), vertical=vertical)
                    renderer = shifted_item.effect_renderer
                    bounds = renderer.boundingRect()
                    shifted_base = pixmap2ndarray(
                        renderer._render_effect_base(bounds, 1.0),
                        keep_alpha=True,
                    )
                    full = renderer._render_effect_surface(bounds, 1.0)
                    full_pixels = pixmap2ndarray(full, keep_alpha=True)
                    exterior = (
                        (shifted_base[..., 3] == 0)
                        & (full_pixels[..., 3] > 0)
                    )
                    self.assertGreater(np.count_nonzero(exterior), 0)

                    tiled = renderer._new_effect_pixmap(1.0, bounds)
                    painter = QPainter(tiled)
                    painter.translate(-bounds.topLeft())
                    renderer.tile_cache.clear()
                    try:
                        renderer._draw_tiled_effects(
                            painter,
                            EffectRasterPlan(
                                'tiles', 1.0, 0, 0, 96
                            ),
                            bounds,
                        )
                    finally:
                        painter.end()
                    np.testing.assert_array_equal(
                        full_pixels,
                        pixmap2ndarray(tiled, keep_alpha=True),
                    )

    def test_glow_phases_source_hollow_padding_and_opacity(self):
        outer = GlowEffect(
            paint=SolidPaint((0, 0, 255)), size=0.12, spread=0.04
        )
        inner = GlowEffect(
            glow_type='inner',
            paint=SolidPaint((0, 255, 0)),
            size=0.12,
            spread=0.03,
        )
        item = self._item(TextEffectStack(effects=(
            outer,
            StrokeEffect(
                width=0.18,
                position='outside',
                paint=SolidPaint((255, 0, 0)),
            ),
            TextFillEffect(
                paint=self._constant_gradient((220, 80, 20))
            ),
            inner,
        )))
        item.setPlainText('\N{FULL BLOCK}')
        item.layout.reLayoutEverything()
        item.repaint_background()
        pixels = self._render(item)
        self.assertTrue(np.any(
            (pixels[..., 2] > pixels[..., 0]) & (pixels[..., 3] > 20)
        ))
        self.assertTrue(np.any(
            (pixels[..., 1] > pixels[..., 0]) & (pixels[..., 3] > 20)
        ))

        renderer = item.effect_renderer
        bounds = renderer.boundingRect()
        canonical = renderer._capture_effect_source(bounds, 1.0)
        canonical_alpha = renderer._pixmap_alpha(canonical)
        silhouette = self._all_stroke_silhouette(
            renderer, canonical, canonical_alpha, bounds
        )
        silhouette_alpha = renderer._pixmap_alpha(silhouette)
        self.assertGreater(
            int(silhouette_alpha.sum()), int(canonical_alpha.sum())
        )
        with patch.object(
            renderer, '_glow_pixmap', wraps=renderer._glow_pixmap
        ) as glow_pixmap:
            renderer._render_pre_mask_effect_surface(bounds, 1.0)
        outer_call = next(
            call for call in glow_pixmap.call_args_list
            if call.args[1].glow_type == 'outer'
        )
        np.testing.assert_array_equal(
            outer_call.args[0], silhouette_alpha
        )

        inner_only = self._item(TextEffectStack(effects=(inner,)))
        self.assertEqual(inner_only.padding(), 0.0)
        outer_only = self._item(TextEffectStack(effects=(outer,)))
        font_size = outer_only.layout.max_font_size(to_px=True)
        self.assertAlmostEqual(
            outer_only.effect_renderer._conservative_effect_padding(),
            (outer.size + outer.spread) * font_size + EFFECT_RASTER_GUARD,
        )

        hollow_inner = self._item(TextEffectStack(effects=(
            HollowEffect(), inner,
        )))
        self.assertIsNone(hollow_inner.effect_renderer._effect_raster_state)
        self.assertEqual(np.count_nonzero(self._render(hollow_inner)[..., 3]), 0)
        hollow_outer = self._item(TextEffectStack(effects=(
            outer, HollowEffect(),
        )))
        self.assertGreater(
            np.count_nonzero(self._render(hollow_outer)[..., 3]), 0
        )

        half = self._item(TextEffectStack(
            overall_opacity=0.5, effects=(outer,)
        ))
        opaque_alpha = self._render(outer_only)[..., 3].sum()
        half_alpha = self._render(half)[..., 3].sum()
        self.assertLess(half_alpha, opaque_alpha * 0.65)
        self.assertGreater(half_alpha, opaque_alpha * 0.35)

    def test_glow_pixmap_applies_coverage_and_each_opacity_once(self):
        source_alpha = np.array([[0, 255]], dtype=np.uint8)
        generated_alpha = np.array([[255, 0]], dtype=np.uint8)
        half_paint = LinearGradientPaint(stops=(
            GradientStop(0.0, (20, 40, 60), 0.5),
            GradientStop(1.0, (20, 40, 60), 0.5),
        ))
        cases = (
            (GlowEffect(opacity=0.5), 128),
            (GlowEffect(paint=half_paint), 128),
            (GlowEffect(opacity=0.5, paint=half_paint), 64),
        )
        item = self._item(TextEffectStack())
        renderer = item.effect_renderer

        for glow, expected_alpha in cases:
            with self.subTest(glow=glow), patch(
                'ballontranslator.ui.text_engine.effects.renderer.'
                'render_glow_alpha',
                return_value=generated_alpha.copy(),
            ) as render_alpha:
                pixmap = renderer._glow_pixmap(
                    source_alpha, glow, QRectF(0, 0, 2, 1), 1.0
                )
                pixels = pixmap2ndarray(pixmap, keep_alpha=True)

            self.assertEqual(int(pixels[0, 0, 3]), expected_alpha)
            self.assertEqual(int(pixels[0, 1, 3]), 0)
            np.testing.assert_array_equal(
                render_alpha.call_args.args[0], source_alpha
            )
            self.assertEqual(render_alpha.call_args.args[1], 'outer')

    def test_shadow_and_glow_follow_global_card_order(self):
        effects = (
            ShadowEffect(spread=0.1),
            GlowEffect(size=0.1, spread=0.05),
            GlowEffect(glow_type='inner', size=0.1),
            ShadowEffect(shadow_type='inner', blur=0.1),
        )
        item = self._item(TextEffectStack(effects=effects))
        renderer = item.effect_renderer
        calls = []
        original = renderer._generated_effect_pixmap

        def record(
            source_alpha,
            effect,
            surface_rect,
            render_scale,
            canonical_alpha,
        ):
            calls.append(effect)
            return original(
                source_alpha,
                effect,
                surface_rect,
                render_scale,
                canonical_alpha,
            )

        with patch.object(
            renderer, '_generated_effect_pixmap', side_effect=record
        ):
            renderer._render_pre_mask_effect_surface(
                renderer.boundingRect(), 1.0
            )

        self.assertEqual(tuple(calls), tuple(reversed(effects)))

    def test_outer_glow_uses_each_positioned_stroke_silhouette(self):
        for position in ('inside', 'center', 'outside'):
            with self.subTest(position=position):
                item = self._item(TextEffectStack(effects=(
                    GlowEffect(size=0.08),
                    StrokeEffect(width=0.16, position=position),
                )))
                renderer = item.effect_renderer
                bounds = renderer.boundingRect()
                canonical = renderer._capture_effect_source(bounds, 1.0)
                canonical_alpha = renderer._pixmap_alpha(canonical)
                expected = renderer._pixmap_alpha(
                    self._all_stroke_silhouette(
                        renderer, canonical, canonical_alpha, bounds
                    )
                )
                with patch.object(
                    renderer, '_glow_pixmap', wraps=renderer._glow_pixmap
                ) as glow_pixmap:
                    renderer._render_pre_mask_effect_surface(bounds, 1.0)
                np.testing.assert_array_equal(
                    glow_pixmap.call_args.args[0], expected
                )

    def test_exterior_effects_use_only_preceding_strokes(self):
        stroke = StrokeEffect(
            width=0.16,
            position='outside',
            paint=SolidPaint((20, 60, 220)),
        )
        for generated in (ShadowEffect(), GlowEffect(size=0.08)):
            for vertical in (False, True):
                for effects, includes_stroke in (
                    ((generated, stroke), True),
                    ((stroke, generated), False),
                ):
                    with self.subTest(
                        effect=generated.effect_type,
                        includes_stroke=includes_stroke,
                        vertical=vertical,
                    ):
                        item = self._item(
                            TextEffectStack(effects=effects),
                            vertical=vertical,
                        )
                        renderer = item.effect_renderer
                        bounds = renderer.boundingRect()
                        canonical = renderer._capture_effect_source(
                            bounds, 1.0
                        )
                        canonical_alpha = renderer._pixmap_alpha(canonical)
                        expected = canonical_alpha
                        if includes_stroke:
                            expected = renderer._pixmap_alpha(
                                self._all_stroke_silhouette(
                                    renderer,
                                    canonical,
                                    canonical_alpha,
                                    bounds,
                                )
                            )
                        with patch.object(
                            renderer,
                            '_generated_effect_pixmap',
                            wraps=renderer._generated_effect_pixmap,
                        ) as render_generated:
                            renderer._render_pre_mask_effect_surface(
                                bounds, 1.0
                            )
                        np.testing.assert_array_equal(
                            render_generated.call_args.args[0], expected
                        )

    def test_exterior_source_grows_silhouette_once_per_preceding_stroke(self):
        first = StrokeEffect(width=0.12, position='outside')
        second = StrokeEffect(width=0.20, position='center')
        item = self._item(TextEffectStack(effects=(
            ShadowEffect(),
            second,
            GlowEffect(size=0.08),
            first,
        )))
        renderer = item.effect_renderer

        with patch.object(
            renderer,
            '_paint_stroke_silhouette',
            wraps=renderer._paint_stroke_silhouette,
        ) as paint_silhouette:
            renderer._render_pre_mask_effect_surface(
                renderer.boundingRect(), 1.0
            )

        self.assertEqual(
            [call.args[2] for call in paint_silhouette.call_args_list],
            [(first,), (second,)],
        )

    def test_gradient_preview_matches_renderer_straight_rgba(self):
        paint = LinearGradientPaint(
            stops=(
                GradientStop(0.0, (255, 0, 0), 1.0),
                GradientStop(1.0, (0, 0, 255), 0.0),
            ),
        )
        rect = QRectF(0, 0, 1, 1)
        raster = rasterize_effect_paint(
            paint, rect, rect, 1.0, 1, 1
        )
        preview = pixmap2ndarray(
            effect_paint_preview_image(paint, rect, 1.0),
            keep_alpha=True,
        )
        np.testing.assert_array_equal(preview, raster)
        self.assertEqual(raster[0, 0].tolist(), [128, 0, 128, 128])

        coverage = np.full((1, 1, 4), 255, dtype=np.uint8)
        coverage[..., 3] = 128
        result = colorize_effect_paint_rgba(
            paint, coverage, rect, rect, 1.0
        )
        self.assertIs(result, coverage)
        self.assertEqual(coverage[0, 0].tolist(), [128, 0, 128, 64])

        exact = LinearGradientPaint(stops=(
            GradientStop(0.0, (10, 20, 30), 0.25),
            GradientStop(1.0, (210, 120, 50), 0.75),
        ))
        coverage = np.full((1, 4, 4), 255, dtype=np.uint8)
        coverage[..., 3] = (255, 128, 64, 1)
        colorize_effect_paint_rgba(
            exact,
            coverage,
            QRectF(0, 0, 4, 1),
            QRectF(0, 0, 4, 1),
            1.0,
        )
        np.testing.assert_array_equal(coverage[0], np.array((
            (35, 32, 32, 80),
            (85, 58, 38, 56),
            (135, 82, 42, 36),
            (185, 108, 48, 1),
        ), dtype=np.uint8))

        hard = LinearGradientPaint(stops=(
            GradientStop(0.5, (255, 0, 0), 1.0),
            GradientStop(0.5, (0, 0, 255), 1.0),
        ))
        raster = rasterize_effect_paint(
            hard, QRectF(0, 0, 3, 1), QRectF(0, 0, 3, 1), 1.0, 3, 1
        )
        self.assertEqual(raster[0, 0, :3].tolist(), [255, 0, 0])
        self.assertEqual(raster[0, 1, :3].tolist(), [0, 0, 255])
        self.assertEqual(raster[0, 2, :3].tolist(), [0, 0, 255])

        opaque = LinearGradientPaint(stops=(
            GradientStop(0.0, (0, 100, 240), 1.0),
            GradientStop(1.0, (0, 100, 240), 1.0),
        ))
        canonical = np.array([[[200, 20, 40, 127]]], dtype=np.uint8)
        recolored = colorize_effect_paint_rgba(
            opaque,
            canonical.copy(),
            rect,
            rect,
            1.0,
        )
        self.assertEqual(recolored[0, 0].tolist(), [0, 100, 240, 127])
        half_alpha = LinearGradientPaint(stops=(
            GradientStop(0.0, (0, 100, 240), 0.5),
            GradientStop(1.0, (0, 100, 240), 0.5),
        ))
        stop_colored = colorize_effect_paint_rgba(
            half_alpha,
            canonical.copy(),
            rect,
            rect,
            1.0,
        )
        self.assertEqual(stop_colored[0, 0].tolist(), [0, 100, 240, 64])

    def test_canonical_alpha_is_extracted_only_when_needed(self) -> None:
        fill = TextFillEffect(paint=self._constant_gradient((20, 60, 220)))
        stroke = StrokeEffect(width=0.2)
        center = replace(stroke, position='center', paint=LinearGradientPaint())
        # An opaque face can cover the inner edge of an outside stroke.
        # Hollow removes that face, so its outline needs an explicit clip.
        for effects, alpha_reads in (
            ((fill,), 0),
            ((center,), 0),
            ((stroke,), 0),
            ((replace(stroke, position='inside'),), 1),
            ((stroke, HollowEffect()), 1),
            ((ShadowEffect(),), 1),
            ((ShadowEffect(shadow_type='inner'),), 1),
        ):
            with self.subTest(effects=effects):
                item = self._item(TextEffectStack(effects=effects))
                self.addCleanup(item.deleteLater)
                renderer = item.effect_renderer
                renderer._effect_raster_state.effect_source_cache.clear()
                with patch.object(
                    renderer, '_pixmap_alpha', wraps=renderer._pixmap_alpha
                ) as pixmap_alpha:
                    frame = renderer._render_pre_mask_effect_surface(
                        renderer.boundingRect(), 1.0
                    )
                self.assertEqual(pixmap_alpha.call_count, alpha_reads)
                self.assertTrue(np.any(pixmap2ndarray(frame)[..., 3]))

    @staticmethod
    def _constant_gradient(color, stop_opacity=1.0):
        return LinearGradientPaint(stops=(
            GradientStop(0.0, color, stop_opacity),
            GradientStop(1.0, color, stop_opacity),
        ))

    @staticmethod
    def _solid_pixmap(color) -> QPixmap:
        pixmap = QPixmap(1, 1)
        pixmap.fill(QColor(*color))
        return pixmap

    def test_repeatable_text_fill_order_blend_and_opacity(self):
        bottom = TextFillEffect(
            paint=self._constant_gradient((100, 150, 200))
        )
        top_colors = {
            'normal': (200, 50, 100),
            'darken': (100, 50, 100),
            'multiply': (78, 29, 78),
            'color_burn': (57, 0, 115),
            'linear_burn': (45, 0, 45),
            'darker_color': (200, 50, 100),
            'lighten': (200, 150, 200),
            'screen': (222, 171, 222),
            'color_dodge': (255, 187, 255),
            'linear_dodge': (255, 200, 255),
            'lighter_color': (100, 150, 200),
        }
        self.assertEqual(tuple(top_colors), TEXT_EFFECT_BLEND_MODES)
        item = self._item(TextEffectStack(effects=(
            TextFillEffect(
                paint=self._constant_gradient((200, 50, 100))
            ),
            StrokeEffect(enabled=False),
            bottom,
        )))
        renderer = item.effect_renderer
        rect = QRectF(0, 0, 1, 1)
        canonical = self._solid_pixmap((12, 34, 56, 255))

        self.assertEqual(renderer._active_text_fills(), (
            bottom, item.blk.fontformat.text_effects.effects[0]
        ))
        for blend_mode, expected in top_colors.items():
            with self.subTest(blend_mode=blend_mode):
                top = TextFillEffect(
                    blend_mode=blend_mode,
                    paint=self._constant_gradient((200, 50, 100)),
                )
                group = renderer._text_fill_group_pixmap(
                    canonical, rect, 1.0, (bottom, top)
                )
                pixel = pixmap2ndarray(group, keep_alpha=True)[0, 0]
                np.testing.assert_allclose(pixel[:3], expected, atol=1)
                self.assertEqual(pixel[3], 255)

        custom_fill = TextFillEffect(
            blend_mode='linear_dodge',
            paint=self._constant_gradient((200, 50, 100)),
        )
        with patch.object(
            renderer,
            '_custom_blend_surface_pixmaps',
            wraps=renderer._custom_blend_surface_pixmaps,
        ) as custom_blend:
            renderer._text_fill_group_pixmap(
                canonical, rect, 1.0, (custom_fill,)
            )
            self.assertEqual(custom_blend.call_count, 0)
            renderer._text_fill_group_pixmap(
                canonical, rect, 1.0, (custom_fill, custom_fill)
            )
            self.assertEqual(custom_blend.call_count, 1)

        partial_canonical = self._solid_pixmap((12, 34, 56, 128))
        repeated = renderer._text_fill_group_pixmap(
            partial_canonical, rect, 1.0, (bottom, bottom)
        )
        self.assertEqual(
            pixmap2ndarray(repeated, keep_alpha=True)[0, 0, 3], 128
        )

        half = renderer._text_fill_group_pixmap(
            canonical,
            rect,
            1.0,
            (TextFillEffect(
                opacity=0.5,
                paint=self._constant_gradient((1, 2, 3)),
            ),),
        )
        quarter = renderer._text_fill_group_pixmap(
            canonical,
            rect,
            1.0,
            (TextFillEffect(
                opacity=0.5,
                paint=self._constant_gradient((1, 2, 3), 0.5),
            ),),
        )
        erased = renderer._text_fill_group_pixmap(
            canonical,
            rect,
            1.0,
            (TextFillEffect(opacity=0.0),),
        )
        self.assertEqual(pixmap2ndarray(half, keep_alpha=True)[0, 0, 3], 128)
        self.assertEqual(
            pixmap2ndarray(quarter, keep_alpha=True)[0, 0, 3], 64
        )
        self.assertEqual(
            pixmap2ndarray(erased, keep_alpha=True)[0, 0, 3], 0
        )

    def test_missing_texture_fill_is_skipped_without_hiding_valid_sibling(self):
        item = self._item(TextEffectStack())
        renderer = item.effect_renderer
        rect = QRectF(0, 0, 1, 1)
        canonical = self._solid_pixmap((12, 34, 56, 255))
        missing = TextFillEffect(paint=TexturePaint(RasterAssetRef(
            'assets/' + 'a' * 64 + '.png', 'missing.png'
        )))
        valid = TextFillEffect(
            paint=self._constant_gradient((20, 60, 220))
        )

        with patch.object(renderer, '_project_raster', return_value=None):
            self.assertIsNone(renderer._text_fill_group_pixmap(
                canonical, rect, 1.0, (missing,)
            ))
            group = renderer._text_fill_group_pixmap(
                canonical, rect, 1.0, (valid, missing)
            )

        pixel = pixmap2ndarray(group, keep_alpha=True)[0, 0]
        np.testing.assert_allclose(pixel, (20, 60, 220, 255), atol=1)

    def test_empty_texture_and_image_do_not_enter_the_raster_path(self):
        stack = TextEffectStack(effects=(TextFillEffect(
            paint=TexturePaint()
        ), ImageEffect()))
        item = self._item(stack)
        renderer = item.effect_renderer

        self.assertFalse(stack.has_active_effects)
        self.assertFalse(renderer.has_raster_effects())
        with patch.object(renderer, '_project_raster') as project_raster:
            pixels = self._render(item)
        project_raster.assert_not_called()
        self.assertGreater(np.count_nonzero(pixels[..., 3]), 0)

        item.set_export_effect_render(True)
        try:
            self._render(item)
            self.assertIsNone(item.export_effect_error)
        finally:
            item.set_export_effect_render(False)

    def test_generated_layers_apply_blend_modes_in_isolated_surface(self):
        item = self._item(TextEffectStack())
        renderer = item.effect_renderer
        rect = QRectF(0, 0, 1, 1)
        source = self._solid_pixmap((100, 150, 200, 255))
        layer = self._solid_pixmap((200, 50, 100, 255))
        alpha = np.full((1, 1), 255, dtype=np.uint8)
        expected_colors = {
            'normal': (200, 50, 100),
            'darken': (100, 50, 100),
            'multiply': (78, 29, 78),
            'color_burn': (57, 0, 115),
            'linear_burn': (45, 0, 45),
            'darker_color': (200, 50, 100),
            'lighten': (200, 150, 200),
            'screen': (222, 171, 222),
            'color_dodge': (255, 187, 255),
            'linear_dodge': (255, 200, 255),
            'lighter_color': (100, 150, 200),
        }

        for blend_mode, expected in expected_colors.items():
            with self.subTest(blend_mode=blend_mode), patch.object(
                renderer,
                '_cached_effect_source',
                return_value=(source, alpha),
            ), patch.object(
                renderer, '_generated_effect_pixmap', return_value=layer
            ), patch.object(
                renderer,
                '_custom_blend_surface_pixmaps',
                wraps=renderer._custom_blend_surface_pixmaps,
            ) as custom_blend:
                effect = ShadowEffect(blend_mode=blend_mode)
                result = renderer._composite_generated_layer_batch(
                    source, ((0, effect),), rect, 1.0
                )
                self.assertEqual(
                    custom_blend.call_count,
                    int(blend_mode in CUSTOM_BLEND_MODES),
                )
            pixel = pixmap2ndarray(result, keep_alpha=True)[0, 0]
            np.testing.assert_allclose(pixel[:3], expected, atol=1)
            self.assertEqual(pixel[3], 255)

        stroke_item = self._item(TextEffectStack(effects=(StrokeEffect(
            blend_mode='linear_burn', position='center'
        ),)))
        self.assertEqual(stroke_item.effect_renderer._effect_flags(), (
            True, True
        ))
        self.assertFalse(
            stroke_item.effect_renderer._all_strokes_vector_compatible()
        )

    def test_generated_layer_painter_setup_failure_restores_state(self):
        item = self._item(TextEffectStack())
        renderer = item.effect_renderer
        rect = QRectF(0, 0, 1, 1)
        source = self._solid_pixmap((100, 150, 200, 255))
        alpha = np.full((1, 1), 255, dtype=np.uint8)
        previous_error = EffectRasterAllocationError('previous')

        with patch.object(
            renderer,
            '_prepare_effect_surface_painter',
            side_effect=RuntimeError('setup failed'),
        ):
            with self.assertRaises(EffectRasterAllocationError) as direct:
                renderer._begin_effect_layer_painter(source, rect, 1.0)
            self.assertIsInstance(direct.exception.__cause__, RuntimeError)
            probe = QPainter(source)
            self.assertTrue(probe.isActive())
            probe.end()

        def fail_during_guarded_setup(
            _painter: QPainter, _render_scale: float
        ) -> None:
            self.assertTrue(renderer.capturing_surface)
            self.assertIsNone(renderer.surface_raster_error)
            raise RuntimeError('guarded setup failed')

        renderer.capturing_surface = False
        renderer.surface_raster_error = previous_error
        with patch.object(
            renderer,
            '_prepare_effect_surface_painter',
            side_effect=fail_during_guarded_setup,
        ), patch.object(
            renderer,
            '_cached_effect_source',
            return_value=(source, alpha),
        ), self.assertRaises(EffectRasterAllocationError) as composite:
            renderer._composite_generated_layer_batch(
                source, ((0, ShadowEffect()),), rect, 1.0
            )

        self.assertIsInstance(composite.exception.__cause__, RuntimeError)
        self.assertFalse(renderer.capturing_surface)
        self.assertIs(renderer.surface_raster_error, previous_error)

    def test_gradient_replaces_foreground_and_stop_opacity_overwrites_alpha(self):
        plain = self._item(TextEffectStack())
        opaque = self._item(TextEffectStack(effects=(
            TextFillEffect(
                paint=self._constant_gradient((0, 0, 255))
            ),
        )))
        partial = self._item(TextEffectStack(effects=(
            TextFillEffect(
                paint=self._constant_gradient((0, 0, 255), 0.5),
            ),
        )))
        transparent = self._item(TextEffectStack(effects=(
            TextFillEffect(
                paint=self._constant_gradient((0, 0, 255), 0.0),
            ),
        )))

        plain_pixels = self._render(plain)
        opaque_pixels = self._render(opaque)
        partial_pixels = self._render(partial)
        transparent_pixels = self._render(transparent)
        self.assertLessEqual(
            np.max(np.abs(
                plain_pixels[..., 3].astype(np.int16)
                - opaque_pixels[..., 3].astype(np.int16)
            )),
            4,
        )
        visible = opaque_pixels[..., 3] > 160
        self.assertTrue(np.any(visible))
        self.assertGreater(
            np.mean(opaque_pixels[..., 2][visible]),
            np.mean(opaque_pixels[..., 0][visible]),
        )
        expected_partial_alpha = np.rint(
            opaque_pixels[..., 3].astype(np.float32) * 0.5
        ).astype(np.uint8)
        self.assertLessEqual(
            np.max(np.abs(
                partial_pixels[..., 3].astype(np.int16)
                - expected_partial_alpha.astype(np.int16)
            )),
            2,
        )
        self.assertEqual(np.max(transparent_pixels[..., 3]), 0)

    def test_text_fill_phase_hollow_and_shadow_silhouette(self):
        text_fill = TextFillEffect(
            paint=self._constant_gradient((0, 0, 255))
        )
        shadow = ShadowEffect(
            paint=SolidPaint((0, 255, 0)),
            angle=26.565,
            distance=0.224,
            blur=0.05,
        )
        without_fill_item = self._item(TextEffectStack(effects=(shadow,)))
        with_fill_item = self._item(TextEffectStack(effects=(
            shadow, text_fill,
        )))
        without_fill = pixmap2ndarray(
            without_fill_item.effect_renderer._render_pre_mask_effect_surface(
                without_fill_item.effect_renderer.boundingRect(), 1.0
            ),
            keep_alpha=True,
        )
        with_fill = pixmap2ndarray(
            with_fill_item.effect_renderer._render_pre_mask_effect_surface(
                with_fill_item.effect_renderer.boundingRect(), 1.0
            ),
            keep_alpha=True,
        )
        np.testing.assert_array_equal(
            without_fill[..., 3], with_fill[..., 3]
        )

        hollow = HollowEffect()
        hollow_plain = self._render(self._item(TextEffectStack(effects=(
            StrokeEffect(
                width=0.2,
                position='outside',
                paint=SolidPaint((0, 255, 0)),
            ),
            hollow,
        ))))
        hollow_fill = self._render(self._item(TextEffectStack(effects=(
            StrokeEffect(
                width=0.2,
                position='outside',
                paint=SolidPaint((0, 255, 0)),
            ),
            hollow,
            text_fill,
        ))))
        np.testing.assert_array_equal(hollow_plain, hollow_fill)

        inside = self._render(self._item(TextEffectStack(effects=(
            text_fill,
            StrokeEffect(
                width=0.35,
                position='inside',
                paint=SolidPaint((0, 255, 0)),
            ),
            ShadowEffect(
                shadow_type='inner',
                angle=0.0,
                distance=0.12,
            ),
        ))))
        visible_inside = inside[..., 3] > 160
        self.assertTrue(np.any(
            (inside[..., 1] > inside[..., 2]) & visible_inside
        ))

    def test_completed_surface_bands_solid_and_gradient_center_strokes(self):
        item = self._item(TextEffectStack())
        renderer = item.effect_renderer
        solid = TextEffectStack(effects=(StrokeEffect(
            width=0.2,
            paint=SolidPaint((0, 0, 255)),
            position='center',
        ),))
        gradient = TextEffectStack(effects=(StrokeEffect(
            width=0.2,
            paint=LinearGradientPaint(),
            position='center',
        ),))

        with patch.object(
            renderer,
            '_positioned_stroke_band',
            wraps=renderer._positioned_stroke_band,
        ) as band:
            item.set_text_effects(solid)
            solid_calls = band.call_count
            self.assertGreater(solid_calls, 0)
            self.assertEqual(renderer._effect_flags(), (True, False))
            item.set_text_effects(gradient)
            self.assertGreater(band.call_count, solid_calls)
            self.assertEqual(renderer._effect_flags(), (True, True))
        self.assertGreater(np.count_nonzero(self._render(item)[..., 3]), 0)

    def _check_outside_stroke(
        self, item: TextBlkItem, *, export: bool, widths: tuple[float, ...] = (0.18,),
    ) -> None:
        # White on white isolates the face. Black behind it rules out an
        # accidentally invisible stroke, including on the export path.
        scene = item.scene()
        item.set_export_effect_render(export)
        scene.setBackgroundBrush(QColor('white'))
        plain = self._render(item)
        self.assertTrue(np.any(plain[..., 0] < 128))
        for width in widths:
            stroke = replace(self._white_stroke, width=width)
            item.set_text_effects(TextEffectStack(effects=(stroke,)))
            np.testing.assert_array_equal(self._render(item), plain)
            scene.setBackgroundBrush(QColor('black'))
            self.assertTrue(np.any(self._render(item)[..., 0] > 200))
            scene.setBackgroundBrush(QColor('white'))
        item.set_text_effects(TextEffectStack())
        np.testing.assert_array_equal(self._render(item), plain)
        self.assertIsNone(item.export_effect_error)
        item.set_export_effect_render(False)

    @staticmethod
    def _unpadded_lines(item: TextBlkItem) -> list[tuple[int, int, QPointF]]:
        # A 1/64 px error may only become visible at a different zoom or DPI.
        origin = QPointF(item.padding(), item.padding())
        lines = []
        block = item.document().firstBlock()
        while block.isValid():
            layout = block.layout()
            for number in range(layout.lineCount()):
                line = layout.lineAt(number)
                lines.append((block.position() + line.textStart(), line.textLength(), line.position() - origin))
            block = block.next()
        return lines

    def test_bubble_fit_ignores_outside_stroke_on_both_edges(self) -> None:
        pinch = ((0, 0), (1, 0), (1, .476), (.86, .479), (.86, .521), (1, .524),
                 (1, 1), (0, 1), (0, .524), (.14, .521), (.14, .479), (0, .476))
        corner = ((0, 0), (1, 0), (1, .5), (.5, .5), (.5, 1), (0, 1))
        for vertical, text in ((False, 'A wider line\nA wide line'), (True, '천지현황우주\n천지현황우')):
            frame = (0, 0, 180, 216) if vertical else (0, 0, 320, 190)
            for points in (pinch, corner):
                for edge in (0, 2):
                    with self.subTest(vertical=vertical, edge=edge, pinch=points is pinch), \
                            patch.object(pcfg, 'bubble_margin_ratio', .35):
                        nodes = [(1 - x if edge else x, y) for x, y in points]
                        if vertical:
                            nodes = [(1 - y, x) for x, y in nodes]
                        shape = BubbleShape(frame, tuple(point * 3 for point in nodes))
                        # Start both fits from the same unscaled document. Refitting
                        # a previously rounded rich-text size can hide drift.
                        results = []
                        for enabled in (False, True):
                            item = self._black_text(text, vertical=vertical)
                            item.setAlignment(edge)
                            item.setVerticalAlignment(edge)
                            item.set_bubble_shape(shape, True, QRectF(*frame))
                            stack = TextEffectStack(effects=(self._white_stroke,))
                            if enabled:
                                item.set_text_effects(stack)
                            fit = fit_text_in_shape(item, auto_size=True)
                            self.assertFalse(fit.overflow)
                            lines = self._unpadded_lines(item)
                            results.append((fit.font_size, lines))
                            item.scene().setBackgroundBrush(QColor('white'))
                            pixels = self._render(item)
                            item.set_text_effects(TextEffectStack() if enabled else stack)
                            self.assertEqual(self._unpadded_lines(item), lines)
                            np.testing.assert_array_equal(self._render(item), pixels)
                        self.assertEqual(results[0], results[1])

    @patch.object(pcfg, 'bubble_margin_ratio', 1.)
    def test_right_aligned_bubble_keeps_wide_ruby_across_zero(self) -> None:
        item = self._black_text('日本\n語')
        item.setFontFamily('Malgun Gothic')
        item.setFontSize(px2pt(25))
        item.setAlignment(2)
        frame = (48, 26, 255, 158)
        item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
        item.startEdit()
        cursor = item.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
        item.setTextCursor(cursor)
        item.setRuby('group', 'にほんごです', 'over')
        item.endEdit(keep_focus=False)
        lines = self._unpadded_lines(item)
        item.scene().setBackgroundBrush(QColor('white'))
        plain = self._render(item)
        for width in (.18, 1., 2.):
            item.set_text_effects(TextEffectStack(effects=(replace(self._white_stroke, width=width),)))
            self.assertEqual(self._unpadded_lines(item), lines)
            np.testing.assert_array_equal(self._render(item), plain)

    def test_bubble_margin_refreshes_projected_stroke(self) -> None:
        # A hard line break can leave every margin with the same layout.
        # Let the bundled font wrap naturally and prove a reflow took place.
        item = self._black_text('Welcome back!')
        item.setFontFamily(self._fixture_family)
        frame = (48, 26, 255, 158)
        item.set_bubble_shape(BubbleShape.rectangle(frame), True, QRectF(*frame))
        item.set_text_transform(TextTransformStack((
            ProjectiveTextTransform(vertical_scale=1.2, rotation_y=20, perspective=.6),
        )))
        stack = TextEffectStack(effects=(self._white_stroke,))
        item.set_text_effects(stack)
        line_counts = set()
        for margin in (.75, .35, 1., .75):
            with self.subTest(margin=margin), patch.object(pcfg, 'bubble_margin_ratio', margin):
                # Reflow with the outline active. A stale white outline is
                # invisible on white, so compare it on black after rebuilding.
                item.refresh_layout()
                line_counts.add(item.document().firstBlock().layout().lineCount())
                item.scene().setBackgroundBrush(QColor('black'))
                refreshed = self._render(item)
                item.set_text_effects(TextEffectStack())
                for export in (False, True):
                    self._check_outside_stroke(item, export=export)
                item.set_text_effects(stack)
                item.scene().setBackgroundBrush(QColor('black'))
                np.testing.assert_array_equal(self._render(item), refreshed)
        self.assertGreater(len(line_counts), 1)

    def test_first_outline_layout_uses_document_dpi(self) -> None:
        item = self._black_text('Test\nHello!')
        device = QImage(420, 260, QImage.Format.Format_ARGB32_Premultiplied)
        device.setDotsPerMeterX(5669)
        device.setDotsPerMeterY(5669)
        original = item.layout.paintDevice()
        try:
            item.layout.setPaintDevice(device)
            item.layout.reLayoutEverything()
            renderer = item.effect_renderer
            clone = renderer._clone_outline_document()
            renderer._prepare_outline_layout(clone, stroke=True)
            live = item.document().firstBlock().layout().lineAt(0)
            copied = clone.firstBlock().layout().lineAt(0)
            self.assertGreater(live.naturalTextWidth(), 0)
            self.assertEqual(copied.naturalTextWidth(), live.naturalTextWidth())
        finally:
            item.layout.setPaintDevice(original)

    def test_overlapping_glyphs_fade_once_with_and_without_an_outside_stroke(self) -> None:
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                # The stems overlap in both writing modes. Scaling bypasses
                # Qt's device cache, which normally fades the whole item.
                item = self._black_text('HH', vertical=vertical)
                item.setFontFamily(self._fixture_family)
                item.setFontSize(px2pt(36))
                item.setLetterSpacing(.5)
                item.set_text_transform(TextTransformStack((
                    ProjectiveTextTransform(vertical_scale=1.2),
                )))
                item.scene().setBackgroundBrush(QColor('white'))
                stack = TextEffectStack(effects=(self._white_stroke,), overall_opacity=.5)
                item.set_text_effects(stack)
                outlined = self._render(item)
                hidden = replace(self._white_stroke, enabled=False)
                item.set_text_effects(replace(stack, effects=(hidden,)))
                plain = self._render(item)

                # Two separate 50% passes would leave only 25% white (64).
                self.assertAlmostEqual(int(plain[..., 0].min()), 128, delta=1)
                np.testing.assert_allclose(plain, outlined, rtol=0, atol=1)

    def test_translucent_outside_stroke_keeps_device_position_at_fractional_dpi(self) -> None:
        item = self._black_text('Hello')
        item.setFontFamily(self._fixture_family)
        scene = item.scene()
        scene.setSceneRect(0, 0, 256, 192)
        scene.setBackgroundBrush(QColor('white'))

        def render(enabled: bool, ratio: float) -> np.ndarray:
            item.set_text_effects(TextEffectStack(
                overall_opacity=.5, effects=(replace(self._white_stroke, enabled=enabled),),
            ))
            size = scene.sceneRect().size().toSize() * ratio
            image = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
            image.setDevicePixelRatio(ratio)
            image.fill(Qt.GlobalColor.white)
            with QPainter(image) as painter:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                scene.render(painter, scene.sceneRect(), scene.sceneRect())
            return pixmap2ndarray(image)

        # These positions exercise half-pixel origins and a device cache
        # height that Qt rounds down instead of up.
        for ratio, y in ((1.5, 38), (1.625, 37), (1.875, 37)):
            with self.subTest(ratio=ratio):
                item.setRect([68, y, 120, 115])
                plain = render(False, ratio)
                self.assertLess(plain[..., 0].min(), 160)
                np.testing.assert_allclose(render(True, ratio), plain, rtol=0, atol=2)

    def test_failed_translucent_group_leaves_destination_intact(self) -> None:
        item = self._black_text('Test')
        item.set_text_effects(TextEffectStack(effects=(self._white_stroke,)))
        renderer = item.effect_renderer
        option = QStyleOptionGraphicsItem()
        option.exposedRect = item.boundingRect()
        image = QImage(420, 260, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        untouched = image.copy()

        def fail(layer: QPainter, *_args: object, **_kwargs: object) -> None:
            layer.fillRect(QRectF(20, 20, 10, 7), QColor('red'))
            raise ValueError('interrupted paint')

        painter = QPainter(image)
        try:
            painter.setOpacity(.5)
            with patch.object(renderer, '_draw_effects', fail), self.assertRaisesRegex(ValueError, 'interrupted'):
                renderer.paint_item(painter, option, None, super(TextBlkItem, item).paint)
            self.assertEqual(image, untouched)
            renderer.paint_item(painter, option, None, super(TextBlkItem, item).paint)
        finally:
            painter.end()
        self.assertNotEqual(image, untouched)

    def test_projected_synthetic_bold_stays_inside_paint_bounds(self) -> None:
        item = self._black_text('W')
        item.setFontFamily(self._fixture_family)
        item.setFontSize(px2pt(48))
        bold = SyntheticBoldEffect(x=.05, y=.05)
        item.set_export_effect_render(True)
        item.scene().setBackgroundBrush(QColor('white'))
        for angle, depth, width, alignment in ((25, .4, 16, 0), (-30, .8, 22.125, 2)):
            item.setAlignment(alignment)
            item.setRect([100.25, 60.25, width, 88])
            item.set_text_transform(TextTransformStack((
                ProjectiveTextTransform(rotation_y=angle, perspective=depth),
            )))
            for effects in ((bold, self._white_stroke), (bold,)):
                with self.subTest(angle=angle, stroke=len(effects) > 1):
                    item.set_text_effects(TextEffectStack(effects=effects))
                    y, x = np.where(self._render(item)[..., 0] < 128)
                    self.assertGreater(x.size, 0)
                    # _render offsets the scene by 30 px. Allow for edge sampling.
                    rect = item.sceneBoundingRect().translated(30, 30).adjusted(-2, -2, 2, 2)
                    self.assertTrue(rect.contains(QPointF(float(x.min()), float(y.min()))))
                    self.assertTrue(rect.contains(QPointF(float(x.max()), float(y.max()))))
        self.assertIsNone(item.export_effect_error)

    def test_synthetic_bold_keeps_annotations_without_an_outside_stroke(self) -> None:
        bold = SyntheticBoldEffect(x=.05, y=.05)
        for vertical in (False, True):
            for position in ('over', 'under', 'emphasis'):
                with self.subTest(vertical=vertical, position=position):
                    item = self._black_text('HH', vertical=vertical)
                    item.setFontFamily(self._fixture_family)
                    item.startEdit()
                    cursor = item.textCursor()
                    cursor.select(QTextCursor.SelectionType.Document)
                    item.setTextCursor(cursor)
                    if position == 'emphasis':
                        item.setEmphasis('filled dot', 'over right')
                    else:
                        item.setRuby('group', 'reading', position)
                    item.endEdit(keep_focus=False)
                    item.scene().setBackgroundBrush(QColor('white'))
                    item.set_text_effects(TextEffectStack(effects=(bold, self._white_stroke)))
                    outlined = self._render(item)
                    item.set_text_effects(TextEffectStack(effects=(bold,)))
                    self.assertFalse(item.layout.annotation_ink_bounds().isEmpty())
                    # GDI can round a dot's antialiased edge differently
                    # when it is drawn into a tightly cropped surface.
                    np.testing.assert_allclose(self._render(item), outlined, rtol=0, atol=3)

    def test_normal_outside_stroke_keeps_inside_stroke_on_the_face(self) -> None:
        inside = StrokeEffect(width=.24, position='inside', paint=SolidPaint((195, 20, 0)))
        for vertical in (False, True):
            item = self._black_text('Hi!', vertical=vertical)
            item.setFontFamily(self._fixture_family)
            item.set_text_transform(TextTransformStack((
                ProjectiveTextTransform(vertical_scale=1.2),
            )))
            item.scene().setBackgroundBrush(QColor('white'))
            item.set_text_effects(TextEffectStack(effects=(inside,)))
            face = self._render(item)
            self.assertTrue(np.any(np.ptp(face[..., :3], axis=2) > 30))
            for effects in ((inside, self._white_stroke), (self._white_stroke, inside)):
                with self.subTest(vertical=vertical, first=effects[0].position):
                    item.set_text_effects(TextEffectStack(effects=effects))
                    np.testing.assert_allclose(self._render(item), face, rtol=0, atol=2)
                    item.scene().setBackgroundBrush(QColor('black'))
                    self.assertTrue(np.any(self._render(item)[..., :3].min(axis=2) > 200))
                    item.scene().setBackgroundBrush(QColor('white'))

    def test_outside_stroke_preserves_rotated_text_box(self) -> None:
        item = self._black_text('안녕')
        item.setAngle(12)  # Item rotation is independent of text transforms.
        for export in (False, True):
            with self.subTest(export=export):
                self._check_outside_stroke(item, export=export)

    def test_ime_preedit_follows_slanted_text_fill(self) -> None:
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                item = self._black_text('안!', vertical=vertical)
                item.set_text_transform(TextTransformStack((
                    ProjectiveTextTransform(vertical_scale=1.2),
                ), glyph_slant_angle=20))
                self._check_ime_fill(item, '녕', 1)

    def test_outside_stroke_keeps_overflowing_vertical_bubble_ink(self) -> None:
        item = self._black_text('안녕', vertical=True)
        frame = QRectF(140, 60, 40, 60)
        item.set_bubble_shape(BubbleShape.rectangle(frame.getRect()), True, frame)
        for scale in (1.0, 1.2):
            item.set_text_transform(TextTransformStack((
                ProjectiveTextTransform(vertical_scale=scale),
            )))
            for export in (False, True):
                with self.subTest(scale=scale, export=export):
                    self._check_outside_stroke(item, export=export, widths=(0.18, 1.0))

    def test_outside_stroke_keeps_emphasis_and_base_text_in_place(self) -> None:
        item = self._black_text('日本')
        item.setFontFamily('Malgun Gothic')
        item.setRect([0, 0, 242, 145])
        item.startEdit()
        cursor = item.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        item.setTextCursor(cursor)
        item.setEmphasis('filled dot', 'over right')
        item.endEdit(keep_focus=False)
        item.set_text_transform(TextTransformStack((
            ProjectiveTextTransform(vertical_scale=1.2),
        )))
        item.scene().setBackgroundBrush(QColor('white'))
        for size in (24, 30):
            with self.subTest(points=size):
                item.setFontSize(size)
                plain = self._render(item)
                # A fractional drift can be invisible until zoom or export
                # moves either the mark or the base across a pixel boundary.
                block = item.document().firstBlock()
                top = block.layout().lineAt(0).y()
                item.set_text_effects(TextEffectStack(effects=(self._white_stroke,)))
                np.testing.assert_array_equal(self._render(item), plain)
                self.assertEqual(block.layout().lineAt(0).y() - item.padding(), top)
            item.set_text_effects(TextEffectStack())

    def test_outside_stroke_preserves_glyphs_and_combined_digits(self) -> None:
        for text, vertical in (('안녕', False), ('第12話', True), ('第１２話', True)):
            item = self._black_text(text, vertical=vertical)
            if vertical:
                item.startEdit()
                self._combine_digits(item)
                item.endEdit(keep_focus=False)
            # Fractional placement exposes rounding changes from effect padding.
            item.setPos(0.375, 0.375)
            for scale, export in ((1.0, False), (1.2, False), (1.2, True)):
                with self.subTest(text=text, scale=scale, export=export):
                    item.set_text_transform(TextTransformStack((
                        ProjectiveTextTransform(vertical_scale=scale),
                    )))
                    self._check_outside_stroke(item, export=export, widths=(0.18, 1.0))

    def _combine_digits(self, item: TextBlkItem) -> None:
        cursor = item.textCursor()
        cursor.setPosition(1)
        cursor.setPosition(3, QTextCursor.MoveMode.KeepAnchor)
        item.setTextCursor(cursor)
        item.setTateChuYoko(True)
        self.assertTrue(item.tate_chu_yoko_enabled())

    def test_stroke_follows_ime_preedit_before_commit(self) -> None:
        stack = TextEffectStack(effects=(self._white_stroke,))
        # In vertical text the exclamation mark can use a different font
        # from the composing syllable. Its outline must keep the same baseline.
        for initial, syllable in (
            ('', '안'), ('안!', '녕'), ('안! 오늘은\n날씨가 좋아요', '녕'),
        ):
            for vertical in (False, True):
                with self.subTest(initial=initial, vertical=vertical):
                    item = self._black_text(initial, vertical=vertical)
                    item.set_text_effects(stack)
                    self._begin_ime_edit(item, 1 if initial else 0)
                    steps = item.document().availableUndoSteps()
                    if '\n' in initial:
                        # Split a shaped run, then shrink the composing glyph.
                        # A fresh committed render must show no leftover ink.
                        for text in ('Hi', '넓', 'ㄴ'):
                            self._compose(item, text)
                            self._render(item)
                    self._compose(item, syllable)
                    composing = self._render(item)
                    self.assertTrue(np.any(composing[..., 0] > 200))
                    self.assertEqual(item.toPlainText(), initial)
                    self.assertEqual(item.document().availableUndoSteps(), steps)

                    self._commit_ime(item, syllable)
                    # Compare the same live paint path with the caret hidden.
                    # Leaving edit mode can switch Qt from subpixel to grayscale
                    # antialiasing, even with no stroke.
                    with patch.object(item.layout, 'defer_cursor_paint', True):
                        np.testing.assert_array_equal(self._render(item), composing)
                    item.endEdit(keep_focus=False)
                    self.assertEqual(
                        item.toPlainText(), initial[:1] + syllable + initial[1:],
                    )
                    # The transparent scene still exposes exact outline coverage.
                    np.testing.assert_array_equal(
                        self._render(item)[..., 3], composing[..., 3],
                    )
                    item.undo()
                    self.assertEqual(item.toPlainText(), initial)

    def _begin_ime_edit(
        self, item: TextBlkItem, pos: int, *, ruby: Optional[tuple[int, str]] = None, tcy: bool = False,
    ) -> None:
        view = QGraphicsView(item.scene())
        self.addCleanup(view.deleteLater)
        self.addCleanup(view.close)
        view.show()
        view.setFocus()
        item.startEdit()
        if tcy:
            self._combine_digits(item)
        cursor = item.textCursor()
        if ruby:
            start, reading = ruby
            cursor.setPosition(start)
            cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
            item.setTextCursor(cursor)
            item.setRuby('group', reading, 'over')
        cursor.setPosition(pos)
        item.setTextCursor(cursor)
        self.app.processEvents()

    @staticmethod
    def _compose(item: TextBlkItem, text: str) -> None:
        # Keep the blinking caret out of pixel comparisons.
        caret = QInputMethodEvent.Attribute(QInputMethodEvent.AttributeType.Cursor, 1, 0, None)
        item.inputMethodEvent(QInputMethodEvent(text, [caret]))

    @staticmethod
    def _commit_ime(item: TextBlkItem, text: str) -> None:
        event = QInputMethodEvent()
        event.setCommitString(text)
        item.inputMethodEvent(event)

    def test_selection_spanning_preedit_leaves_the_composition_unselected(self) -> None:
        item = self._black_text('AB')
        self._begin_ime_edit(item, 1)
        item.inputMethodEvent(QInputMethodEvent('X', []))
        cursor = item.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        selection = QAbstractTextDocumentLayout.Selection()
        selection.cursor = cursor
        fmt = QTextCharFormat()
        fmt.setBackground(QColor('red'))
        fmt.setForeground(QColor('red'))
        selection.format = fmt
        context = QAbstractTextDocumentLayout.PaintContext()
        context.selections = [selection]
        renderer = item.effect_renderer
        image = QImage(320, 180, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            renderer._paint_preedit(painter, renderer._editing_feedback_context(context))
        finally:
            painter.end()
        # A and B have separate highlight bands with an unselected X between.
        pixels = pixmap2ndarray(image, keep_alpha=True)
        red = (pixels[..., 0] > 200) & (pixels[..., 1] < 64) & (pixels[..., 3] > 128)
        columns = red.any(axis=0)
        self.assertEqual(np.count_nonzero(columns[1:] & ~columns[:-1]), 2)
        item.inputMethodEvent(QInputMethodEvent())
        item.endEdit(keep_focus=False)

    def _check_ime_fill(
        self, item: TextBlkItem, text: str, pos: int, *, reading: str = '',
        tcy: bool = False, repaints: int = 1,
    ) -> None:
        initial = item.toPlainText()
        fill = TextFillEffect(paint=self._constant_gradient((0, 0, 255)))
        item.set_text_effects(TextEffectStack(
            effects=(fill,) if reading else (self._white_stroke, fill),
        ))
        self._begin_ime_edit(item, pos, ruby=(0, reading) if reading else None, tcy=tcy)
        self._compose(item, text)
        # A borrowed selection format can expire between repaints. With the
        # caret hidden, the entire preedit image must remain stable, even if
        # both colors would still be present after a one-pixel shift.
        pixels = self._render(item)
        for _ in range(1, repaints):
            np.testing.assert_array_equal(self._render(item), pixels)
        ink = (pixels[..., 3] > 160) & (pixels[..., :3].max(axis=2) < 64)
        self.assertTrue(ink.any())
        blue = (pixels[..., 3] > 160) & (pixels[..., 2] > 192) & (pixels[..., 0] < 64)
        self.assertTrue(blue.any())
        self.assertEqual(item.toPlainText(), initial)
        self._commit_ime(item, text)
        item.endEdit(keep_focus=False)
        self.assertEqual(item.toPlainText(), initial[:pos] + text + initial[pos:])
        committed = self._render(item)
        blue = (committed[..., 3] > 64) & (committed[..., 2] > 128) & (committed[..., 0] < 160)
        self.assertEqual(np.count_nonzero(ink & ~blue), 0)

    def test_ime_feedback_keeps_committed_text_colored(self) -> None:
        cases = (
            ((False, '안!', '녕'), (True, '第12話', '3')) if self._has_korean
            else ((False, 'A!', 'B'), (True, '(12)', '3'))
        )
        for vertical, text, preedit in cases:
            with self.subTest(text=text):
                item = self._black_text(text, vertical=vertical)
                if vertical:
                    # The three digits share one vertical cell. Pin their
                    # advances across preedit and commit so the pixel check
                    # catches a displaced run independently of font fallback.
                    item.setFontFamily(self._fixture_family)
                self._check_ime_fill(item, preedit, 2 if vertical else 1, tcy=vertical, repaints=3)

    def test_ime_cursor_stays_in_the_preedit(self) -> None:
        base, reading, preedit = (
            ('志', 'こころざし', '가나') if self._has_korean else ('A', 'reading', 'xy')
        )
        item = self._black_text(base)
        self._begin_ime_edit(item, 1, ruby=(0, reading))

        def caret_rect(offset: int) -> QRectF:
            caret = QInputMethodEvent.Attribute(
                QInputMethodEvent.AttributeType.Cursor, offset, 1, None,
            )
            item.inputMethodEvent(QInputMethodEvent(preedit, [caret]))
            return QRectF(item.inputMethodQuery(Qt.InputMethodQuery.ImCursorRectangle))

        start, end = caret_rect(0), caret_rect(2)
        self.assertLess(start.x(), end.x())
        self.assertEqual(caret_rect(-1), start)
        self.assertEqual(caret_rect(7), end)
        item.inputMethodEvent(QInputMethodEvent())
        item.endEdit(keep_focus=False)
        self.assertEqual(item.toPlainText(), base)

    def test_ime_after_wide_ruby_uses_the_committed_glyph_position(self) -> None:
        base, reading, text = (
            ('志', 'こころざし', '안') if self._has_korean else ('A', 'reading', 'B')
        )
        self._check_ime_fill(self._black_text(base), text, 1, reading=reading)

    def test_ruby_hits_exclude_uncommitted_text(self) -> None:
        text, reading, preedit = (
            ('안日本', 'にほん', '가나') if self._has_korean else ('ABB', 'bbb', 'xy')
        )
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                item = self._black_text(text, vertical=vertical)
                item.setRect([0, 0, 360, 360])
                self._begin_ime_edit(item, 1, ruby=(1, reading))
                item.inputMethodEvent(QInputMethodEvent(preedit, []))
                self.assertEqual(item.toPlainText(), text)
                layout = item.layout
                block = item.document().firstBlock()
                self.assertEqual(block.layout().preeditAreaText(), preedit)
                placement = (
                    layout._vertical_ruby_placements(block)[0] if vertical
                    else layout._ruby_line_placements(block, block.layout().lineAt(0))[0]
                )
                # Both the reading and the base must hit the original
                # document positions even though two extra cells are visible.
                for rect in (placement.cell, placement.ink_bounds):
                    hits = []
                    for fraction in (0.12, 0.5, 0.88):
                        point = rect.center()
                        if vertical:
                            point.setY(rect.top() + rect.height() * fraction)
                        else:
                            point.setX(rect.left() + rect.width() * fraction)
                        hits.append(layout.hitTest(point, Qt.HitTestAccuracy.FuzzyHit))
                    self.assertEqual(hits, [1, 2, 3])
                item.inputMethodEvent(QInputMethodEvent())
                item.endEdit(keep_focus=False)

    def test_preedit_moves_the_effect_surface_and_ruby_with_the_suffix(self) -> None:
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                item = self._black_text('안日本', vertical=vertical)
                self._begin_ime_edit(item, 1, ruby=(1, 'にほん'))
                item.set_text_effects(TextEffectStack(effects=(
                    self._white_stroke,
                    TextFillEffect(paint=self._constant_gradient((0, 0, 220))),
                )))
                self.app.processEvents()
                self._compose(item, '녕')
                before = self._render(item)
                rect = item.inputMethodQuery(Qt.InputMethodQuery.ImCursorRectangle)
                self.assertEqual(item.toPlainText(), '안日本')
                self._commit_ime(item, '녕')
                self.assertFalse(rect.isEmpty())
                self.assertEqual(
                    rect, item.inputMethodQuery(Qt.InputMethodQuery.ImCursorRectangle),
                )
                item.endEdit(keep_focus=False)
                self.assertEqual(item.toPlainText(), '안녕日本')
                # IME feedback owns the composing glyph's color. Compare ink
                # positions since Qt 5 can round edge alpha differently on
                # the first native paint of the reading.
                np.testing.assert_array_equal(
                    before[..., 3] > 0, self._render(item)[..., 3] > 0,
                )

    def test_reopen_and_reapply_preserve_inactive_stroke_width(self) -> None:
        stroke = self._white_stroke
        inactive = (replace(stroke, enabled=False), replace(stroke, opacity=0.0))
        with tempfile.TemporaryDirectory() as directory:
            Image.new('RGB', (320, 180)).save(os.path.join(directory, 'page.png'))
            project = ProjImgTrans(directory)
            project.pages['page.png'] = [
                TextBlock(
                    [0, 0, 320, 180], _bounding_rect=[0, 0, 320, 180],
                    translation='Hello', text_layout_version=1,
                    fontformat=FontFormat(
                        text_effects=TextEffectStack(effects=(effect,)),
                    ),
                )
                for effect in inactive
            ]
            project.save()
            blocks = ProjImgTrans(directory).pages['page.png']
            self.assertEqual(len(blocks), len(inactive))
            for block, expected in zip(blocks, inactive):
                with self.subTest(stroke=expected):
                    item = TextBlkItem(block)
                    self.addCleanup(item.deleteLater)
                    # The legacy width reads zero while the stroke is hidden.
                    # Reapplying the style must preserve the stored width.
                    self.assertEqual(item.effective_text_effects().effects, (expected,))
                    item.set_fontformat(block.fontformat)
                    saved = item.effective_text_effects().effects[0]
                    visible = replace(saved, enabled=True, opacity=1.0)
                    item.set_text_effects(TextEffectStack(effects=(visible,)))
                    self.assertEqual(block.fontformat.stroke_width, stroke.width)

    def test_noop_filter_preserves_public_center_stroke_appearance(self):
        noop = FilterEffect('builtin:noise', params={
            'amount': 0.0, 'mode': 'monochrome', 'seed': 1,
        })
        paints = (
            SolidPaint((20, 60, 220)),
            LinearGradientPaint(stops=(
                GradientStop(0.0, (20, 60, 220)),
                GradientStop(1.0, (220, 60, 20)),
            )),
        )
        for vertical in (False, True):
            for paint in paints:
                stroke = StrokeEffect(
                    width=0.20, position='center', paint=paint
                )
                baseline = self._render(self._item(
                    TextEffectStack(effects=(stroke,)), vertical=vertical
                ))
                for effects in ((noop, stroke), (stroke, noop)):
                    with self.subTest(
                        vertical=vertical,
                        paint=type(paint).__name__,
                        effects=effects,
                    ):
                        filtered = self._render(self._item(
                            TextEffectStack(effects=effects),
                            vertical=vertical,
                        ))
                        delta = np.abs(
                            filtered.astype(np.int16)
                            - baseline.astype(np.int16)
                        )
                        changed = np.count_nonzero(
                            np.any(delta, axis=2)
                        )
                        # The direct Qt face-over-outline and isolated
                        # surface bridge round antialias coverage differently.
                        # Keep this below the former 200/1.1k regression.
                        self.assertLessEqual(
                            int(delta.max()), 100,
                            (int(delta.max()), int(changed)),
                        )
                        self.assertLessEqual(changed, 1000)

    def test_center_coverage_cache_is_reused_when_hollow_changes(self):
        stroke = StrokeEffect(
            width=0.20,
            position='center',
            paint=SolidPaint((20, 60, 220)),
        )
        item = self._item(TextEffectStack(effects=(stroke,)))
        renderer = item.effect_renderer
        renderer._render_effect_surface(renderer.boundingRect(), 0.5)

        with patch.object(
            renderer, 'paint_stroke', wraps=renderer.paint_stroke
        ) as paint_stroke:
            item.set_text_effects(TextEffectStack(effects=(
                stroke, HollowEffect()
            )), preview=True)
        self.assertEqual(paint_stroke.call_count, 0)

    def test_gradient_stroke_positions_flip_hollow_and_multiple_paints(self) -> None:
        def gradient(angle: float = 0.0) -> LinearGradientPaint:
            return LinearGradientPaint(stops=(
                GradientStop(0.0, (255, 0, 0), 1.0),
                GradientStop(0.1, (0, 255, 0), 0.5),
                GradientStop(0.2, (0, 0, 255), 1.0),
            ), angle=angle)

        # Keep the glyphs fixed and black so only the stroke contributes
        # red or blue when the gradient reverses.
        item = self._black_text('\N{FULL BLOCK}' * 5)
        for position in ('inside', 'center', 'outside'):
            for angle in (0.0, 180.0):
                with self.subTest(position=position, angle=angle):
                    stroke = StrokeEffect(
                        width=0.28, position=position,
                        paint=replace(gradient(angle), scale=0.1),
                    )
                    item.set_text_effects(TextEffectStack(effects=(stroke,)))
                    red, _, blue, alpha = np.moveaxis(self._render(item), -1, 0)
                    red_x = np.nonzero((red > 140) & (blue < 100) & (alpha > 20))[1]
                    blue_x = np.nonzero((blue > 140) & (red < 100) & (alpha > 20))[1]
                    self.assertTrue(red_x.size and blue_x.size)
                    if angle == 0.0:
                        self.assertLess(red_x.max(), blue_x.min())
                    else:
                        self.assertGreater(red_x.min(), blue_x.max())

        hollow = self._item(TextEffectStack(effects=(
            StrokeEffect(width=0.28, paint=gradient()),
            HollowEffect(),
        )))
        hollow.setPlainText('\N{FULL BLOCK}')
        hollow.layout.reLayoutEverything()
        hollow.repaint_background()
        hollow_pixels = self._render(hollow)
        bounds = np.argwhere(hollow_pixels[..., 3] > 20)
        center = (bounds.min(0) + bounds.max(0)) // 2
        self.assertEqual(hollow_pixels[center[0], center[1], 3], 0)

        layered = self._item(TextEffectStack(effects=(
            StrokeEffect(width=0.12, paint=gradient()),
            StrokeEffect(
                width=0.28, paint=SolidPaint((255, 255, 0))
            ),
        )))
        layered_pixels = self._render(layered)
        self.assertTrue(np.any(layered_pixels[..., 2] > 140))
        self.assertTrue(np.any(
            (layered_pixels[..., 0] > 140)
            & (layered_pixels[..., 1] > 140)
        ))

    def test_gradient_stop_alpha_reduces_shadow_stroke_silhouette(self):
        def silhouette_sum(stop_opacity):
            item = self._item(TextEffectStack(effects=(
                StrokeEffect(
                    width=0.3,
                    position='outside',
                    paint=LinearGradientPaint(stops=(
                        GradientStop(0.0, (255, 0, 0), stop_opacity),
                        GradientStop(1.0, (0, 0, 255), stop_opacity),
                    )),
                ),
                ShadowEffect(angle=26.565, distance=0.224),
            )))
            item.setPlainText('\N{FULL BLOCK}' * 3)
            item.layout.reLayoutEverything()
            renderer = item.effect_renderer
            bounds = renderer.boundingRect()
            canonical = renderer._capture_effect_source(bounds, 1.0)
            canonical_alpha = renderer._pixmap_alpha(canonical)
            silhouette = self._all_stroke_silhouette(
                renderer, canonical, canonical_alpha, bounds
            )
            return int(pixmap2ndarray(
                silhouette, keep_alpha=True
            )[..., 3].sum())

        self.assertLess(silhouette_sum(0.2), silhouette_sum(1.0))

    def test_stroke_positions_control_coverage_and_external_padding(self):
        paint = SolidPaint((20, 60, 220))

        def rendered(position=None):
            options = {'width': 0.24, 'paint': paint}
            if position is not None:
                options['position'] = position
            item = self._item(TextEffectStack(effects=(
                StrokeEffect(**options),
            )))
            item.setPlainText('\N{FULL BLOCK}')
            item.layout.reLayoutEverything()
            item.repaint_background()
            return item, self._render(item)

        default, default_pixels = rendered()
        center, center_pixels = rendered('center')
        inside, inside_pixels = rendered('inside')
        outside, outside_pixels = rendered('outside')
        plain = self._item(TextEffectStack())
        plain.setPlainText('\N{FULL BLOCK}')
        plain.layout.reLayoutEverything()
        plain_pixels = self._render(plain)

        np.testing.assert_array_equal(default_pixels, outside_pixels)
        self.assertEqual(default.fontformat.text_effects[0].position, 'outside')
        self.assertEqual(inside.padding(), 0.0)
        for item in (center, inside, outside):
            self.assertEqual(item.effect_renderer._stroke_width(), 0.24)
        self.assertAlmostEqual(
            outside.effect_renderer._conservative_effect_padding(),
            center.effect_renderer._conservative_effect_padding(),
        )
        # Committed padding is rounded outward to 1/64 layout units.
        self.assertAlmostEqual(
            outside.padding(),
            center.padding(),
            delta=1.0 / 32.0,
        )

        glyph = plain_pixels[..., 3] > 16
        deep_glyph = cv2.erode(
            glyph.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)
        ) > 0

        def blue(pixels):
            return (
                (pixels[..., 2] > 140)
                & (pixels[..., 0] < 100)
                & (pixels[..., 3] > 16)
            )

        inside_blue = blue(inside_pixels)
        outside_blue = blue(outside_pixels)
        center_blue = blue(center_pixels)
        self.assertGreater(np.count_nonzero(inside_blue), 0)
        self.assertEqual(np.count_nonzero(inside_blue & ~glyph), 0)
        self.assertGreater(np.count_nonzero(outside_blue & ~glyph), 0)
        self.assertEqual(np.count_nonzero(outside_blue & deep_glyph), 0)
        np.testing.assert_array_equal(outside_blue, center_blue)

    def test_hollow_and_shadow_silhouette_use_positioned_stroke_band(self):
        plain = self._item(TextEffectStack())
        plain.setPlainText('\N{FULL BLOCK}')
        plain.layout.reLayoutEverything()
        glyph = self._render(plain)[..., 3] > 16
        distance = cv2.distanceTransform(
            glyph.astype(np.uint8), cv2.DIST_L2, 5
        )
        deepest = np.unravel_index(np.argmax(distance), distance.shape)

        for position in ('inside', 'center', 'outside'):
            with self.subTest(position=position):
                stroke = StrokeEffect(
                    width=0.24,
                    position=position,
                    paint=SolidPaint((20, 60, 220)),
                )
                item = self._item(TextEffectStack(effects=(
                    stroke,
                    HollowEffect(),
                )))
                item.setPlainText('\N{FULL BLOCK}')
                item.layout.reLayoutEverything()
                item.repaint_background()
                pixels = self._render(item)
                blue = (
                    (pixels[..., 2] > 140)
                    & (pixels[..., 0] < 100)
                    & (pixels[..., 3] > 16)
                )

                self.assertGreater(np.count_nonzero(blue), 0)
                self.assertEqual(pixels[deepest][3], 0)
                if position == 'inside':
                    self.assertEqual(np.count_nonzero(blue & ~glyph), 0)
                elif position == 'outside':
                    self.assertGreater(np.count_nonzero(blue & ~glyph), 0)

                renderer = item.effect_renderer
                bounds = renderer.boundingRect()
                canonical = renderer._capture_effect_source(bounds, 1.0)
                canonical_alpha = renderer._pixmap_alpha(canonical)
                silhouette = self._all_stroke_silhouette(
                    renderer, canonical, canonical_alpha, bounds
                )
                silhouette_alpha = pixmap2ndarray(
                    silhouette, keep_alpha=True
                )[..., 3]
                outside_source = (
                    (silhouette_alpha > 16) & (canonical_alpha <= 16)
                )
                if position == 'inside':
                    self.assertEqual(np.count_nonzero(outside_source), 0)
                else:
                    self.assertGreater(np.count_nonzero(outside_source), 0)

    def test_sine_export_near_raster_limits(self) -> None:
        # The 2050-wide case fits by four pixels. Rounding its half-pixel
        # origin outwards alone breaks the budget, even without the border.
        for width, height in ((2048, 1705), (2050, 1705), (8192, 256), (8193, 256)):
            with self.subTest(width=width, height=height):
                canvas = Canvas()
                self.addCleanup(canvas.deleteLater)
                canvas.imgtrans_proj = ProjImgTrans()
                page_width, page_height = width + 64, height + 400
                canvas.baseLayer.setRect(QRectF(0, 0, page_width, page_height))
                canvas.imgtrans_proj.inpainted_array = np.full(
                    (page_height, page_width, 3), 255, dtype=np.uint8,
                )
                block = TextBlock(
                    _bounding_rect=[32, 200, width, height],
                    translation='Sine export', text_layout_version=1,
                    fontformat=FontFormat(
                        font_size=46, alignment=1, frgb=[0, 0, 0],
                        text_transform=TextTransformStack((SineTextTransform(),)),
                    ),
                )
                item = TextBlkItem(block, 0)
                item.setParentItem(canvas.textLayer)
                self.assertTrue(item.geometry_controller.uses_surface_warp())
                if width == 8193:
                    # The source itself exceeds the limit. Export must stay strict.
                    with self.assertRaises(EffectRasterAllocationError):
                        canvas.render_result_img()
                    continue
                result = canvas.render_result_img()
                self.assertEqual((result.width(), result.height()), (page_width, page_height))
                self.assertLess(pixmap2ndarray(result)[..., 0].min(), 128)

    def test_inside_does_not_add_nonlinear_external_padding(self):
        transform = TextTransformStack((SineTextTransform(),))
        plain = self._item(TextEffectStack())
        inside = self._item(TextEffectStack(effects=(
            StrokeEffect(width=0.24, position='inside'),
        )))
        outside = self._item(TextEffectStack(effects=(
            StrokeEffect(width=0.24, position='outside'),
        )))

        for item in (plain, inside, outside):
            item.set_text_transform(transform)

        self.assertEqual(inside.padding(), plain.padding())
        self.assertGreater(outside.padding(), inside.padding())
        self.assertGreater(np.count_nonzero(self._render(inside)[..., 3]), 0)
        self.assertGreater(np.count_nonzero(self._render(outside)[..., 3]), 0)

    def test_first_shadow_card_paints_on_top_in_shared_exterior_pixels(self):
        item = self._item(TextEffectStack(effects=(
            ShadowEffect(
                paint=SolidPaint((255, 0, 0)),
                angle=34.0,
                distance=0.216,
            ),
            ShadowEffect(
                paint=SolidPaint((0, 0, 255)),
                angle=34.0,
                distance=0.216,
            ),
        )))
        renderer = item.effect_renderer
        bounds = renderer.boundingRect()
        base = pixmap2ndarray(
            renderer._render_effect_base(bounds, 1.0), keep_alpha=True
        )
        pixels = pixmap2ndarray(
            renderer._render_effect_surface(bounds, 1.0), keep_alpha=True
        )
        exterior = (base[..., 3] == 0) & (pixels[..., 3] > 200)

        self.assertGreater(np.count_nonzero(exterior), 0)
        self.assertTrue(np.all(
            pixels[..., 0][exterior] > pixels[..., 2][exterior]
        ))

    def test_drop_preserves_fractional_relative_offset(self) -> None:
        item = self._item(TextEffectStack())
        source_alpha = np.zeros((7, 7), dtype=np.uint8)
        source_alpha[3, 3] = 255

        # With no stroke, the same glyphs cast and occlude the shadow.
        pixmap = item.effect_renderer._shadow_pixmap(
            source_alpha,
            ShadowEffect(angle=0.0, distance=0.01),
            item.effect_renderer.boundingRect(),
            1.0,
            canonical_alpha=source_alpha,
        )
        alpha = pixmap2ndarray(pixmap, keep_alpha=True)[..., 3]

        self.assertEqual(alpha[3, 3], 0)
        self.assertGreater(alpha[3, 4], 0)
        self.assertLess(alpha[3, 4], 255)

    def test_shadow_gradient_color_and_stop_opacity_share_block_coordinates(
        self,
    ) -> None:
        item = self._item(TextEffectStack())
        renderer = item.effect_renderer
        source_alpha = np.zeros((1, 6), dtype=np.uint8)
        source_alpha[0, :2] = 255
        rect = QRectF(0, 0, 6, 1)
        shadow = ShadowEffect(
            opacity=0.5,
            angle=0.0,
            distance=0.0,
            paint=LinearGradientPaint(stops=(
                GradientStop(0.0, (255, 0, 0), 0.5),
                GradientStop(1.0, (0, 0, 255), 0.5),
            )),
        )

        with patch.object(
            renderer, 'logical_unpadded_rect', return_value=rect
        ), patch.object(
            renderer, '_shadow_metrics', return_value=(0.0, 0.0, 2.0, 0.0)
        ):
            pixmap = renderer._shadow_pixmap(
                source_alpha, shadow, rect, 1.0, canonical_alpha=source_alpha
            )
        pixels = pixmap2ndarray(pixmap, keep_alpha=True)

        self.assertGreater(pixels[0, 2, 0], pixels[0, 2, 2])
        self.assertGreater(pixels[0, 3, 2], pixels[0, 3, 0])
        np.testing.assert_array_equal(
            pixels[..., 3],
            np.array([[0, 0, 64, 64, 0, 0]], dtype=np.uint8),
        )

    def test_fractional_exterior_offsets_keep_horizontal_raster_guard(self):
        for shadow_type in ('drop', 'long'):
            for direction in (-1, 1):
                with self.subTest(
                    shadow_type=shadow_type, direction=direction
                ):
                    item = self._item(TextEffectStack(effects=(
                        ShadowEffect(
                            shadow_type=shadow_type,
                            paint=SolidPaint((0, 0, 255)),
                            angle=0.0 if direction > 0 else 180.0,
                            distance=0.01,
                        ),
                    )))
                    item.setPlainText('\N{FULL BLOCK}')
                    item.layout.reLayoutEverything()
                    item.repaint_background()

                    alpha = pixmap2ndarray(
                        item.effect_renderer.background_pixmap,
                        keep_alpha=True,
                    )[..., 3]
                    self.assertGreater(np.count_nonzero(alpha), 0)
                    self.assertEqual(np.max(alpha[:, 0]), 0)
                    self.assertEqual(np.max(alpha[:, -1]), 0)

        inner = self._item(TextEffectStack(effects=(
            ShadowEffect(shadow_type='inner'),
        )))
        self.assertEqual(inner.padding(), 0.0)

    def test_hollow_has_no_blank_cache_and_preserves_stroke_coverage(self):
        hollow = self._item(TextEffectStack(effects=(HollowEffect(),)))
        self.assertIsNone(hollow.effect_renderer._effect_raster_state)
        self.assertEqual(np.count_nonzero(self._render(hollow)[..., 3]), 0)
        hollow_inner = self._item(TextEffectStack(effects=(
            HollowEffect(),
            ShadowEffect(shadow_type='inner', blur=0.2),
        )))
        self.assertIsNone(hollow_inner.effect_renderer._effect_raster_state)
        self.assertEqual(hollow_inner.padding(), 0.0)

        stroke = StrokeEffect(
            width=0.28, paint=SolidPaint((20, 60, 220))
        )
        normal = self._item(TextEffectStack(effects=(stroke,)))
        outlined = self._item(TextEffectStack(effects=(stroke, HollowEffect())))
        normal.setPlainText('\N{FULL BLOCK}')
        outlined.setPlainText('\N{FULL BLOCK}')
        normal_pixels = self._render(normal)
        hollow_pixels = self._render(outlined)
        normal_alpha = normal_pixels[..., 3]
        hollow_alpha = hollow_pixels[..., 3]

        self.assertGreater(np.count_nonzero(hollow_alpha), 0)
        normal_bounds = np.argwhere(normal_alpha > 0)
        hollow_bounds = np.argwhere(hollow_alpha > 0)
        self.assertEqual(
            (normal_bounds.min(0).tolist(), normal_bounds.max(0).tolist()),
            (hollow_bounds.min(0).tolist(), hollow_bounds.max(0).tolist()),
        )
        deep_interior = cv2.erode(
            (normal_alpha > 200).astype(np.uint8),
            np.ones((13, 13), dtype=np.uint8),
        ) > 0
        self.assertGreater(np.count_nonzero(deep_interior), 0)
        center = ((normal_bounds.min(0) + normal_bounds.max(0)) // 2)
        self.assertEqual(hollow_alpha[center[0], center[1]], 0)
        self.assertLess(
            np.count_nonzero(hollow_alpha[deep_interior] > 20),
            np.count_nonzero(deep_interior) * 0.25,
        )
        visible = hollow_alpha > 100
        self.assertTrue(np.any(
            (hollow_pixels[..., 2] > 150)
            & (hollow_pixels[..., 0] < 80)
            & visible
        ))
        self.assertFalse(np.any(
            (hollow_pixels[..., 0] > 150)
            & (hollow_pixels[..., 2] < 100)
            & visible
        ))

    def test_hollow_strokes_follow_each_rich_text_fragment_size(self):
        item = self._item(TextEffectStack(effects=(
            StrokeEffect(
                width=0.10,
                opacity=0.8,
                paint=SolidPaint((0, 0, 255)),
            ),
            StrokeEffect(
                width=0.22,
                paint=SolidPaint((0, 255, 0)),
            ),
            HollowEffect(),
        )))
        item.setPlainText(
            '\N{FULL BLOCK}  \N{FULL BLOCK}'
        )
        for position, point_size in ((0, 64), (3, 10)):
            cursor = QTextCursor(item.document())
            cursor.setPosition(position)
            cursor.setPosition(
                position + 1, QTextCursor.MoveMode.KeepAnchor
            )
            char_format = QTextCharFormat()
            char_format.setFontPointSize(point_size)
            cursor.mergeCharFormat(char_format)
        item.layout.reLayoutEverything()
        item.repaint_background()

        pixels = self._render(item)
        alpha = pixels[..., 3]
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            (alpha > 20).astype(np.uint8), connectivity=8
        )

        self.assertEqual(count, 3)
        for x, y, width, height, _area in stats[1:]:
            self.assertEqual(alpha[y + height // 2, x + width // 2], 0)
        visible = alpha > 20
        self.assertTrue(np.any((pixels[..., 2] > 150) & visible))
        self.assertTrue(np.any((pixels[..., 1] > 150) & visible))
        self.assertFalse(np.any(
            (pixels[..., 0] > 150)
            & (pixels[..., 1] < 100)
            & visible
        ))

    def test_hollow_knocks_foreground_from_exterior_but_keeps_shadow(self):
        item = self._item(TextEffectStack(effects=(
            ShadowEffect(
                shadow_type='drop',
                angle=0.0,
                distance=0.45,
            ),
            HollowEffect(),
        )))
        pixels = self._render(item)
        visible = pixels[..., 3] > 0

        self.assertGreater(np.count_nonzero(visible), 0)
        self.assertFalse(np.any(
            (pixels[..., 0] > 180)
            & (pixels[..., 1] < 80)
            & visible
        ))

    def test_hollow_selection_feedback_is_transient_native_and_nonlinear(self):
        item = self._item(TextEffectStack(effects=(HollowEffect(),)))
        scene = QGraphicsScene()
        view = QGraphicsView(scene)
        view.show()
        scene.addItem(item)
        item.startEdit()
        view.setFocus()
        item.setFocus()
        self.app.processEvents()
        cursor = item.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
        item.setTextCursor(cursor)

        feedback_pixels = self._render(item)
        self.assertGreater(np.count_nonzero(feedback_pixels[..., 3]), 0)
        highlighted_text = view.palette().color(
            QPalette.ColorRole.HighlightedText
        )
        highlighted_rgb = np.array([
            highlighted_text.red(),
            highlighted_text.green(),
            highlighted_text.blue(),
        ])
        hollow_highlighted_text = np.count_nonzero(
            np.all(
                feedback_pixels[..., :3] == highlighted_rgb,
                axis=2,
            )
            & (feedback_pixels[..., 3] > 0)
        )
        plain = self._item(TextEffectStack())
        plain_scene = QGraphicsScene()
        plain_view = QGraphicsView(plain_scene)
        plain_scene.addItem(plain)
        plain_view.show()
        plain.startEdit()
        plain_view.setFocus()
        plain.setFocus()
        self.app.processEvents()
        plain_cursor = plain.textCursor()
        plain_cursor.setPosition(0)
        plain_cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
        plain.setTextCursor(plain_cursor)
        plain_pixels = self._render(plain)
        plain_highlighted_text = np.count_nonzero(
            np.all(plain_pixels[..., :3] == highlighted_rgb, axis=2)
            & (plain_pixels[..., 3] > 0)
        )
        self.assertGreater(plain_highlighted_text, 0)
        self.assertEqual(hollow_highlighted_text, plain_highlighted_text)
        plain_view.close()
        clipped = QImage(
            160, 100, QImage.Format.Format_ARGB32_Premultiplied
        )
        clipped.fill(QColor(0, 0, 0, 0))
        clipped_painter = QPainter(clipped)
        renderer = item.effect_renderer
        with patch.object(
            renderer,
            '_new_effect_pixmap',
            wraps=renderer._new_effect_pixmap,
        ) as allocate:
            scene.render(
                clipped_painter,
                QRectF(0, 0, 160, 100),
                QRectF(0, 0, 80, 50),
            )
        clipped_painter.end()
        self.assertEqual(allocate.call_count, 0)
        self.assertGreater(
            np.count_nonzero(
                pixmap2ndarray(clipped, keep_alpha=True)[..., 3]
            ),
            0,
        )

        item.set_text_transform(TextTransformStack((SineTextTransform(),)))
        with patch.object(
            item.geometry_controller,
            'paint_deferred_cursor',
            wraps=item.geometry_controller.paint_deferred_cursor,
        ) as paint_cursor:
            self.assertGreater(
                np.count_nonzero(self._render(item)[..., 3]), 0
            )
        self.assertGreater(paint_cursor.call_count, 0)
        self.assertTrue(all(
            call.args[1] is not None
            for call in paint_cursor.call_args_list
        ))

        item.set_export_effect_render(True)
        try:
            self.assertEqual(np.count_nonzero(self._render(item)[..., 3]), 0)
        finally:
            item.set_export_effect_render(False)

    def test_hollow_interaction_defers_caret_and_hides_native_item_frame(self):
        item = self._item(TextEffectStack(effects=(
            ShadowEffect(
                shadow_type='drop',
                angle=31.0,
                distance=0.583,
                blur=0.2,
            ),
            HollowEffect(),
        )))
        self.assertGreater(item.padding(), 0.0)
        item.startEdit()
        renderer = item.effect_renderer
        option = QStyleOptionGraphicsItem()
        option.exposedRect = item.boundingRect()
        option.state = QStyle.StateFlag.State_Selected
        image = QImage(
            420, 260, QImage.Format.Format_ARGB32_Premultiplied
        )
        image.fill(QColor(0, 0, 0, 0))
        painter = QPainter(image)
        observed = []

        def base_paint(source_painter, source_option, _widget):
            observed.append((
                source_option.state,
                item.layout.defer_cursor_paint,
                source_painter.opacity(),
            ))
            item.layout.deferred_cursor_position = 3

        try:
            with patch.object(
                item.geometry_controller, 'paint_deferred_cursor'
            ) as paint_cursor:
                renderer.paint_item(painter, option, None, base_paint)
        finally:
            painter.end()
            item.endEdit()

        self.assertEqual(observed, [(
            QStyle.StateFlag.State_Selected,
            True,
            0.0,
        )])
        self.assertEqual(item.layout.deferred_cursor_position, 3)
        paint_cursor.assert_called_once()
        self.assertIsNone(paint_cursor.call_args.args[1])

    def test_vertical_hollow_selection_keeps_native_feedback(self):
        item = self._item(
            TextEffectStack(effects=(HollowEffect(),)),
            vertical=True,
        )
        scene = QGraphicsScene()
        view = QGraphicsView(scene)
        scene.addItem(item)
        view.show()
        item.startEdit()
        view.setFocus()
        item.setFocus()
        self.app.processEvents()
        cursor = item.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
        item.setTextCursor(cursor)

        pixels = self._render(item)
        selection_background = view.palette().color(
            QPalette.ColorRole.Highlight
        )
        selection_rgb = np.array([
            selection_background.red(),
            selection_background.green(),
            selection_background.blue(),
        ])
        self.assertGreater(
            np.count_nonzero(
                np.all(pixels[..., :3] == selection_rgb, axis=2)
                & (pixels[..., 3] > 0)
            ),
            0,
        )
        self.assertEqual(
            np.count_nonzero(
                (pixels[..., 0] > 180)
                & (pixels[..., 1] < 80)
                & (pixels[..., 2] < 80)
                & (pixels[..., 3] > 0)
            ),
            0,
        )
        view.close()

    def test_custom_glyph_editing_keeps_completed_effect_surface(self):
        gradient = TextFillEffect(
            paint=self._constant_gradient((0, 0, 255))
        )
        cases = (
            ('vertical-gradient', True, TextTransformStack(), (gradient,)),
            (
                'vertical-hollow',
                True,
                TextTransformStack(),
                (
                    StrokeEffect(width=0.2, position='outside'),
                    HollowEffect(),
                ),
            ),
            (
                'horizontal-glyph-slant',
                False,
                TextTransformStack(glyph_slant_angle=18.0),
                (gradient,),
            ),
        )
        for name, vertical, transform, effects in cases:
            with self.subTest(name=name):
                item = self._item(
                    TextEffectStack(effects=effects), vertical=vertical
                )
                item.set_text_transform(transform)
                scene = QGraphicsScene()
                view = QGraphicsView(scene)
                scene.addItem(item)
                view.show()
                view.setFocus()
                self.app.processEvents()
                settled = self._render(item)

                item.startEdit()
                view.setFocus()
                item.setFocus()
                self.app.processEvents()
                renderer = item.effect_renderer
                with patch.object(
                    item.geometry_controller, 'paint_deferred_cursor'
                ), patch.object(
                    renderer,
                    '_paint_live_layout',
                    wraps=renderer._paint_live_layout,
                ) as replay_layout:
                    editing = self._render(item)

                np.testing.assert_array_equal(editing, settled)
                replay_layout.assert_not_called()
                view.close()

    def test_feedback_context_does_not_restore_unspecified_foreground(self):
        item = self._item(TextEffectStack(effects=(HollowEffect(),)))
        cursor = QTextCursor(item.document())
        cursor.setPosition(0)
        cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
        selection = QAbstractTextDocumentLayout.Selection()
        selection.cursor = cursor
        selection.format = QTextCharFormat()
        selection.format.setBackground(QColor('#3f51b5'))
        context = QAbstractTextDocumentLayout.PaintContext()
        context.selections = [selection]

        feedback = item.effect_renderer._editing_feedback_context(context)

        selections = feedback.selections
        self.assertEqual(len(selections), 2)
        replay_format = selections[1].format
        self.assertEqual(replay_format.foreground().color().alpha(), 0)
        self.assertEqual(
            replay_format.background().color(), QColor('#3f51b5')
        )
        self.assertEqual(
            replay_format.textOutline().style(), Qt.PenStyle.NoPen
        )
        self.assertEqual(replay_format.underlineColor().alpha(), 0)

    def test_vertical_glyph_slant_selection_stays_above_gradient(self):
        item = self._item(
            TextEffectStack(effects=(TextFillEffect(
                paint=self._constant_gradient((0, 0, 255))
            ),)),
            vertical=True,
        )
        item.set_text_transform(TextTransformStack(glyph_slant_angle=15.0))
        scene = QGraphicsScene()
        view = QGraphicsView(scene)
        scene.addItem(item)
        view.show()
        item.startEdit()
        view.setFocus()
        item.setFocus()
        self.app.processEvents()
        cursor = item.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
        item.setTextCursor(cursor)

        pixels = self._render(item)
        selection = view.palette().color(QPalette.ColorRole.Highlight)
        selection_rgb = np.array([
            selection.red(), selection.green(), selection.blue()
        ])
        self.assertGreater(np.count_nonzero(
            np.all(pixels[..., :3] == selection_rgb, axis=2)
            & (pixels[..., 3] > 0)
        ), 0)
        self.assertEqual(np.count_nonzero(
            (pixels[..., 0] > 180)
            & (pixels[..., 1] < 80)
            & (pixels[..., 2] < 80)
            & (pixels[..., 3] > 0)
        ), 0)
        view.close()

    def test_vertical_gradient_keeps_transient_ime_preedit_visible(self):
        block = TextBlock([0, 0, 220, 260])
        block._bounding_rect = [0, 0, 220, 260]
        block.translation = '字'
        block.vertical = True
        block.fontformat.frgb = [240, 20, 20]
        block.fontformat.text_effects = TextEffectStack(effects=(
            TextFillEffect(
                paint=self._constant_gradient((0, 0, 255))
            ),
        ))
        item = TextBlkItem(block, 1)
        scene = QGraphicsScene()
        view = QGraphicsView(scene)
        scene.addItem(item)
        view.show()
        item.startEdit()
        view.setFocus()
        item.setFocus()
        self.app.processEvents()

        with patch.object(
            item.geometry_controller, 'paint_deferred_cursor'
        ):
            before = self._render(item)
            item.inputMethodEvent(QInputMethodEvent('かな', []))
            self.app.processEvents()
            after = self._render(item)

        before_red = np.count_nonzero(
            (before[..., 0] > 180)
            & (before[..., 1] < 80)
            & (before[..., 2] < 80)
            & (before[..., 3] > 0)
        )
        after_red = np.count_nonzero(
            (after[..., 0] > 180)
            & (after[..., 1] < 80)
            & (after[..., 2] < 80)
            & (after[..., 3] > 0)
        )
        self.assertEqual(before_red, 0)
        self.assertGreater(after_red, 0)
        self.assertGreater(np.count_nonzero(
            (after[..., 2] > 180) & (after[..., 3] > 0)
        ), 0)
        view.close()

    def test_deferred_cursor_is_visible_over_neutral_effect_surface(self):
        item = self._item(TextEffectStack(effects=(HollowEffect(),)))
        cursor_rect = QRectF(20, 20, 3, 18)
        image = QImage(
            80, 60, QImage.Format.Format_ARGB32_Premultiplied
        )
        background = QColor(10, 20, 30, 255)
        image.fill(background)
        item.layout.deferred_cursor_position = 0
        painter = QPainter(image)
        try:
            with patch.object(
                item.layout,
                'source_cursor_rect',
                return_value=cursor_rect,
            ):
                item.geometry_controller.paint_deferred_cursor(
                    painter, None, export_render=False
                )
        finally:
            painter.end()

        self.assertNotEqual(image.pixelColor(21, 25), background)
        self.assertEqual(image.pixelColor(5, 5), background)

    def test_effect_padding_does_not_expand_neutral_interaction_shape(self):
        item = self._item(TextEffectStack(effects=(
            ShadowEffect(
                shadow_type='drop',
                angle=31.0,
                distance=0.583,
                blur=0.2,
            ),
            HollowEffect(),
        )))
        source_rect = item.geometry_controller.source_rect()
        logical_rect = item.logical_unpadded_rect()
        padded_corner = QPointF(
            source_rect.left() + 1.0,
            source_rect.bottom() - 1.0,
        )

        self.assertGreater(item.padding(), 0.0)
        self.assertTrue(item.boundingRect().contains(padded_corner))
        self.assertFalse(logical_rect.contains(padded_corner))
        self.assertFalse(item.shape().contains(padded_corner))
        self.assertFalse(item.contains(padded_corner))
        scene = QGraphicsScene()
        scene.addItem(item)
        self.assertNotIn(
            item,
            scene.items(item.mapToScene(padded_corner)),
        )
        self.assertIn(
            item,
            scene.items(item.mapToScene(logical_rect.center())),
        )

    def test_inner_failure_falls_back_to_base_and_export_remains_strict(self):
        item = self._item(TextEffectStack())
        renderer = item.effect_renderer
        inner = TextEffectStack(effects=(ShadowEffect(
            shadow_type='inner', blur=0.2
        ),))
        failure = EffectRasterAllocationError('mock typed effect failure')

        with patch.object(
            renderer, '_render_effect_surface', side_effect=failure
        ):
            item.set_text_effects(inner)
            pixels = self._render(item)
        self.assertGreater(np.count_nonzero(pixels[..., 3]), 0)

        item.set_export_effect_render(True)
        try:
            with patch.object(
                renderer, '_render_effect_surface', side_effect=failure
            ):
                self._render(item)
            self.assertIsInstance(item.export_effect_error, Exception)
        finally:
            item.set_export_effect_render(False)

    def test_generated_stroke_failure_never_uses_center_vector_fallback(self):
        failure = EffectRasterAllocationError('mock positioned Stroke failure')
        cases = (
            ('inside', SolidPaint((0, 0, 255))),
            ('outside', SolidPaint((0, 0, 255))),
            ('center', LinearGradientPaint()),
        )
        for position, paint in cases:
            with self.subTest(position=position, paint=paint.paint_type):
                item = self._item(TextEffectStack())
                renderer = item.effect_renderer
                stack = TextEffectStack(effects=(StrokeEffect(
                    width=0.24,
                    position=position,
                    paint=paint,
                ),))

                with patch.object(
                    renderer, '_render_effect_surface', side_effect=failure
                ):
                    item.set_text_effects(stack)
                    pixels = self._render(item)
                self.assertGreater(np.count_nonzero(pixels[..., 3]), 0)
                self.assertFalse(renderer.direct_stroke)

                item.set_export_effect_render(True)
                try:
                    with patch.object(
                        renderer,
                        '_render_effect_surface',
                        side_effect=failure,
                    ):
                        self._render(item)
                    self.assertIsInstance(
                        item.export_effect_error,
                        EffectRasterAllocationError,
                    )
                    self.assertFalse(renderer.direct_stroke)
                finally:
                    item.set_export_effect_render(False)

    def test_effect_variants_rerender_preview_at_persistent_quality(self):
        cases = (
            (
                TextEffectStack(effects=(ShadowEffect(blur=0.08),)),
                TextEffectStack(effects=(ShadowEffect(
                    angle=341.565, distance=0.316, blur=0.12
                ),)),
            ),
            (
                TextEffectStack(effects=(StrokeEffect(
                    width=0.12, paint=LinearGradientPaint()
                ),)),
                TextEffectStack(effects=(StrokeEffect(
                    width=0.18,
                    paint=LinearGradientPaint(angle=90.0, scale=1.5),
                ),)),
            ),
            (
                TextEffectStack(effects=(TextFillEffect(),)),
                TextEffectStack(effects=(TextFillEffect(
                    paint=LinearGradientPaint(angle=90.0, scale=1.5),
                ),)),
            ),
            (
                TextEffectStack(effects=(GlowEffect(size=0.08),)),
                TextEffectStack(effects=(GlowEffect(
                    paint=LinearGradientPaint(angle=60.0),
                    size=0.16,
                    spread=0.04,
                ),)),
            ),
        )
        for before, after in cases:
            with self.subTest(effect=after.effects[0].effect_type):
                item = self._item(before)
                renderer = item.effect_renderer
                renderer.set_faster_preview(True)
                with patch.object(
                    renderer,
                    '_render_effect_surface',
                    wraps=renderer._render_effect_surface,
                ) as render:
                    item.set_text_effects(after, preview=True)
                    scratch = renderer._preview_effect_raster_state
                    self.assertEqual(render.call_count, 1)
                    self.assertEqual(
                        scratch.background_pixmap_scale, 0.5
                    )
                    item.set_text_effects(after)
                    renderer.repaint_background()
                    self.assertEqual(render.call_count, 2)
                    self.assertIsNot(
                        renderer._effect_raster_state, scratch
                    )

    def test_paint_previews_reuse_canonical_source_and_match_cold_output(self):
        stroke = StrokeEffect(
            width=0.18,
            position='inside',
            paint=LinearGradientPaint(),
        )
        text_fill = TextFillEffect()
        before = TextEffectStack(effects=(stroke, text_fill))
        previews = tuple(
            TextEffectStack(effects=(
                replace(
                    stroke,
                    opacity=opacity,
                    paint=(
                        SolidPaint(first)
                        if angle == 75.0
                        else LinearGradientPaint(
                            stops=(
                                GradientStop(0.0, first, 0.4),
                                GradientStop(1.0, second, 0.9),
                            ),
                            angle=angle,
                        )
                    ),
                ),
                replace(
                    text_fill,
                    paint=LinearGradientPaint(
                        stops=(
                            GradientStop(0.0, second, 0.7 * opacity),
                            GradientStop(1.0, first, opacity),
                        ),
                        angle=angle + 45.0,
                    ),
                ),
            ))
            for angle, opacity, first, second in (
                (15.0, 0.4, (220, 30, 20), (20, 60, 220)),
                (75.0, 0.7, (30, 200, 80), (180, 40, 160)),
                (135.0, 0.501, (240, 180, 20), (20, 160, 220)),
            )
        )
        item = self._item(before)
        renderer = item.effect_renderer
        renderer._effect_raster_state.effect_source_cache.clear()
        committed_coverage_keys = tuple(
            renderer._effect_raster_state.positioned_stroke_coverage_cache
        )
        self.assertTrue(committed_coverage_keys)

        with patch.object(
            renderer,
            '_capture_effect_source',
            wraps=renderer._capture_effect_source,
        ) as capture:
            with patch.object(
                renderer,
                '_pixmap_alpha',
                wraps=renderer._pixmap_alpha,
            ) as alpha:
                with patch.object(
                    renderer,
                    '_paint_cloned_document_stroke',
                    wraps=renderer._paint_cloned_document_stroke,
                ) as native_outline:
                    for preview in previews:
                        item.set_text_effects(preview, preview=True)
                        renderer.repaint_background()

        self.assertEqual(capture.call_count, 1)
        self.assertEqual(alpha.call_count, 1)
        self.assertEqual(native_outline.call_count, 0)
        scratch = renderer._preview_effect_raster_state
        self.assertEqual(len(scratch.effect_source_cache), 1)
        scratch_coverage_keys = tuple(
            scratch.positioned_stroke_coverage_cache
        )
        self.assertLessEqual(len(scratch_coverage_keys), 2)
        self.assertTrue(
            set(scratch_coverage_keys).intersection(
                committed_coverage_keys
            )
        )
        hot = pixmap2ndarray(scratch.background_pixmap, keep_alpha=True)

        cold = self._item(before)
        cold_state = cold.effect_renderer._effect_raster_state
        cold_state.effect_source_cache.clear()
        cold_state.positioned_stroke_coverage_cache.clear()
        cold.set_text_effects(previews[-1], preview=True)
        cold.effect_renderer.repaint_background()
        cold_pixels = pixmap2ndarray(
            cold.effect_renderer.background_pixmap, keep_alpha=True
        )
        np.testing.assert_array_equal(hot, cold_pixels)

    def test_effect_source_cache_key_is_bounded_and_lifecycle_owned(self):
        stack = TextEffectStack(effects=(StrokeEffect(
            width=0.18,
            position='inside',
            paint=LinearGradientPaint(),
        ),))
        item = self._item(stack)
        renderer = item.effect_renderer
        state = renderer._effect_raster_state
        state.effect_source_cache.clear()
        bounds = renderer.boundingRect()

        with patch.object(
            renderer,
            '_capture_effect_source',
            wraps=renderer._capture_effect_source,
        ) as capture:
            renderer._cached_effect_source(
                bounds, 0.5, needs_alpha=True
            )
            renderer._cached_effect_source(
                bounds, 0.5, needs_alpha=True
            )
            self.assertEqual(capture.call_count, 1)

            renderer._cached_effect_source(
                bounds, 1.0, needs_alpha=True
            )
            self.assertEqual(capture.call_count, 2)
            renderer._cached_effect_source(
                bounds.adjusted(0.0, 0.0, 1.0, 0.0),
                0.5,
                needs_alpha=True,
            )
            self.assertEqual(capture.call_count, 3)
            self.assertEqual(len(state.effect_source_cache), 2)

            item.repaint_on_changed = False
            item.setPlainText('Changed canonical source')
            changed_bounds = renderer.boundingRect()
            renderer._cached_effect_source(
                changed_bounds, 0.5, needs_alpha=True
            )
            self.assertEqual(capture.call_count, 4)
            self.assertLessEqual(len(state.effect_source_cache), 2)

            geometry_rect = QRectF(*item.blk.bounding_rect())
            geometry_rect.setWidth(geometry_rect.width() + 24.0)
            item.setRect(geometry_rect, repaint=False)
            changed_bounds = renderer.boundingRect()
            renderer._cached_effect_source(
                changed_bounds, 0.5, needs_alpha=True
            )
            self.assertEqual(capture.call_count, 5)
            self.assertLessEqual(len(state.effect_source_cache), 2)

        committed_keys = tuple(state.effect_source_cache)
        renderer.set_export_effect_render(True)
        try:
            exported = renderer._export_effect_raster_state
            self.assertEqual(exported.effect_source_cache, {})
            renderer._cached_effect_source(
                changed_bounds, 0.5, needs_alpha=True
            )
            self.assertEqual(len(exported.effect_source_cache), 1)
            self.assertEqual(tuple(state.effect_source_cache), committed_keys)
        finally:
            renderer.set_export_effect_render(False)

        item.startReshape()
        self.assertEqual(state.effect_source_cache, {})
        item.endReshape()
        renderer.release_caches()
        self.assertIsNone(renderer._effect_raster_state)
        self.assertIsNone(renderer._preview_effect_raster_state)
        self.assertIsNone(renderer._export_effect_raster_state)

    def test_pixel_sized_strokes_ignore_the_block_default(self) -> None:
        stroke = replace(self._white_stroke, width=0.25)
        rich_text = (
            '<span style="font-size:48px">A</span>'
            '<span style="font-size:12px">B</span>'
        )
        for vertical in (False, True):
            reference = None
            for default in (16, 32):
                with self.subTest(vertical=vertical, default=default):
                    item = TextBlkItem(TextBlock(
                        [0, 0, 320, 180], _bounding_rect=[0, 0, 320, 180],
                        translation='AB', rich_text=rich_text, text_layout_version=1,
                        fontformat=FontFormat(
                            font_size=default, vertical=vertical,
                            text_effects=TextEffectStack(effects=(stroke,)),
                        ),
                    ), 0)
                    self.addCleanup(item.deleteLater)
                    # Live outlines and the cloned surface must use each run's
                    # own size. Only the largest run determines effect padding.
                    selections = item.effect_renderer._stroke_paint_context().selections
                    widths = [sel.format.textOutline().widthF() for sel in selections]
                    self.assertEqual(widths, [12.0, 3.0])
                    self.assertEqual(item.layout.max_font_size(to_px=True), 48.0)
                    pixels = self._render(item)
                    self.assertTrue(pixels[..., 3].any())
                    if reference is None:
                        reference = pixels
                    else:
                        np.testing.assert_array_equal(pixels, reference)

    def test_cloned_outline_respects_inherited_font_size(self) -> None:
        item = self._black_text('ABC')
        item.set_text_effects(TextEffectStack(effects=(self._white_stroke,)))
        cursor = item.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.setCharFormat(QTextCharFormat())
        inherited = cursor.charFormat()
        self.assertEqual(inherited.fontPointSize(), 0)
        before = self._render(item)
        inherited.setFontPointSize(inherited.font().pointSizeF())
        cursor.setCharFormat(inherited)
        np.testing.assert_array_equal(self._render(item), before)

    def test_edit_outlines_reuse_matching_stroke_widths(self) -> None:
        strokes = tuple(replace(self._white_stroke, width=w) for w in (0.18, 0.4, 0.6))
        item = self._item(TextEffectStack(effects=strokes))
        self.addCleanup(item.deleteLater)
        item.startEdit()
        renderer = item.effect_renderer
        renderer._raster_state().positioned_stroke_coverage_cache.clear()
        bounds = item.boundingRect()

        def cover(stroke: StrokeEffect) -> np.ndarray:
            return renderer._positioned_stroke_coverage(bounds, 1.0, stroke, None)

        thin, thick = map(cover, strokes[:2])
        self.assertLess(thin.sum(), thick.sum())
        # A third width must not evict both working masks in turn.
        self.assertGreater(cover(strokes[2]).sum(), thick.sum())
        # A fresh layout generation misses the full cache key. When paths
        # haven't moved, each width should still reuse its own immutable mask.
        item.layout.reLayoutEverything()
        self.assertIs(cover(strokes[0]), thin)
        self.assertIs(cover(strokes[1]), thick)
        item.endEdit(keep_focus=False)

    def test_outline_fallback_shapes_once(self) -> None:
        for text, width, limit in (
            ('i' * 150, 3600, native_paint._MAX_CACHED_PATH_ELEMENTS),
            ('Short outline', 360, 1),
        ):
            with self.subTest(width=width):
                item = self._black_text(text)
                item.setRect([0, 0, width, 150])
                item.set_text_effects(TextEffectStack(effects=(self._white_stroke,)))
                renderer = item.effect_renderer
                bounds = item.boundingRect()

                def coverage() -> np.ndarray:
                    renderer._raster_state().positioned_stroke_coverage_cache.clear()
                    return renderer._positioned_stroke_coverage(
                        bounds, 1.0, self._white_stroke, None,
                    )

                reference = coverage()
                self.assertTrue(reference.any())
                item.startEdit()
                # Exercise both the long-line rasterizer and an outline
                # that exceeds the path budget only after shaping.
                with patch.object(
                    native_paint, '_MAX_CACHED_PATH_ELEMENTS', limit,
                ), patch.object(
                    renderer, '_clone_outline_document', wraps=renderer._clone_outline_document,
                ) as clone:
                    np.testing.assert_array_equal(coverage(), reference)
                    self.assertEqual(clone.call_count, 1)
                item.endEdit(keep_focus=False)

    def test_positioned_stroke_coverage_cache_misses_and_lifecycle(self):
        stroke = StrokeEffect(
            width=0.18,
            position='inside',
            paint=LinearGradientPaint(),
        )
        item = self._item(TextEffectStack(effects=(stroke,)))
        renderer = item.effect_renderer
        state = renderer._effect_raster_state
        state.positioned_stroke_coverage_cache.clear()

        def coverage(
            current: StrokeEffect,
            rect: QRectF,
            scale: float,
        ) -> np.ndarray:
            _source, alpha = renderer._cached_effect_source(
                rect,
                scale,
                needs_alpha=current.position != 'center',
            )
            return renderer._positioned_stroke_coverage(
                rect, scale, current, alpha
            )

        bounds = renderer.boundingRect()
        with patch.object(
            renderer,
            '_paint_cloned_document_stroke',
            wraps=renderer._paint_cloned_document_stroke,
        ) as native_outline:
            first = coverage(stroke, bounds, 0.5)
            self.assertIs(first, coverage(
                replace(
                    stroke,
                    opacity=0.37,
                    paint=SolidPaint((20, 80, 220)),
                ),
                bounds,
                0.5,
            ))
            self.assertEqual(native_outline.call_count, 1)
            self.assertFalse(first.flags.writeable)
            with self.assertRaises(ValueError):
                first[0, 0] = 255

            coverage(replace(stroke, width=0.24), bounds, 0.5)
            self.assertEqual(native_outline.call_count, 2)
            coverage(replace(stroke, position='outside'), bounds, 0.5)
            self.assertEqual(native_outline.call_count, 3)
            coverage(stroke, bounds, 1.0)
            self.assertEqual(native_outline.call_count, 4)
            adjusted = bounds.adjusted(0.0, 0.0, 1.0, 0.0)
            coverage(stroke, adjusted, 0.5)
            self.assertEqual(native_outline.call_count, 5)
            self.assertEqual(
                len(state.positioned_stroke_coverage_cache), 2
            )

            item.repaint_on_changed = False
            item.setPlainText('Changed positioned Stroke source')
            changed_bounds = renderer.boundingRect()
            coverage(stroke, changed_bounds, 0.5)
            self.assertEqual(native_outline.call_count, 6)
            self.assertLessEqual(
                len(state.positioned_stroke_coverage_cache), 2
            )

            committed_keys = tuple(
                state.positioned_stroke_coverage_cache
            )
            renderer.set_export_effect_render(True)
            try:
                exported = renderer._export_effect_raster_state
                self.assertEqual(
                    exported.positioned_stroke_coverage_cache, {}
                )
                coverage(stroke, changed_bounds, 0.5)
                self.assertEqual(native_outline.call_count, 7)
                self.assertEqual(
                    len(exported.positioned_stroke_coverage_cache), 1
                )
                self.assertEqual(
                    tuple(state.positioned_stroke_coverage_cache),
                    committed_keys,
                )
            finally:
                renderer.set_export_effect_render(False)

        item.startReshape()
        self.assertEqual(state.positioned_stroke_coverage_cache, {})
        item.endReshape()
        renderer.release_caches()
        self.assertIsNone(renderer._effect_raster_state)
        self.assertIsNone(renderer._preview_effect_raster_state)
        self.assertIsNone(renderer._export_effect_raster_state)

    def test_cached_coverage_handles_compound_hollow_output(self):
        stroke = StrokeEffect(
            width=0.18,
            position='outside',
            opacity=0.501,
            paint=LinearGradientPaint(angle=37.0),
        )
        item = self._item(TextEffectStack(effects=(
            ShadowEffect(blur=0.08),
            GlowEffect(size=0.07),
            stroke,
            HollowEffect(),
        )))
        renderer = item.effect_renderer
        renderer._effect_raster_state.positioned_stroke_coverage_cache.clear()
        bounds = renderer.boundingRect()
        with patch.object(
            renderer,
            '_paint_cloned_document_stroke',
            wraps=renderer._paint_cloned_document_stroke,
        ) as native_outline:
            cold = renderer._render_pre_mask_effect_surface(bounds, 1.0)
            hot = renderer._render_pre_mask_effect_surface(bounds, 1.0)
        self.assertEqual(native_outline.call_count, 1)
        np.testing.assert_array_equal(
            pixmap2ndarray(cold, keep_alpha=True),
            pixmap2ndarray(hot, keep_alpha=True),
        )

    def test_positioned_stroke_band_is_reused_within_one_composite(self):
        generated_strokes = (
            StrokeEffect(width=0.18, position='outside'),
            StrokeEffect(width=0.18, position='center'),
            StrokeEffect(
                width=0.18,
                position='center',
                paint=LinearGradientPaint(angle=35.0),
            ),
            StrokeEffect(width=0.18, position='inside'),
        )
        exterior_effects = (
            ShadowEffect(blur=0.08),
            GlowEffect(size=0.08),
        )
        for exterior in exterior_effects:
            for stroke in generated_strokes:
                for hollow in (False, True):
                    with self.subTest(
                        exterior=exterior.effect_type,
                        position=stroke.position,
                        hollow=hollow,
                    ):
                        effects = [exterior, stroke]
                        if hollow:
                            effects.append(HollowEffect(enabled=True))
                        item = self._item(TextEffectStack(
                            effects=tuple(effects)
                        ))
                        renderer = item.effect_renderer
                        with patch.object(
                            renderer,
                            '_positioned_stroke_band',
                            wraps=renderer._positioned_stroke_band,
                        ) as band:
                            renderer._render_pre_mask_effect_surface(
                                renderer.boundingRect(), 1.0
                            )
                        self.assertEqual(band.call_count, 1)

        item = self._item(TextEffectStack(effects=(
            ShadowEffect(blur=0.08),
            StrokeEffect(width=0.18, position='center'),
        )))
        renderer = item.effect_renderer
        with patch.object(
            renderer,
            '_positioned_stroke_band',
            wraps=renderer._positioned_stroke_band,
        ) as band:
            with patch.object(
                renderer,
                '_positioned_stroke_coverage',
                wraps=renderer._positioned_stroke_coverage,
            ) as coverage:
                renderer._render_pre_mask_effect_surface(
                    renderer.boundingRect(), 1.0
                )
        self.assertEqual(band.call_count, 1)
        self.assertEqual(coverage.call_count, 1)

    def test_glow_allocation_fallback_and_strict_export(self):
        stack = TextEffectStack(effects=(GlowEffect(size=0.2),))
        interactive = self._item(TextEffectStack())
        with patch(
            'ballontranslator.ui.text_engine.effects.renderer.'
            'render_glow_alpha',
            side_effect=BufferError('Glow bridge failure'),
        ):
            interactive.set_text_effects(stack)
            pixels = self._render(interactive)
        self.assertGreater(np.count_nonzero(pixels[..., 3]), 0)

        exported = self._item(stack)
        exported.set_export_effect_render(True)
        try:
            with patch(
                'ballontranslator.ui.text_engine.effects.renderer.'
                'render_glow_alpha',
                side_effect=BufferError('strict Glow bridge failure'),
            ):
                self._render(exported)
            self.assertIsInstance(
                exported.export_effect_error, EffectRasterAllocationError
            )
        finally:
            exported.set_export_effect_render(False)

    def test_text_fill_allocation_fallback_and_strict_export(self):
        stack = TextEffectStack(effects=(TextFillEffect(),))
        item = self._item(stack)
        with patch(
            'ballontranslator.ui.text_engine.effects.renderer.'
            'colorize_effect_paint_rgba',
            side_effect=BufferError('Text Fill bridge failure'),
        ):
            interactive = self._render(item)
        self.assertGreater(np.count_nonzero(interactive[..., 3]), 0)

        exported = self._item(stack)
        exported.set_export_effect_render(True)
        try:
            with patch(
                'ballontranslator.ui.text_engine.effects.renderer.'
                'colorize_effect_paint_rgba',
                side_effect=BufferError('strict Text Fill bridge failure'),
            ):
                self._render(exported)
            self.assertIsInstance(
                exported.export_effect_error, EffectRasterAllocationError
            )
        finally:
            exported.set_export_effect_render(False)

    def test_texture_fill_uses_project_asset_and_missing_export_is_strict(self):
        with tempfile.TemporaryDirectory() as directory:
            source_path = os.path.join(directory, 'blue.png')
            Image.fromarray(np.full(
                (2, 2, 4), (20, 60, 230, 255), dtype=np.uint8
            ), 'RGBA').save(source_path)
            project = ProjImgTrans()
            project.directory = directory
            asset = project.import_raster_asset(source_path)
            stack = TextEffectStack(effects=(TextFillEffect(
                paint=TexturePaint(asset, mapping='tile', scale=1.5)
            ),))

            for vertical, transformed in (
                (False, False), (True, False), (False, True)
            ):
                with self.subTest(vertical=vertical, transformed=transformed):
                    item = self._item(stack, vertical=vertical)
                    if transformed:
                        item.set_text_transform(
                            TextTransformStack((SineTextTransform(),))
                        )
                    scene = QGraphicsScene()
                    scene.imgtrans_proj = project
                    scene.addItem(item)
                    item.effect_renderer.project_assets_changed()
                    pixels = self._render(item)
                    visible = pixels[..., 3] > 160
                    self.assertTrue(np.any(visible))
                    self.assertGreater(
                        np.mean(pixels[..., 2][visible]),
                        np.mean(pixels[..., 0][visible]),
                    )

            missing = RasterAssetRef(
                'assets/' + 'b' * 64 + '.png', 'missing.png'
            )
            item = self._item(TextEffectStack(effects=(TextFillEffect(
                paint=TexturePaint(missing)
            ),)))
            scene = QGraphicsScene()
            scene.imgtrans_proj = project
            scene.addItem(item)
            item.effect_renderer.project_assets_changed()
            interactive = self._render(item)
            visible = interactive[..., 3] > 160
            self.assertTrue(np.any(visible))
            self.assertGreater(
                np.mean(interactive[..., 0][visible]),
                np.mean(interactive[..., 2][visible]),
            )

            item.set_export_effect_render(True)
            try:
                self._render(item)
                self.assertIsInstance(
                    item.export_effect_error, EffectRasterAllocationError
                )
            finally:
                item.set_export_effect_render(False)

    def test_cached_texture_strict_export_rechecks_deleted_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as directory:
            source_path = os.path.join(directory, 'blue.png')
            Image.fromarray(np.full(
                (3, 4, 4), (20, 60, 230, 255), dtype=np.uint8
            ), 'RGBA').save(source_path)
            project = ProjImgTrans()
            project.directory = directory
            asset = project.import_raster_asset(source_path)
            item = self._item(TextEffectStack(effects=(TextFillEffect(
                paint=TexturePaint(asset)
            ),)))
            scene = QGraphicsScene()
            scene.imgtrans_proj = project
            scene.addItem(item)
            item.effect_renderer.project_assets_changed()

            self._render(item)
            installed_path = project.resolve_raster_asset(asset)
            os.unlink(installed_path)
            item.effect_renderer.project_assets_changed()
            bypassed = self._render(item)
            visible = bypassed[..., 3] > 160
            self.assertGreater(
                np.mean(bypassed[..., 0][visible]),
                np.mean(bypassed[..., 2][visible]),
            )
            item.set_export_effect_render(True)
            try:
                self._render(item)
                self.assertIsInstance(
                    item.export_effect_error, EffectRasterAllocationError
                )
            finally:
                item.set_export_effect_render(False)

            restored = project.import_raster_asset(source_path)
            self.assertEqual(restored, asset)
            item.effect_renderer.project_assets_changed()
            self._render(item)
            with open(project.resolve_raster_asset(asset), 'wb') as installed:
                installed.write(b'corrupt')
            item.set_export_effect_render(True)
            try:
                self._render(item)
                self.assertIsInstance(
                    item.export_effect_error, EffectRasterAllocationError
                )
            finally:
                item.set_export_effect_render(False)

    def test_missing_texture_recovers_after_restore_and_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            source_path = os.path.join(directory, 'recover.png')
            Image.fromarray(np.full(
                (3, 4, 4), (20, 190, 230, 255), dtype=np.uint8
            ), 'RGBA').save(source_path)
            with open(source_path, 'rb') as source:
                digest = hashlib.sha256(source.read()).hexdigest()
            asset = RasterAssetRef(
                f'assets/{digest}.png', 'recover.png'
            )
            project = ProjImgTrans()
            project.directory = directory
            item = self._item(TextEffectStack(effects=(TextFillEffect(
                paint=TexturePaint(asset)
            ),)))
            scene = QGraphicsScene()
            scene.imgtrans_proj = project
            scene.addItem(item)
            item.effect_renderer.project_assets_changed()

            missing = self._render(item)
            visible = missing[..., 3] > 160
            self.assertGreater(
                np.mean(missing[..., 0][visible]),
                np.mean(missing[..., 2][visible]),
            )

            os.makedirs(project.assets_dir())
            shutil.copyfile(
                source_path,
                os.path.join(project.assets_dir(), f'{digest}.png'),
            )
            item.effect_renderer.project_assets_changed()
            recovered = self._render(item)
            visible = recovered[..., 3] > 160
            self.assertGreater(
                np.mean(recovered[..., 2][visible]),
                np.mean(recovered[..., 0][visible]),
            )

    def test_forced_tiles_match_full_texture_surface_and_reuse_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            source_path = os.path.join(directory, 'pattern.png')
            pattern = np.array(
                [
                    [[230, 20, 40, 255], [20, 200, 60, 255]],
                    [[40, 60, 230, 255], [210, 190, 20, 255]],
                ],
                dtype=np.uint8,
            )
            Image.fromarray(pattern, 'RGBA').save(source_path)
            project = ProjImgTrans()
            project.directory = directory
            asset = project.import_raster_asset(source_path)
            stack = TextEffectStack(effects=(TextFillEffect(
                paint=TexturePaint(asset, mapping='tile', scale=1.5)
            ),))
            item = self._item(stack)
            scene = QGraphicsScene()
            scene.imgtrans_proj = project
            scene.addItem(item)
            renderer = item.effect_renderer
            renderer.project_assets_changed()
            bounds = renderer.boundingRect()

            project._raster_asset_cache.clear()
            renderer.release_caches()
            with patch.object(
                project,
                '_decode_raster_asset_snapshot',
                wraps=project._decode_raster_asset_snapshot,
            ) as decode, patch.object(
                renderer,
                '_capture_effect_source',
                wraps=renderer._capture_effect_source,
            ) as capture:
                full = renderer._render_effect_surface(bounds, 1.0)
                changed = replace(
                    stack.effects[0].paint, mapping='crop', scale=0.75
                )
                item.set_text_effects(TextEffectStack(effects=(
                    replace(stack.effects[0], paint=changed),
                )))
                renderer._render_effect_surface(bounds, 1.0)
            self.assertEqual(decode.call_count, 1)
            self.assertEqual(capture.call_count, 1)

            item.set_text_effects(stack)
            renderer.tile_cache.clear()
            full = renderer._render_effect_surface(bounds, 1.0)
            tiled = renderer._new_effect_pixmap(1.0, bounds)
            painter = QPainter(tiled)
            painter.translate(-bounds.topLeft())
            renderer.tile_cache.clear()
            try:
                renderer._draw_tiled_effects(
                    painter,
                    EffectRasterPlan('tiles', 1.0, 0, 0, 64),
                    bounds,
                )
            finally:
                painter.end()
            np.testing.assert_array_equal(
                pixmap2ndarray(full, keep_alpha=True),
                pixmap2ndarray(tiled, keep_alpha=True),
            )

    def test_forced_tiles_match_full_typed_effect_surface(self):
        stacks = (
            TextEffectStack(effects=(
                TextFillEffect(
                    opacity=0.7,
                    blend_mode='linear_burn',
                    paint=LinearGradientPaint(
                        stops=(
                            GradientStop(0.0, (220, 180, 40), 0.6),
                            GradientStop(1.0, (40, 200, 180), 0.9),
                        ),
                        angle=149.0,
                        scale=1.2,
                    ),
                ),
                ShadowEffect(
                    blend_mode='darker_color',
                    angle=34.0,
                    distance=0.216,
                    blur=0.08,
                    spread=0.04,
                    paint=LinearGradientPaint(angle=41.0),
                ),
                GlowEffect(
                    blend_mode='linear_dodge',
                    paint=LinearGradientPaint(angle=17.0),
                    size=0.08,
                    spread=0.03,
                ),
                StrokeEffect(
                    width=0.12,
                    position='outside',
                    blend_mode='lighter_color',
                    paint=LinearGradientPaint(
                        stops=(
                            GradientStop(0.0, (255, 0, 0), 0.25),
                            GradientStop(0.5, (0, 255, 0), 0.75),
                            GradientStop(1.0, (0, 0, 255), 1.0),
                        ),
                        angle=37.0,
                        scale=1.4,
                    ),
                ),
                ShadowEffect(
                    blend_mode='multiply',
                    shadow_type='inner',
                    angle=26.565,
                    distance=0.089,
                    blur=0.06,
                    spread=0.02,
                    paint=LinearGradientPaint(angle=203.0),
                ),
                GlowEffect(
                    blend_mode='screen',
                    glow_type='inner',
                    paint=LinearGradientPaint(angle=113.0),
                    size=0.06,
                    spread=0.02,
                ),
                TextFillEffect(
                    blend_mode='color_dodge',
                    paint=LinearGradientPaint(
                        stops=(
                            GradientStop(0.0, (40, 80, 220), 0.4),
                            GradientStop(1.0, (220, 40, 80), 1.0),
                        ),
                        angle=71.0,
                        scale=0.9,
                    ),
                ),
            )),
            TextEffectStack(effects=(
                ShadowEffect(
                    shadow_type='long',
                    angle=36.0,
                    distance=0.372,
                    paint=LinearGradientPaint(angle=127.0),
                ),
                GlowEffect(size=0.08, spread=0.03),
                StrokeEffect(width=0.12, position='inside'),
                HollowEffect(),
            )),
        )
        for stack in stacks:
            for scale in (1.0, 2.0):
                with self.subTest(stack=stack, scale=scale):
                    item = self._item(stack)
                    renderer = item.effect_renderer
                    bounds = renderer.boundingRect()
                    full = renderer._render_effect_surface(bounds, scale)
                    tiled = renderer._new_effect_pixmap(scale, bounds)
                    painter = QPainter(tiled)
                    painter.translate(-bounds.topLeft())
                    renderer.tile_cache.clear()
                    try:
                        with patch.object(
                            renderer,
                            '_render_effect_surface',
                            wraps=renderer._render_effect_surface,
                        ) as render_tile:
                            renderer._draw_tiled_effects(
                                painter,
                                EffectRasterPlan(
                                    'tiles', scale, 0, 0, 64
                                ),
                                bounds,
                            )
                        self.assertGreater(render_tile.call_count, 1)
                    finally:
                        painter.end()

                    np.testing.assert_array_equal(
                        pixmap2ndarray(full, keep_alpha=True),
                        pixmap2ndarray(tiled, keep_alpha=True),
                    )

    def test_two_filter_cumulative_halos_match_full_at_absolute_origins(self):
        stack = TextEffectStack(effects=(
            FilterEffect('builtin:grain', params={
                'amount': 0.55, 'size': 3.4, 'seed': 17,
            }),
            GlowEffect(size=0.08, spread=0.03),
            FilterEffect('builtin:gaussian_blur', params={'radius': 2.7}),
        ))
        item = self._item(stack)
        renderer = item.effect_renderer
        bounds = renderer.boundingRect()
        logical = renderer.logical_unpadded_rect()
        self.assertLess(bounds.left() - logical.left(), 0.0)
        self.assertLess(bounds.top() - logical.top(), 0.0)

        for scale in (1.0, 2.0):
            with self.subTest(scale=scale):
                renderer.release_caches()
                full = renderer._render_effect_surface(bounds, scale)
                tiled = renderer._new_effect_pixmap(scale, bounds)
                painter = QPainter(tiled)
                painter.translate(-bounds.topLeft())
                try:
                    renderer._draw_tiled_effects(
                        painter,
                        EffectRasterPlan('tiles', scale, 0, 0, 96),
                        bounds,
                    )
                finally:
                    painter.end()
                np.testing.assert_array_equal(
                    pixmap2ndarray(full, keep_alpha=True),
                    pixmap2ndarray(tiled, keep_alpha=True),
                )

    def test_filter_only_receives_horizontal_and_vertical_canonical_text(self):
        stack = TextEffectStack(effects=(FilterEffect(
            'builtin:noise', params={
                'amount': 0.8, 'mode': 'monochrome', 'seed': 5,
            }
        ),))
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                item = self._item(stack, vertical=vertical)
                pixels = pixmap2ndarray(
                    item.effect_renderer._render_effect_surface(
                        item.effect_renderer.boundingRect(), 1.0
                    ),
                    keep_alpha=True,
                )
                self.assertGreater(np.count_nonzero(pixels[:, :, 3]), 0)
                visible = pixels[:, :, 3] > 128
                self.assertGreater(
                    np.unique(pixels[:, :, 0][visible]).size, 1
                )

    def test_hollow_bridge_failures_use_safe_fallback_and_strict_export(self):
        stack = TextEffectStack(effects=(
            StrokeEffect(width=0.2, position='center'), HollowEffect()
        ))
        for error in (
            RuntimeError('runtime bridge failure'),
            ValueError('value bridge failure'),
            BufferError('buffer bridge failure'),
        ):
            with self.subTest(error=type(error).__name__):
                item = self._item(TextEffectStack())
                with patch(
                    'ballontranslator.ui.text_engine.effects.renderer.'
                    'pixmap2ndarray',
                    side_effect=error,
                ):
                    item.set_text_effects(stack)
                    pixels = self._render(item)
                self.assertGreater(np.count_nonzero(pixels[..., 3]), 0)

        item = self._item(stack)
        item.set_export_effect_render(True)
        try:
            with patch(
                'ballontranslator.ui.text_engine.effects.renderer.'
                'pixmap2ndarray',
                side_effect=BufferError('strict bridge failure'),
            ):
                self._render(item)
            self.assertIsInstance(
                item.export_effect_error, EffectRasterAllocationError
            )
        finally:
            item.set_export_effect_render(False)

    def test_hollow_failure_keeps_direct_stroke_without_foreground(self):
        item = self._item(TextEffectStack())
        renderer = item.effect_renderer
        stack = TextEffectStack(effects=(
            StrokeEffect(
                width=0.2,
                paint=SolidPaint((0, 0, 255)),
                position='center',
            ),
            ShadowEffect(blur=0.2),
            HollowEffect(),
        ))
        failure = EffectRasterAllocationError('mock typed effect failure')

        with patch.object(
            renderer, '_render_effect_surface', side_effect=failure
        ):
            item.set_text_effects(stack)
            pixels = self._render(item)

        self.assertGreater(np.count_nonzero(pixels[..., 3]), 0)
        visible = pixels[..., 3] > 100
        self.assertFalse(np.any(
            (pixels[..., 0] > 180)
            & (pixels[..., 1] < 80)
            & visible
        ))


if __name__ == '__main__':
    unittest.main()
