"""Text can extend past the frame without changing the wrapping area."""
from itertools import product
import os
from pathlib import Path
from typing import Callable
import unittest

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QEvent, QPointF, QRectF, Qt
from qtpy.QtGui import QFontDatabase, QImage, QPainter, QTransform
from qtpy.QtWidgets import QApplication, QGraphicsScene

from ballontranslator.ui.misc import pixmap2ndarray
from ballontranslator.ui.text_engine.annotations import apply_ruby
from ballontranslator.ui.text_engine.editing.commands import propagate_user_edit
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.utils.bubble_shape import BubbleShape
from ballontranslator.utils.fontformat import (
    FontFormat, ProjectiveTextTransform, TextTransformStack, px2pt,
)
from ballontranslator.utils.text_effects import (
    GradientStop, HollowEffect, LinearGradientPaint, StrokeEffect,
    SyntheticBoldEffect, TextEffectStack, TextFillEffect,
)
from ballontranslator.utils.textblock import TextBlock


class TextOverhangTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        path = Path(__file__).resolve().parents[1] / 'ballontranslator/assets/font_refresh/Abel-Regular.ttf'
        font_id = QFontDatabase.addApplicationFontFromData(path.read_bytes())
        if font_id < 0:
            raise RuntimeError(f'Could not register {path.name} for the overhang tests')
        cls.addClassCleanup(QFontDatabase.removeApplicationFont, font_id)
        cls.family = QFontDatabase.applicationFontFamilies(font_id)[0]

    def setUp(self) -> None:
        self.scene = QGraphicsScene(0, 0, 512, 400)
        self.addCleanup(QApplication.sendPostedEvents, None, QEvent.Type.DeferredDelete)
        self.addCleanup(self.scene.clear)
        self.item = TextBlkItem(TextBlock(
            _bounding_rect=[220, 120, 12, 140], translation='W', text_layout_version=1,
            fontformat=FontFormat(font_family=self.family, font_size=42, vertical=False, alignment=0),
        ), 0)
        self.item.set_ui_guide_suppressed(True)
        self.scene.addItem(self.item)

    def alpha(self) -> np.ndarray:
        image = QImage(512, 400, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        with QPainter(image) as painter:
            self.scene.render(painter)
        return pixmap2ndarray(image, keep_alpha=True)[:, :, 3]

    def test_ink_survives_resize(self) -> None:
        cases = ((False, 1., False), (False, 1.2, False), (True, 1.2, False), (True, 1.2, True))
        for vertical, scale, underline in cases:
            self.item.setVertical(vertical)
            self.item.setFontUnderline(underline)
            if vertical:
                self.item.setStandardVerticalRomanAlignment(True)
                self.item.setVerticalAlignment(2)
                self.item.setLetterSpacing(.6)
            transform = ProjectiveTextTransform(vertical_scale=scale)
            self.item.set_text_transform(TextTransformStack((transform,)))
            self.item.set_bubble_shape(None, False, QRectF(220, 120, 110, 140))
            reference = np.ptp(np.argwhere(self.alpha() > 40), axis=0)
            for bubble, alignment in product((False, True), range(3)):
                with self.subTest(vertical=vertical, scale=scale, underline=underline,
                                  bubble=bubble, alignment=alignment):
                    size = (110, 24) if vertical else (12, 8 if bubble else 140)
                    frame = QRectF(220, 120, *size)
                    shape = BubbleShape.rectangle(frame.getRect()) if bubble else None
                    self.item.set_bubble_shape(shape, bubble, frame)
                    self.item.setAlignment(alignment)
                    actual = np.ptp(np.argwhere(self.alpha() > 40), axis=0)
                    np.testing.assert_allclose(actual, reference, atol=1)
                    self.assertEqual(self.item.absBoundingRect(qrect=True), frame)

    def test_stroke_padding_keeps_the_same_overflow_clip(self) -> None:
        frame = QRectF(110, 110, 12, 12)
        self.item.set_bubble_shape(BubbleShape.rectangle(frame.getRect()), True, frame)
        self.item.setLetterSpacing(.95)
        self.item.setAlignment(2)
        geometry = self.item.geometry_controller
        before = self.item.mapRectToScene(geometry.source_paint_rect())
        self.assertLess(before.left(), frame.left())

        # The renderer removes the effect margin before clipping the face.
        self.item.set_text_effects(TextEffectStack(effects=(StrokeEffect(width=.18),)))
        after = self.item.mapRectToScene(geometry.unpad_rect(geometry.source_paint_rect()))
        np.testing.assert_allclose(after.getRect(), before.getRect(), rtol=0, atol=1/64)
        self.assertEqual(self.item.absBoundingRect(qrect=True), frame)

    def test_opaque_gradient_preserves_overflow_alpha(self) -> None:
        gradient = TextFillEffect(paint=LinearGradientPaint(stops=(
            GradientStop(0., (0, 0, 255)), GradientStop(1., (0, 0, 255)),
        )))
        self.item.setLetterSpacing(.95)
        for alignment in range(3):
            with self.subTest(alignment=alignment):
                self.item.setAlignment(alignment)
                plain = self.alpha()
                self.item.set_text_effects(TextEffectStack(effects=(gradient,)))
                filled = self.alpha()
                self.item.set_text_effects(TextEffectStack())
                self.assertGreater(plain.max(), 180)
                np.testing.assert_allclose(filled, plain, rtol=0, atol=4)

    def test_inside_stroke_stays_in_native_ink(self) -> None:
        # Hollow exposes the stroke alone. Compare its coverage to the
        # original glyph, including the part outside the wrapping box.
        for vertical in (False, True):
            self.item.setVertical(vertical)
            self.item.setRect([128, 128, 96, 20] if vertical else [128, 128, 12, 96])
            plain = self.alpha()
            for blend in ('normal', 'multiply'):
                with self.subTest(vertical=vertical, blend=blend):
                    stroke = StrokeEffect(width=.24, position='inside', blend_mode=blend)
                    self.item.set_text_effects(TextEffectStack(effects=(stroke, HollowEffect())))
                    band = self.alpha()
                    self.item.set_text_effects(TextEffectStack())
                    # Qt 5 Multiply returns alpha 1 even for two transparent
                    # pixmaps. Normal must keep those pixels exactly clear.
                    self.assertGreater(band.max(), 1)
                    self.assertLessEqual(band[plain == 0].max(), 1 if blend == 'multiply' else 0)
                    np.testing.assert_array_equal(self.alpha(), plain)

    def test_underlined_spaces_at_minimum_height(self) -> None:
        self.item.setPlainText('    ----')
        self.item.setFontUnderline(True)
        for bold in (0., .05, .5):
            effects = (SyntheticBoldEffect(x=bold, y=bold),) if bold else ()
            self.item.set_text_effects(TextEffectStack(effects=effects))
            self.item.setRect([220, 120, 220, 100])
            bottom = np.where(self.alpha() > 100)[0].max()
            self.item.setRect([220, 120, 220, 1])
            y, x = np.where(self.alpha() > 100)
            self.assertAlmostEqual(y.max(), bottom, delta=1)
            self.assertLessEqual(x.min(), 220 - self.item.padding() + 2)

    def test_wide_ruby_shifts_base_ink(self) -> None:
        apply_ruby(self.item.document().find('W'), 'group', 'WWWWWW')
        self.item.layout.reLayoutEverything()
        ink = self.item.mapRectToScene(self.item.layout.native_ink_bounds()).toAlignedRect()
        self.assertGreater(ink.left(), self.item.absBoundingRect(qrect=True).right())
        self.assertTrue(self.alpha()[ink.top():ink.bottom(), ink.center().x():ink.right()].any())

    def test_reflow_moves_hit_area_and_keeps_manual_breaks(self) -> None:
        self.item.setPlainText('W\n\nW')
        ink = self.item.layout.native_ink_bounds()
        x = (ink.right() + self.item.logical_unpadded_rect().right()) / 2
        old = QPointF(x, ink.bottom() - 3)
        self.assertTrue(self.item.contains(old))
        self.assertFalse(self.item.contains(QPointF(x, ink.center().y())))
        propagate_user_edit(self.item, 0, 1, 'WW')
        self.assertFalse(self.item.contains(old))
        self.assertTrue(self.item.contains(QPointF(x, self.item.layout.native_ink_bounds().bottom() - 3)))
        doc = self.item.document()
        self.assertEqual(doc.firstBlock().layout().lineCount(), 2)
        self.item.setRect([220, 120, 120, 140])
        self.assertEqual(doc.firstBlock().layout().lineCount(), 1)
        self.assertEqual(doc.blockCount(), 3)

    def test_edit_invalidates_old_and_new_ink(self) -> None:
        point = QPointF(240, 140)
        damage = []
        self.scene.changed.connect(damage.extend)
        self.app.processEvents()
        self.assertIs(self.scene.itemAt(point, QTransform()), self.item)
        for char in ('i', 'W'):
            damage.clear()
            propagate_user_edit(self.item, 0, 1, char)
            self.app.processEvents()
            self.assertEqual(self.scene.itemAt(point, QTransform()) is self.item, char == 'W')
            self.assertTrue(any(rect.contains(point) for rect in damage))

    def _check_vertical_ink_change(self, change: Callable[[], None]) -> None:
        self.item.setVertical(True)
        self.item.setStandardVerticalRomanAlignment(True)
        self.item.setVerticalAlignment(2)
        self.item.setLetterSpacing(.5)
        self.item.setFontSize(px2pt(52))
        self.item.setRect([128, 128, 96, 20])
        damage = []
        self.scene.changed.connect(damage.extend)
        self.app.processEvents()
        old = self.alpha()
        self.app.processEvents()
        damage.clear()
        change()
        self.app.processEvents()
        # A view needs to repaint the top of the old W even though the new
        # item bounds no longer contain it. Sample the actual glyph pixels.
        changed = np.argwhere((old > 128) & (self.alpha() < 55))
        self.assertTrue(len(changed))
        y, x = changed[0]
        point = QPointF(float(x) + .5, float(y) + .5)
        self.assertFalse(self.item.sceneBoundingRect().contains(point))
        self.assertTrue(any(rect.contains(point) for rect in damage), (point, damage))

    def test_vertical_edit_invalidates_ink_above_the_frame(self) -> None:
        self._check_vertical_ink_change(lambda: propagate_user_edit(self.item, 0, 1, '.'))

    def test_vertical_font_shrink_invalidates_ink_above_the_frame(self) -> None:
        self._check_vertical_ink_change(lambda: self.item.setFontSize(px2pt(16)))

    def test_vertical_resize_inside_an_outer_edit_block(self) -> None:
        def shrink() -> None:
            # A size drag groups font and spacing edits in one undo command.
            # The next edit needs the new bounds before the group closes.
            top = self.item.sceneBoundingRect().top()
            cursor = self.item.textCursor()
            cursor.beginEditBlock()
            try:
                self.item.setRelFontSize(.5)
                self.assertGreater(self.item.sceneBoundingRect().top(), top)
            finally:
                cursor.endEditBlock()

        self._check_vertical_ink_change(shrink)

    def test_perspective_keeps_original_bounds(self) -> None:
        tilt = ProjectiveTextTransform(rotation_y=20., perspective=.8)
        controller = self.item.geometry_controller
        with controller.defer_compilation():
            self.item.set_text_transform(TextTransformStack((tilt,)))
            self.assertEqual(controller.source_paint_rect(), controller.source_rect())
        self.assertEqual(controller.source_paint_rect(), controller.source_rect())
        self.assertAlmostEqual(-controller.source_rect().width() * self.item.sceneTransform().m13() / 2, .8)
