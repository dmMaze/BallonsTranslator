import math
import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtGui import QPainterPath

from ballontranslator.ui.text_engine.koharu_growth import (
    Align, Anchor, Break, Outline, Placed, PlacedLine, Segment, axis, flow_slots,
)


def word(advance: float, after: Break = Break.NORMAL, *, inside_word: bool = False) -> Segment:
    return Segment(advance=advance + 1.0, trailing=1.0, hyphen=5.0, size=10.0,
                   after=after, inside_word=inside_word)


def outline_from_points(points, vertical: bool = False) -> Outline:
    return Outline.from_polygon(points, vertical)


def rect_outline(width: float, height: float) -> Outline:
    return Outline.from_polygon([(0, 0), (width, 0), (width, height), (0, height)])


class RoomTests(unittest.TestCase):
    def test_vertical_room_runs_down_the_page(self):
        # A 160x300 box rotated for vertical text: 300 inline, 160 block.
        outline = Outline.from_polygon([(0, 0), (160, 0), (160, 300), (0, 300)], vertical=True)
        # bounds are the rectangle measured along inline (u=y) and block (-x).
        self.assertAlmostEqual(outline.bounds[2] - outline.bounds[0], 300.0)
        self.assertAlmostEqual(outline.bounds[3] - outline.bounds[1], 160.0)

    def test_a_band_keeps_off_a_spike_between_its_samples(self):
        notched = outline_from_points([
            (0, 0), (100, 0), (100, 100), (0, 100), (0, 49), (60, 48), (0, 47),
        ])
        spans = notched.band(40.0, 60.0)
        start, end = max(spans, key=lambda span: span[1] - span[0])
        self.assertGreaterEqual(start, 59.9)
        self.assertLessEqual(end, 100.0)

    def test_a_bulge_beside_one_line_does_not_pull_the_others_aside(self):
        bulging = outline_from_points([
            (0, 0), (100, 0), (100, 40), (160, 40), (160, 60), (100, 60),
            (100, 100), (0, 100),
        ])
        bands = [bulging.band(line * 20.0, (line + 1) * 20.0) for line in range(5)]
        value = axis(bands)
        self.assertIsNotNone(value)
        self.assertAlmostEqual(value, 50.0, delta=1.0)

    def test_lines_in_a_lopsided_outline_keep_one_axis(self):
        slanted = outline_from_points([(0, 0), (100, 0), (60, 100), (0, 100)])
        bands = [slanted.band(line * 20.0, (line + 1) * 20.0) for line in range(5)]
        value = axis(bands)
        self.assertIsNotNone(value)
        from ballontranslator.ui.text_engine.koharu_growth import reach
        for spans in bands:
            start, end = reach(spans, value)
            self.assertAlmostEqual((start + end) / 2.0, value, delta=1e-9)
        start, _ = reach(bands[4], value)
        self.assertGreater(start, 10.0)

    def test_vertical_slots_center_the_column_box_in_its_pitch_band(self):
        # A 12 em pitch band holds a 9 em tight column box. Koharu centres
        # the glyph column in the band, while BT draws from slot.left.
        from qtpy.QtCore import QRectF
        placed = Placed(
            1.0,
            [PlacedLine((0, 1), 0.0, 20.0, 0.0, 12.0, 0.0, 0.0, True, 1)],
            QRectF(), False,
        )
        segments = [Segment(end=1, advance=10.0, size=10.0, cross=9.0)]
        slot = flow_slots(placed, segments, True, Align.START)[0]
        # Physical band x runs from -(top+pitch) = -12 to -top = 0.
        self.assertAlmostEqual(slot.x(), -10.5)
        self.assertAlmostEqual(slot.x() + 9.0 / 2.0, -6.0)
        self.assertGreaterEqual(slot.width(), 9.0)

    def test_padded_keeps_air_from_every_side(self):
        outline = rect_outline(100.0, 100.0)
        # A band 10 apart and 1 away from the sides: 10% of the em.
        spans = outline.padded(45.0, 55.0, 10.0)
        self.assertEqual(len(spans), 1)
        start, end = spans[0]
        self.assertGreaterEqual(start, 10.0)
        self.assertLessEqual(end, 90.0)
        self.assertLessEqual(start, 11.0)
        self.assertGreaterEqual(end, 89.0)


class FitTests(unittest.TestCase):
    @staticmethod
    def balloon_lines(points, words, *, vertical=False, align=Align.CENTER, inset=0.0):
        # Rust's balloon_lines uses PathFit::None, so fit() stops at place(1.0).
        from ballontranslator.ui.text_engine.koharu_growth import place
        outline = Outline.from_polygon(points, vertical)
        return place(words, outline, 1.0, vertical=vertical, align=align,
                     anchor=Anchor.CENTER, inset=inset, line_height=1.2)

    def test_a_balloon_keeps_a_word_whole_when_both_layouts_fit(self):
        def lines(width: int, inside_word: bool):
            words = [word(18.0), word(20.0, inside_word=inside_word), word(29.0, Break.END)]
            placed = self.balloon_lines([(0, 0), (width, 0), (width, 25), (0, 25)], words)
            self.assertFalse(placed.overflowed)
            return [line.segments for line in placed.lines]

        self.assertEqual(lines(51, False), [(0, 2), (2, 3)])
        self.assertEqual(lines(51, True), [(0, 1), (1, 3)])
        self.assertEqual(lines(49, True), [(0, 2), (2, 3)])

    def test_a_balloon_takes_another_line_count_to_keep_a_word_whole(self):
        def lines(wide: float, inside_word: bool):
            left, right = 50.0 - wide / 2.0, 50.0 + wide / 2.0
            points = [
                (25, 0), (75, 0), (75, 7), (right, 7), (right, 17), (75, 17),
                (75, 19), (right, 19), (right, 29), (75, 29), (75, 36), (25, 36),
                (25, 29), (left, 29), (left, 19), (25, 19), (25, 17), (left, 17),
                (left, 7), (25, 7),
            ]
            words = [word(22.0) for _ in range(6)]
            words[1] = word(22.0, inside_word=inside_word)
            words[5] = word(22.0, Break.END)
            placed = self.balloon_lines(points, words)
            self.assertFalse(placed.overflowed)
            return [line.segments for line in placed.lines]

        self.assertEqual(lines(100.0, False), [(0, 2), (2, 4), (4, 6)])
        self.assertEqual(lines(100.0, True), [(0, 3), (3, 6)])
        self.assertEqual(lines(60.0, True), [(0, 2), (2, 4), (4, 6)])

    def test_lines_aligned_to_a_balloon_s_edge_start_together_inside_it(self):
        words = [word(30.0) for _ in range(11)] + [word(30.0, Break.END)]
        circle = Outline.from_path(_circle_path(200.0), vertical=False)
        from ballontranslator.ui.text_engine.koharu_growth import fit_segments
        _, placed = fit_segments(words, circle, vertical=False, align=Align.START,
                                 anchor=Anchor.CENTER, inset=1.0, line_height=1.2)
        self.assertFalse(placed.overflowed)
        self.assertGreater(len(placed.lines), 2)
        start = placed.lines[0].start
        for line in placed.lines:
            used = sum(w.advance - w.trailing for w in words[line.segments[0]:line.segments[1]]) * placed.scale
            far = max(abs(line.top - 100.0), abs(line.top + line.pitch - 100.0))
            half = math.sqrt(max(100.0 * 100.0 - far * far, 0.0))
            self.assertEqual(line.start, start)
            self.assertGreaterEqual(start + 0.1, 100.0 - half)
            self.assertLessEqual(start + used - 0.1, 100.0 + half)

    def test_top_aligned_columns_use_a_lopsided_balloon_s_longer_side(self):
        points = [
            (285, 575), (273, 577), (255, 584), (237, 597), (232, 608), (232, 828),
            (239, 840), (256, 859), (277, 865), (299, 863), (318, 856), (315, 841),
            (320, 833), (315, 825), (315, 795), (324, 778), (331, 740), (337, 719),
            (344, 702), (349, 652), (354, 636), (358, 617), (352, 606), (358, 599),
            (348, 598), (335, 586), (315, 578),
        ]
        chars = [Segment(advance=21.0, trailing=0.0, hyphen=0.0, after=Break.NORMAL,
                         size=21.0) for _ in range(9)]
        chars.append(Segment(advance=21.0, trailing=0.0, hyphen=0.0, after=Break.END, size=21.0))
        outline = Outline.from_polygon(points, vertical=True)
        from ballontranslator.ui.text_engine.koharu_growth import fit_segments
        _, placed = fit_segments(chars, outline, vertical=True, align=Align.START,
                                 anchor=Anchor.CENTER, inset=1.0, line_height=1.2)
        self.assertFalse(placed.overflowed)
        self.assertGreaterEqual(placed.scale, 1.0)
        self.assertTrue(all(line.start == placed.lines[0].start for line in placed.lines))

    def test_roomy_balloon_grows_but_stays_inside(self):
        words = [word(25.0, Break.END)]
        from ballontranslator.ui.text_engine.koharu_growth import fit_segments
        outline = Outline.from_polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
        _, placed = fit_segments(words, outline, vertical=False, align=Align.CENTER,
                                 anchor=Anchor.CENTER, inset=1.0, line_height=1.2)
        self.assertFalse(placed.overflowed)
        self.assertGreater(placed.scale, 1.5)
        self.assertLessEqual(placed.scale, 5.0)
        line = placed.lines[0]
        used = 25.0 * placed.scale
        self.assertLessEqual(used, line.room + 0.01)

    def test_a_text_too_long_for_its_balloon_overflows_within_the_widest_band(self):
        # Eight 25-long words in a 60x40 box: a word per line, never past the
        # widest band's room nor outside the balloon's sides.
        words = [word(25.0) for _ in range(7)] + [word(25.0, Break.END)]
        from ballontranslator.ui.text_engine.koharu_growth import place
        outline = rect_outline(60.0, 40.0)
        placed = place(words, outline, 1.0, vertical=False, align=Align.CENTER,
                       anchor=Anchor.CENTER, inset=1.0, line_height=1.2)
        self.assertTrue(placed.overflowed)
        self.assertEqual(len(placed.lines), 8)
        for line in placed.lines:
            used = sum(w.advance - w.trailing for w in words[line.segments[0]:line.segments[1]]) * placed.scale
            self.assertLessEqual(used, line.room + 0.01)
            self.assertLessEqual(line.room, 60.0 + 0.01)


def _circle_path(diameter: float) -> QPainterPath:
    path = QPainterPath()
    path.addEllipse(0.0, 0.0, diameter, diameter)
    return path


if __name__ == '__main__':
    unittest.main()
