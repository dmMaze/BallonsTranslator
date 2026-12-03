"""Checks for the Qwen-Image 2.1 Turbo inpaint port, with no model loaded.

The window plan, the mask it pastes through, the seam registration and the
tone match are pure array work, so they are checked here; the model itself is
exercised by running the inpaint against a page.
"""

import copy
import unittest

import numpy as np

from ballontranslator.modules.inpaint import inpaint_qwen_image as qwen
from ballontranslator.modules.textdetector import TextBlock


def ramp(width: int, height: int) -> np.ndarray:
    """Four grey levels per pixel across, so a one-pixel shift is worth four."""

    level = np.minimum(np.arange(width) * 4, 255).astype(np.uint8)
    return np.dstack([np.tile(level, (height, 1))] * 3)


def band(width: int, height: int, start: int, end: int) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    mask[:, start:end] = 255
    return mask


class WindowPlanTest(unittest.TestCase):
    def test_a_lettering_is_shown_with_context_around_it(self) -> None:
        windows = qwen.plan_windows([(100, 100, 160, 140)], 800, 600)
        self.assertEqual(windows, [((0, 0, 416, 396), [0])])

    def test_windows_that_overlap_merge_and_distant_ones_do_not(self) -> None:
        plan = qwen.plan_windows(
            [(100, 100, 160, 140), (200, 150, 240, 210), (100, 1200, 900, 1600)],
            1000,
            2000,
        )
        self.assertEqual(len(plan), 2)
        self.assertEqual(plan[0][0], (0, 0, 496, 466))
        self.assertEqual(len(plan[0][1]), 2)

    def test_merging_stops_at_a_megapixel(self) -> None:
        plan = qwen.plan_windows(
            [(0, 0, 600, 600), (700, 700, 1300, 1300)],
            1400,
            1400,
        )
        self.assertEqual(len(plan), 2)
        joined = qwen._join(plan[0][0], plan[1][0])
        self.assertGreater(qwen._area(joined), qwen.MOST)

    def test_a_window_never_leaves_the_page(self) -> None:
        for window, _held in qwen.plan_windows([(0, 0, 40, 40)], 100, 80):
            self.assertEqual(window, (0, 0, 100, 80))


class RegionTest(unittest.TestCase):
    def test_brushed_blobs_stand_in_for_text_blocks(self) -> None:
        mask = np.zeros((60, 80), np.uint8)
        mask[5:20, 10:30] = 255
        mask[35:50, 50:70] = 255
        self.assertEqual(
            qwen._mask_regions(mask, 80, 60), [(10, 5, 30, 20), (50, 35, 70, 50)]
        )

    def test_a_rectangular_block_repairs_its_whole_box(self) -> None:
        blocks = [TextBlock(xyxy=[8, 4, 32, 22])]
        self.assertEqual(qwen._box_areas(blocks, 80, 60), [((8, 4, 32, 22), None)])

    def test_a_rotated_block_repairs_along_its_polygon(self) -> None:
        block = TextBlock(xyxy=[10, 10, 50, 50])
        block.set_lines_by_xywh([10, 10, 40, 40], angle=-45)
        areas = qwen._box_areas([block], 100, 100)
        self.assertEqual(len(areas), 1)
        rect, polygon = areas[0]
        self.assertIsNotNone(polygon)
        self.assertEqual(len(polygon), 4)
        # The hull is the slanted square, not the box its corners span.
        self.assertAlmostEqual(abs(qwen.cv2.contourArea(polygon)), 40 * 40, delta=120)
        area = qwen._area_mask((rect[3] - rect[1], rect[2] - rect[0]), areas, (rect[0], rect[1]), None)
        self.assertEqual(int(area[30 - rect[1], 30 - rect[0]]), 255)
        self.assertEqual(int(area[12 - rect[1], 12 - rect[0]]), 0)

    def test_a_block_past_the_page_is_clipped(self) -> None:
        blocks = [TextBlock(xyxy=[70, 50, 200, 200])]
        self.assertEqual(qwen._box_areas(blocks, 80, 60), [((70, 50, 80, 60), None)])


class AreaMaskTest(unittest.TestCase):
    def test_a_box_area_covers_the_whole_rectangle(self) -> None:
        area = qwen._area_mask((40, 60), [((10, 5, 30, 25), None)], (0, 0), None)
        self.assertEqual(int((area > 0).sum()), 20 * 20)
        self.assertEqual(int(area[4, 10]), 0)
        self.assertEqual(int(area[6, 12]), 255)

    def test_a_polygon_area_follows_its_outline(self) -> None:
        rotated = qwen.cv2.boxPoints(((30.0, 30.0), (40.0, 40.0), 45.0)).astype(np.int32)
        area = qwen._area_mask((60, 60), [((10, 10, 50, 50), rotated)], (0, 0), None)
        self.assertEqual(int(area[30, 30]), 255)
        # A corner of the bounding rectangle lies outside the slanted box.
        self.assertEqual(int(area[12, 12]), 0)

    def test_a_brushed_area_stays_inside_its_mask(self) -> None:
        mask = np.zeros((40, 60), np.uint8)
        mask[5:20, 10:30] = 255
        area = qwen._area_mask((40, 60), [((10, 5, 30, 25), None)], (0, 0), mask)
        self.assertEqual(int((area > 0).sum()), 15 * 20)

    def test_the_area_is_taken_in_page_coordinates(self) -> None:
        area = qwen._area_mask((40, 60), [((110, 105, 130, 125), None)], (100, 100), None)
        self.assertEqual(int(area[10, 20]), 255)
        self.assertEqual(int(area[0, 0]), 0)


class PaintTest(unittest.TestCase):
    def test_the_pipeline_repairs_the_block_boxes_and_not_the_mask(self) -> None:
        page = np.zeros((64, 64, 3), np.uint8)
        block = TextBlock(xyxy=[20, 20, 44, 44])
        inpainter = qwen.QwenImageTurboInpainter()
        inpainter._redraw = lambda window, area: np.full_like(window, 200)
        repaired = inpainter._inpaint(page, None, [block])
        self.assertEqual(int(repaired[32, 32, 0]), 200)
        self.assertEqual(int(repaired[2, 2, 0]), 0)
        # The box's own edge is blended, so its outline does not cut the page.
        edge = int(repaired[20, 20, 0])
        self.assertGreater(edge, 0)
        self.assertLess(edge, 200)

    def test_without_boxes_the_brush_mask_is_what_is_repaired(self) -> None:
        page = np.zeros((64, 64, 3), np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        mask[24:40, 24:40] = 255
        inpainter = qwen.QwenImageTurboInpainter()
        inpainter._redraw = lambda window, area: np.full_like(window, 200)
        repaired = inpainter._inpaint(page, mask, None)
        self.assertEqual(int(repaired[32, 32, 0]), 200)
        self.assertEqual(int(repaired[10, 10, 0]), 0)

    def test_mask_repair_mode_follows_the_text_mask(self) -> None:
        page = np.zeros((64, 64, 3), np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        mask[24:40, 24:40] = 255
        inpainter = qwen.QwenImageTurboInpainter()
        # Modules keep their defaults on the class, so switching the mode for
        # this run must not leak into the next one.
        inpainter.params = copy.deepcopy(inpainter.params)
        inpainter.set_param_value('repair area', 'mask')
        inpainter._redraw = lambda window, area: np.full_like(window, 200)
        repaired = inpainter._inpaint(page, mask, [TextBlock(xyxy=[10, 10, 54, 54])])
        self.assertEqual(int(repaired[32, 32, 0]), 200)
        self.assertEqual(int(repaired[12, 12, 0]), 0)


class RegisterTest(unittest.TestCase):
    def test_an_aligned_window_is_left_alone(self) -> None:
        base = ramp(64, 16)
        mask = band(64, 16, 20, 30)
        self.assertLess(qwen.seam_energy(base, base, mask), 0.01)
        self.assertIsNone(qwen.register_shift(base, base, mask))

    def test_a_known_shift_is_recovered(self) -> None:
        base = ramp(64, 16)
        mask = band(64, 16, 20, 30)
        shifted = qwen.shift_rgb(base, 2.0, 0.0)
        self.assertAlmostEqual(qwen.seam_energy(base, shifted, mask), 8.0, delta=0.5)
        dx, dy, gain = qwen.register_shift(base, shifted, mask)
        self.assertAlmostEqual(dx + 2.0, 0.0, delta=0.5)
        self.assertLess(abs(dy), 0.5)
        self.assertGreater(gain, 0.5)

    def test_a_window_drawn_with_no_detail_is_not_moved(self) -> None:
        base = np.full((32, 32, 3), 128, np.uint8)
        self.assertIsNone(qwen.register_shift(base, np.full_like(base, 40), band(32, 32, 8, 20)))


class PasteTest(unittest.TestCase):
    def test_the_artwork_outside_the_mask_survives(self) -> None:
        window = ramp(64, 64)
        redrawn = np.full_like(window, 200)
        mask = np.zeros((64, 64), np.uint8)
        mask[20:44, 20:44] = 255
        pasted = qwen.paste(window, redrawn, mask)
        self.assertTrue(np.array_equal(pasted[0:16, 0:16], window[0:16, 0:16]))
        self.assertEqual(pasted[32, 32].tolist(), [200, 200, 200])

    def test_the_contour_is_blended_rather_than_cut(self) -> None:
        base = np.zeros((64, 64, 3), np.uint8)
        patch = np.full((64, 64, 3), 255, np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        mask[20:44, 20:44] = 255
        blended = qwen.feather(base, patch, mask, qwen.FEATHER)
        self.assertEqual(blended[32, 32].tolist(), [255, 255, 255])
        self.assertEqual(blended[0, 0].tolist(), [0, 0, 0])
        edge = int(blended[32, 19, 0])
        self.assertGreater(edge, 0)
        self.assertLess(edge, 255)

    def test_the_feathered_alpha_stays_within_a_pixel_of_the_mask(self) -> None:
        base = np.zeros((64, 64, 3), np.uint8)
        patch = np.full((64, 64, 3), 255, np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        mask[20:44, 20:44] = 255
        blended = qwen.feather(base, patch, mask, qwen.FEATHER)
        touched = np.argwhere(blended[..., 0] > 0)
        self.assertGreaterEqual(int(touched[:, 0].min()), 20 - 4)
        self.assertLessEqual(int(touched[:, 0].max()), 43 + 4)


class ToneMatchTest(unittest.TestCase):
    def test_a_brightened_edit_comes_back_to_the_originals_colours(self) -> None:
        original = np.dstack(
            [
                np.tile((np.arange(64) * 3).astype(np.uint8), (64, 1)),
                np.tile((np.arange(64) * 3).astype(np.uint8)[:, None], (1, 64)),
                np.full((64, 64), 90, np.uint8),
            ]
        )
        edited = np.clip(original.astype(np.int16) + 20, 0, 255).astype(np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        mask[24:40, 24:40] = 255
        matched = qwen.tone_matched(original, edited, mask)
        for x, y in ((32, 32), (5, 5)):
            for channel in range(3):
                self.assertLessEqual(
                    abs(int(matched[y, x, channel]) - int(original[y, x, channel])), 2
                )

    def test_a_window_without_kept_artwork_is_returned_as_it_came(self) -> None:
        original = np.zeros((32, 32, 3), np.uint8)
        edited = np.full((32, 32, 3), 70, np.uint8)
        mask = np.full((32, 32), 255, np.uint8)
        self.assertTrue(np.array_equal(qwen.tone_matched(original, edited, mask), edited))


class ModuleTest(unittest.TestCase):
    def test_the_inpainter_plans_its_own_windows(self) -> None:
        inpainter = qwen.QwenImageTurboInpainter()
        self.assertFalse(inpainter.inpaint_by_block)
        self.assertIn('prompt', inpainter.params)
        self.assertIn('max resolution', inpainter.params)
        self.assertEqual(inpainter.get_param_value('max resolution'), 1024)

    def test_the_key_survives_the_registry_scope_split(self) -> None:
        from ballontranslator.utils.registry import Registry

        key = qwen.QwenImageTurboInpainter().name
        scope, real_key = Registry.split_scope_key(key)
        self.assertIsNone(scope)
        self.assertEqual(real_key, 'qwen-image-2-1-turbo')

    def test_a_page_without_a_mask_is_returned_untouched(self) -> None:
        inpainter = qwen.QwenImageTurboInpainter()
        page = ramp(32, 16)
        self.assertTrue(np.array_equal(inpainter._inpaint(page, None), page))
        self.assertTrue(np.array_equal(inpainter._inpaint(page, np.zeros((16, 32), np.uint8)), page))


class RectRequestTest(unittest.TestCase):
    """The rectangle tool's request for an inpainter that repairs boxes."""

    def _panel(self, page):
        from types import SimpleNamespace

        from ballontranslator.ui.drawingpanel import DrawingPanel

        return SimpleNamespace(canvas=SimpleNamespace(imgtrans_proj=SimpleNamespace(inpainted_array=page))), DrawingPanel

    def test_the_box_inpainter_is_recognised(self) -> None:
        from ballontranslator.ui.drawingpanel import inpaints_box_area

        self.assertTrue(inpaints_box_area('qwen-image-2-1-turbo'))
        self.assertFalse(inpaints_box_area('opencv-tela'))

    def test_a_drawn_rectangle_becomes_a_mask_with_artwork_around_it(self) -> None:
        page = ramp(200, 160)
        panel, drawing_panel = self._panel(page)
        request = drawing_panel._box_inpaint_request(panel, {'inpaint_rect': [60, 40, 120, 110]})
        self.assertIsNotNone(request)
        mask = request['mask']
        self.assertEqual(mask.shape, request['img'].shape[:2])
        left, top, right, bottom = request['inpaint_rect']
        self.assertEqual(int(mask[40 - top, 60 - left]), 255)
        self.assertEqual(int(mask[0, 0]), 0)
        # Only the drawn rectangle is repaired, with context around it.
        self.assertLess(left, 60)
        self.assertLess(top, 40)
        self.assertGreater(right, 120)
        self.assertGreater(bottom, 110)
        self.assertEqual(int((mask > 0).sum()), (110 - 40) * (120 - 60))

    def test_a_degenerate_rectangle_is_refused(self) -> None:
        panel, drawing_panel = self._panel(ramp(64, 64))
        self.assertIsNone(
            drawing_panel._box_inpaint_request(panel, {'inpaint_rect': [10, 10, 11, 60]})
        )


class RunPromptTest(unittest.TestCase):
    """The drawing panel's prompt stands in for the configured one for a run."""

    def setUp(self) -> None:
        self.prompts = []
        prompts = self.prompts
        self.inpainter = qwen.QwenImageTurboInpainter()

        class Model:
            def generate(self, prompt, references, **_options):
                prompts.append(prompt)
                window = references[0]
                alpha = np.full(window.shape[:2] + (1,), 255, np.uint8)
                return np.dstack([window, alpha])

        self.inpainter.model = Model()
        self.window = np.full((32, 48, 3), 90, np.uint8)
        self.area = np.zeros((32, 48), np.uint8)
        self.area[8:24, 12:36] = 255

    def test_a_run_prompt_replaces_the_configured_one(self) -> None:
        self.inpainter.set_run_prompt('Erase the letters.')
        self.inpainter._redraw(self.window, self.area)
        self.assertEqual(self.prompts, ['Erase the letters.'])

    def test_a_blank_run_prompt_leaves_the_configured_one(self) -> None:
        self.inpainter.set_run_prompt('   ')
        self.inpainter._redraw(self.window, self.area)
        self.assertEqual(self.prompts, [qwen.DEFAULT_PROMPT])


if __name__ == '__main__':
    unittest.main()
