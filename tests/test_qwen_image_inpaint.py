import sys
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from ballontranslator.modules import INPAINTERS
from ballontranslator.modules.exceptions import LLMRequestStopped
from ballontranslator.modules.inpaint.inpaint_qwen_image import _QwenRuntime
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.imgproc_utils import QwenPadding, qwen_inpaint_window
from ballontranslator.utils.textblock import TextBlock


class QwenImageInpaintTest(unittest.TestCase):
    def setUp(self) -> None:
        self.module = INPAINTERS.resolve_module('qwen-image-2-1-turbo')()
        self.pipe = Mock()
        self.module._runtime = _QwenRuntime(self.module.device, self.pipe)

    def test_draw_and_image_share_weights_but_cancel_independently(self) -> None:
        draw = type(self.module)()
        image = type(self.module)()
        draw.moveToDevice('cuda')
        image.moveToDevice('cuda')
        output = Image.new('RGB', (32, 32))
        running, release, waiting, stop = Event(), Event(), Event(), Event()
        image.set_stop_event(stop)

        def edit(callback_on_step_end, **kwargs):
            running.set()
            self.assertTrue(release.wait(5))
            callback_on_step_end(None, 0, None, {})
            return SimpleNamespace(images=[output])

        def queue_image():
            waiting.set()
            return image.generate_image(None, 'second')

        pipe = Mock(side_effect=edit)
        weights = SimpleNamespace(load_pipeline=Mock(return_value=pipe))
        with patch.dict(sys.modules, {'ballontranslator.modules.inpaint.qwen_image_weights': weights}):
            draw.load_model()
            with ThreadPoolExecutor(max_workers=2) as workers:
                first = workers.submit(draw.generate_image, None, 'first')
                try:
                    self.assertTrue(running.wait(5))
                    image.updateParam('low vram mode', False)
                    image.load_model()
                    runtime = weakref.ref(image._runtime)
                    weights.load_pipeline.assert_called_once()
                    second = workers.submit(queue_image)
                    self.assertTrue(waiting.wait(5))
                    stop.set()
                    with self.assertRaises(LLMRequestStopped):
                        second.result(timeout=2)
                    pipe.remove_all_hooks.assert_not_called()
                    image.unload_model()
                finally:
                    release.set()
                np.testing.assert_array_equal(first.result(timeout=5), np.asarray(output))
            pipe.assert_called_once()
            draw.unload_model()
            # Finished futures may retain the cancelled call's traceback.
            del second
            self.assertIsNone(runtime())

    def test_low_vram_toggle_moves_loaded_components_on_the_next_request(self) -> None:
        self.module.moveToDevice('cuda')
        pipe = Mock(return_value=SimpleNamespace(images=[Image.new('RGB', (32, 32))]))
        self.module._runtime = _QwenRuntime(self.module.device, pipe)
        self.module.generate_image(None, 'Draw a star')
        pipe.enable_model_cpu_offload.assert_called_once_with(device='cuda')

        self.module.updateParam('low vram mode', False)
        pipe.remove_all_hooks.assert_not_called()
        self.module.generate_image(None, 'Draw a star')
        self.module.generate_image(None, 'Draw a star')
        pipe.remove_all_hooks.assert_called_once_with()
        pipe.to.assert_called_once_with('cuda')
        self.module.updateParam('low vram mode', True)
        self.module.generate_image(None, 'Draw a star')
        self.assertEqual(pipe.enable_model_cpu_offload.call_count, 2)
        self.assertIs(self.module._runtime.pipeline, pipe)

    def test_changing_device_keeps_the_inflight_pipeline_until_the_next_edit(self) -> None:
        self.module.moveToDevice('cuda')
        output = SimpleNamespace(images=[Image.new('RGB', (32, 32))])
        pipe = self.pipe
        self.module._runtime = _QwenRuntime(self.module.device, pipe)

        def edit(**kwargs):
            self.module.updateParam('device', 'cpu')
            self.assertIs(self.module._runtime.pipeline, pipe)
            return output

        pipe.side_effect = edit
        self.module.generate_image(None, 'Draw a star')
        replacement = Mock(return_value=output)
        with patch.object(self.module, 'load_model', side_effect=lambda: setattr(self.module, '_runtime', _QwenRuntime('cpu', replacement))) as load:
            self.module.generate_image(None, 'Draw another star')
            load.assert_called_once_with()
        replacement.assert_called_once()

    def test_context_scales_area_then_clamps_each_margin_at_the_page_edge(self) -> None:
        self.assertEqual(qwen_inpaint_window([351, 322, 617, 708], 2297, 3123), [259, 230, 709, 800])
        self.assertEqual(qwen_inpaint_window([0, 90, 30, 120], 500, 500), [0, 26, 94, 184])
        self.assertEqual(qwen_inpaint_window([500, 500, 1500, 1500], 2000, 2000), [244, 244, 1756, 1756])
        # The original half-side cap still applies to narrow edits above the floor.
        self.assertEqual(qwen_inpaint_window([200, 200, 1200, 240], 1500, 500, QwenPadding(minimum=0)),
                         [173, 180, 1227, 260])
        with self.assertRaises(ValueError):
            QwenPadding(minimum=100, maximum=50)

    def test_page_and_direct_edits_share_configured_ratio_and_limits(self) -> None:
        image = np.zeros((500, 500, 3), np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[150:350, 150:350] = 255
        with patch.object(self.module, 'generate_image', side_effect=lambda image, prompt: image) as generate:
            for blocks in (None, [TextBlock(xyxy=[150, 150, 350, 350])]):
                with patch.object(pcfg.drawpanel, 'qwen_padding', QwenPadding(2.0, 0, 120)):
                    self.module.inpaint(image, mask.copy(), blocks)
                    self.assertEqual(generate.call_args.args[0].shape[:2], (282, 282))
                with patch.object(pcfg.drawpanel, 'qwen_padding', QwenPadding(4, 0, 80)):
                    self.module.inpaint(image, mask.copy(), blocks)
                    self.assertEqual(generate.call_args.args[0].shape[:2], (360, 360))

    def test_wide_color_correction_requires_reference_art_beyond_the_eight_pixel_border(self) -> None:
        source = np.full((80, 80, 3), 150, np.uint8)
        mask = np.zeros(source.shape[:2], np.uint8)
        mask[30:50, 30:50] = 255
        self.pipe.side_effect = lambda image, **_: SimpleNamespace(
            images=[Image.new('RGB', image.size, (130, 130, 130))])
        narrow = QwenPadding(minimum=0)
        regular = self.module.inpaint(source, mask.copy(), qwen_padding=narrow)
        np.testing.assert_array_equal(regular[40, 40], 150)
        self.module.updateParam('wide color correction', True)
        wide = self.module.inpaint(source, mask.copy(), qwen_padding=narrow)
        np.testing.assert_array_equal(wide[40, 40], 130)
        np.testing.assert_array_equal(wide[mask == 0], source[mask == 0])
        mask[20:60, 20:60] = 255
        np.testing.assert_array_equal(self.module.inpaint(source, mask.copy())[40, 40], 150)
        np.testing.assert_array_equal(self.module.inpaint(source, mask, prompt='Recolor')[40, 40], 130)
        self.module.updateParam('prompt', 'Recolor')
        np.testing.assert_array_equal(self.module.inpaint(source, mask)[40, 40], 130)

    def test_page_merges_nearby_lettering_and_preserves_unselected_art(self) -> None:
        image = np.zeros((120, 400, 3), np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[10:30, :20] = mask[10:30, 45:65] = mask[10:30, 70:90] = mask[70:90, 300:320] = 255
        blocks = [TextBlock(xyxy=b) for b in ([0, 10, 65, 30], [70, 10, 90, 30], [300, 70, 320, 90])]
        self.pipe.side_effect = lambda image, **_: SimpleNamespace(
            images=[Image.new('RGB', image.size, 'white')])
        result = self.module.inpaint(image, mask.copy(), blocks, prompt='Fill with white')
        # The first two blocks share context and the page clips the left margin.
        # The third gets the same 64px minimum as a 20x20 drawn rectangle.
        sizes = [call.kwargs['image'].size for call in self.pipe.call_args_list]
        self.assertEqual(sizes, [(154, 94), (148, 114)])
        np.testing.assert_array_equal(result[mask == 0], image[mask == 0])
        np.testing.assert_array_equal(result[[20, 20, 20, 80], [10, 55, 80, 310]], 255)
        np.testing.assert_array_equal(image, 0)

    def test_cleanup_corrects_material_specific_drift_and_respects_custom_recolor(self) -> None:
        paper = np.full((100, 120, 3), (240, 215, 120), np.uint8)
        paper[:, 60:] = (140, 125, 160)
        source = paper.copy()
        source[40:60, 34:86] = 20
        mask = np.zeros(source.shape[:2], np.uint8)
        mask[25:75, 24:96] = 255
        drawn = paper.copy()
        drawn[:, :60] -= 9
        drawn[:, 60:] += 12
        redraw = Image.fromarray(drawn)
        self.pipe.side_effect = lambda image, **_: SimpleNamespace(
            images=[redraw.resize(image.size, Image.Resampling.NEAREST)])
        cleaned = self.module.inpaint(source, mask.copy())
        np.testing.assert_array_equal(cleaned[mask == 0], source[mask == 0])
        np.testing.assert_allclose(cleaned, paper, atol=1)

        custom = self.module.inpaint(source, mask, prompt='Change the colors')
        np.testing.assert_array_equal(custom[40:60, 34:86], drawn[40:60, 34:86])

    def test_tiny_rectangle_returns_original_dimensions_and_skips_empty_mask(self) -> None:
        image = np.zeros((7, 13, 3), np.uint8)
        self.pipe.return_value = SimpleNamespace(images=[Image.new('RGBA', (32, 32), 'red')])
        self.module.inpaint(image, np.zeros((7, 13), np.uint8))
        self.pipe.assert_not_called()
        result = self.module.inpaint(image, np.full((7, 13), 255, np.uint8), prompt='Red')
        self.assertEqual(result.shape, image.shape)
        np.testing.assert_array_equal(result[..., 0], 255)
        np.testing.assert_array_equal(result[..., 1:], 0)

    def test_shifted_linework_aligns_at_the_edit_even_when_distant_art_moves_differently(self) -> None:
        from ballontranslator.modules.inpaint.inpaint_qwen_image import _composite

        y, x = np.indices((96, 120))
        linework = np.where(((x + y) % 17 < 3) | ((2 * x - y) % 23 < 2), 50, 210)
        clean = np.repeat(linework.astype(np.uint8)[..., None], 3, axis=2)
        source = clean.copy()
        source[39:49, 52:66] = 0
        mask = np.zeros(source.shape[:2], bool)
        mask[30:64, 35:84] = True
        drawn = np.roll(clean, -3, axis=1)
        drawn[24:70, 29:90] = np.roll(clean, (1, 2), axis=(0, 1))[24:70, 29:90]
        result = _composite(source, drawn, mask, cleanup=False)
        np.testing.assert_array_equal(result[~mask], source[~mask])
        np.testing.assert_allclose(result[mask], clean[mask], atol=1)

    def test_feather_preserves_the_full_edit_on_a_one_pixel_stroke(self) -> None:
        source = np.zeros((60, 80, 3), np.uint8)
        mask = np.zeros(source.shape[:2], np.uint8)
        mask[25, 10:65] = 255
        self.pipe.side_effect = lambda image, **_: SimpleNamespace(
            images=[Image.new('RGB', image.size, 'white')])
        result = self.module.inpaint(source, mask.copy(), prompt='Paint the stroke white')
        np.testing.assert_array_equal(result[mask > 0], 255)
        np.testing.assert_array_equal(result[mask == 0], source[mask == 0])
