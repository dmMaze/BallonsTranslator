import sys
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread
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


class QwenOffloadTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import torch
            from ballontranslator.modules.inpaint import qwen_image_weights as weights
        except ImportError as error:
            self.skipTest(f'Optional Qwen dependencies unavailable: {error}')

        # Exercise Diffusers' real tile loop on CPU, without checkpoints or a GPU.
        self.vae = weights._QwenVAE(base_dim=8, decoder_base_dim=8).eval()
        self.vae.enable_tiling(64, 64, 48, 48)
        self.sample = torch.randn(1, 4, 1, 96, 96)
        self.pipe = Mock(vae=self.vae, text_encoder=torch.nn.Linear(4, 4))
        self.pipe.transformer = weights.QwenImage21Transformer2DModel(
            num_layers=3, num_attention_heads=1, context_in_dim=128,
        )
        self.addCleanup(weights.remove_block_offload, self.pipe)

    def test_low_vram_reuses_cpu_weights_after_edits_and_cancellation(self) -> None:
        import torch

        runtime = _QwenRuntime('cuda:0', self.pipe)
        components = (self.pipe.text_encoder, self.pipe.transformer, self.vae)
        original = [next(stage.parameters()).detach() for stage in components]
        runtime.place(True)
        for interrupted in (False, True, False):
            # Force distinct storage even on CPU-only test runners.
            for stage, source in zip(components, original):
                parameter = next(stage.parameters())
                parameter.data = source.clone()
            runtime.finish(interrupted=interrupted)
            for stage, source in zip(components, original):
                parameter = next(stage.parameters())
                self.assertEqual(parameter.data_ptr(), source.data_ptr())
                self.assertTrue(torch.equal(parameter, source))

    def test_groups_reuse_cpu_parameters_and_keep_buffer_updates_on_cancel(self) -> None:
        import torch
        from ballontranslator.modules.inpaint import qwen_image_weights as weights

        layers = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        self.pipe.text_encoder = encoder = torch.nn.Sequential(layers)
        encoder.register_buffer('calls', torch.tensor(0))
        sample = torch.ones(1, 4)
        expected = encoder(sample)
        originals = [p.detach() for p in encoder.parameters()]
        weights.enable_cuda_offload(self.pipe, 'cpu:0', 2)

        def transfer(module: torch.nn.Module, args: tuple) -> None:
            # Force distinct storage even when both devices are CPU.
            for p in module.parameters():
                p.data = p.data.clone()
            encoder.calls.data = encoder.calls + 1

        transfer_hook = layers.register_forward_pre_hook(transfer)
        with torch.no_grad():
            for _ in range(2):
                self.assertTrue(torch.equal(encoder(sample), expected))
                for p, original in zip(encoder.parameters(), originals):
                    self.assertEqual(p.data_ptr(), original.data_ptr())
            with patch.object(layers[1], 'forward', side_effect=LLMRequestStopped):
                with self.assertRaises(LLMRequestStopped):
                    encoder(sample)
            weights.remove_block_offload(self.pipe)
            for p, original in zip(encoder.parameters(), originals):
                self.assertEqual(p.data_ptr(), original.data_ptr())
            self.assertEqual(encoder.calls.item(), 3)
            # A placement switch must leave the old CPU snapshots detached.
            transfer_hook.remove()
            layers[0].weight.data = layers[0].weight.clone()
            replacement = layers[0].weight.data_ptr()
            encoder(sample)
            self.assertEqual(layers[0].weight.data_ptr(), replacement)

    def test_cancel_with_only_encoder_split_recovers_whole_stage_weights(self) -> None:
        runtime = _QwenRuntime('cuda:0', self.pipe)
        runtime.place(True, len(self.pipe.transformer.transformer_blocks))
        stages = (self.pipe.transformer, self.vae)
        originals = [next(stage.parameters()).detach() for stage in stages]
        for stage, source in zip(stages, originals):
            next(stage.parameters()).data = source.clone()
        runtime.finish(interrupted=True)
        for stage, source in zip(stages, originals):
            self.assertEqual(next(stage.parameters()).data_ptr(), source.data_ptr())

    def test_switch_to_resident_releases_cpu_storage_before_hook_collection(self) -> None:
        from ballontranslator.modules.inpaint import qwen_image_weights as weights

        runtime = _QwenRuntime('cuda:0', self.pipe)
        self.pipe.components = dict(text_encoder=self.pipe.text_encoder, transformer=self.pipe.transformer, vae=self.vae)
        self.pipe.remove_all_hooks.side_effect = lambda: weights.QwenImage21Pipeline.remove_all_hooks(self.pipe)
        for blocks in (2, 0, 3, 1):
            with self.subTest(blocks=blocks):
                runtime.place(True, blocks)
                # A wrapper can survive removal in a reference cycle or an old traceback.
                retained = [m.forward for stage in self.pipe.components.values() for m in stage.modules()]
                retained.extend(runtime.stage_hooks)
                params = [next(stage.parameters()) for stage in self.pipe.components.values()]
                original = [weakref.ref(p.untyped_storage()) for p in params]
                runtime.place(False)
                # Simulate the resident transfer on a CPU-only runner.
                for p in params:
                    p.data = p.data.clone()
                self.assertTrue(all(storage() is None for storage in original))
                del retained

    def test_last_owner_releases_offloaded_weights_on_plain_unload(self) -> None:
        import torch
        from ballontranslator.modules.inpaint import qwen_image_weights as weights

        def load(*args: object) -> Mock:
            return Mock(text_encoder=torch.nn.Linear(4, 4), transformer=torch.nn.Linear(4, 4),
                        vae=torch.nn.Linear(4, 4))

        inpainter = INPAINTERS.resolve_module('qwen-image-2-1-turbo')
        draw, image = inpainter(), inpainter()
        with patch.object(weights, 'load_pipeline', side_effect=load):
            for module in (draw, image):
                module.moveToDevice('cuda:0')
                module.load_model()
        weight = weakref.ref(draw._runtime.pipeline.text_encoder.weight)
        draw.unload_model()
        self.assertIs(weight(), image._runtime.pipeline.text_encoder.weight)
        image.unload_model()
        self.assertIsNone(weight())

    def test_tiled_vae_transfers_each_stage_once_and_releases_it(self) -> None:
        import torch
        from ballontranslator.modules.inpaint import qwen_image_weights as weights

        with torch.no_grad():
            latents = self.vae.encode(self.sample).latent_dist.mode()
            reference = self.vae.decode(latents).sample
            weights.enable_cuda_offload(self.pipe, 'cpu:0', 2)
            for stage, operation, sample, expected in (
                (self.vae.encoder, self.vae.encode, self.sample, latents),
                (self.vae.decoder, self.vae.decode, latents, reference),
            ):
                with patch.object(stage, 'forward', wraps=stage.forward) as tile, \
                        patch.object(stage, 'to', wraps=stage.to) as load, \
                        patch.object(stage, 'cpu', wraps=stage.cpu) as release:
                    result = operation(sample, return_dict=False)[0]
                    if stage is self.vae.encoder:
                        result = result.mode()
                    self.assertTrue(torch.equal(result, expected))
                    self.assertGreater(tile.call_count, 1)
                    load.assert_called_once()
                    release.assert_called_once()

    def test_decode_oom_retries_only_the_vae_and_resets_on_placement_change(self) -> None:
        import torch
        from ballontranslator.modules.inpaint import qwen_image_weights as weights

        with torch.no_grad():
            latents = self.vae.encode(self.sample).latent_dist.mode()
            reference = self.vae.decode(latents).sample
            weights.enable_cuda_offload(self.pipe, 'cpu:0', 2)
            with patch.object(self.vae.decoder, 'to', side_effect=torch.cuda.OutOfMemoryError):
                self.assertTrue(torch.equal(self.vae.decode(latents).sample, reference))
                self.assertTrue(torch.equal(self.vae.decode(latents).sample, reference))
            weights.remove_block_offload(self.pipe)
            weights.enable_cuda_offload(self.pipe, 'cpu:0', 2)
            with patch.object(self.vae.decoder, 'cpu', wraps=self.vae.decoder.cpu) as release:
                self.assertTrue(torch.equal(self.vae.decode(latents).sample, reference))
                release.assert_called_once()


class QwenImageInpaintTest(unittest.TestCase):
    def setUp(self) -> None:
        self.module = INPAINTERS.resolve_module('qwen-image-2-1-turbo')()
        self.pipe = Mock()
        self.module._runtime = _QwenRuntime(self.module.device, self.pipe)

        self.weights = SimpleNamespace(load_pipeline=Mock(), enable_cuda_offload=Mock(return_value=()))
        modules = patch.dict(sys.modules, {'ballontranslator.modules.inpaint.qwen_image_weights': self.weights})
        modules.start()
        self.addCleanup(modules.stop)

    def test_cuda_load_edits_and_reload_reuse_one_weight_thread(self) -> None:
        draw = type(self.module)()
        draw.moveToDevice('cuda')
        threads = []

        def edit(**kwargs: object) -> SimpleNamespace:
            threads.append(current_thread())
            return SimpleNamespace(images=[Image.new('RGB', (32, 32))])

        def load(path: object, device: str) -> Mock:
            threads.append(current_thread())
            return Mock(side_effect=edit)

        self.weights.load_pipeline.side_effect = load
        for _ in range(2):
            draw.load_model()
            # Each rectangle can arrive from a different, short-lived Qt worker.
            for _ in range(2):
                with ThreadPoolExecutor(max_workers=1) as worker:
                    worker.submit(draw.generate_image, None, 'Recolor').result(timeout=5)
            draw.unload_model()
        self.assertEqual(len(threads), 6)
        self.assertNotIn(current_thread(), threads)
        self.assertEqual(len(set(threads)), 1)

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
        self.weights.load_pipeline.return_value = pipe
        draw.load_model()
        with ThreadPoolExecutor(max_workers=2) as workers:
            first = workers.submit(draw.generate_image, None, 'first')
            try:
                self.assertTrue(running.wait(5))
                image.updateParam('low vram mode', False)
                image.load_model()
                runtime = weakref.ref(image._runtime)
                self.weights.load_pipeline.assert_called_once()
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
        self.weights.enable_cuda_offload.assert_called_once_with(pipe, 'cuda', 0)

        self.module.updateParam('low vram mode', False)
        pipe.remove_all_hooks.assert_not_called()
        self.module.generate_image(None, 'Draw a star')
        self.module.generate_image(None, 'Draw a star')
        pipe.remove_all_hooks.assert_called_once_with()
        pipe.to.assert_called_once_with('cuda')
        self.module.updateParam('low vram mode', True)
        self.module.generate_image(None, 'Draw a star')
        self.assertEqual(self.weights.enable_cuda_offload.call_count, 2)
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

    def test_large_padding_merges_only_windows_that_need_no_extra_area(self) -> None:
        image = np.zeros((1200, 1200, 3), np.uint8)
        padding = QwenPadding(minimum=768, maximum=768)
        self.pipe.side_effect = lambda image, **_: SimpleNamespace(images=[Image.new('RGB', image.size, 'white')])
        # The central blocks both see the full page. The corner block fits
        # entirely inside that crop, regardless of processing order.
        for positions, calls in (((600, 700, 80), 1), ((80, 700, 600), 1), ((400, 800), 2)):
            with self.subTest(positions=positions):
                mask = np.zeros(image.shape[:2], np.uint8)
                blocks = []
                for pos in positions:
                    mask[pos:pos + 7, pos:pos + 7] = 255
                    blocks.append(TextBlock(xyxy=[pos, pos, pos + 7, pos + 7]))
                self.pipe.reset_mock()
                with patch.object(pcfg.module, 'filter_mask_by_bboxes', False):
                    result = self.module.inpaint(image, mask.copy(), blocks, prompt='Fill', qwen_padding=padding)
                self.assertEqual(self.pipe.call_count, calls)
                np.testing.assert_array_equal(result[mask == 0], 0)
                centers = np.asarray(positions) + 3
                np.testing.assert_array_equal(result[centers, centers], 255)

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
