"""Prompted comic cleanup using Qwen-Image 2.1 Turbo."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cache
from pathlib import Path
from threading import Event, Lock
from typing import TYPE_CHECKING, NamedTuple, TypeVar
from weakref import WeakValueDictionary

import cv2
import numpy as np
from PIL import Image

from .base import InpainterBase, register_inpainter
from .qwen_placement import QwenPlacement
from ..base import DEVICE_SELECTOR
from ..exceptions import LLMRequestStopped
from ballontranslator.utils.imgproc_utils import qwen_inpaint_window
from ballontranslator.utils.shared import ON_WINDOWS
from ballontranslator.utils.textblock import TextBlock


if TYPE_CHECKING:
    from accelerate.hooks import UserCpuOffloadHook
    from diffusers import QwenImage21Pipeline


MODEL_DIR = 'data/models/qwen-image-2.1-turbo'
DEFAULT_PROMPT = (
    'Remove all the text, including dialogue, sound effects, and handwritten notes. '
    'Leave speech bubbles empty and keep everything else exactly the same.'
)


def _edit_windows(mask: np.ndarray, blocks: list[TextBlock] | None, *,
                  brush_margin: int | None = None,
                  selection_rect: tuple[int, int, int, int] | None = None) -> Iterator[tuple[tuple[slice, slice], np.ndarray]]:
    """Use the drawn rectangle as one view, or group nearby brush marks by context.

    >>> mask = np.eye(4, dtype=np.uint8)
    >>> int(sum(owned.sum() for _, owned in _edit_windows(mask, None)))
    4
    >>> sparse = np.zeros((20, 20), dtype=np.uint8)
    >>> sparse[8, 8] = 1
    >>> region, owned = next(_edit_windows(sparse, None, brush_margin=2, selection_rect=(4, 4, 10, 10)))
    >>> owned.shape, int(owned.sum())
    ((10, 10), 1)
    """
    h, w = mask.shape
    if selection_rect is not None:
        left, top, right, bottom = qwen_inpaint_window(selection_rect, w, h, brush_margin=brush_margin)
        region = np.s_[top:bottom, left:right]
        if cv2.countNonZero(mask[region]):
            yield region, mask[region] != 0
        return
    if not blocks:
        # A solid rectangle is one component. We can also skip labeling when
        # even a single brush pixel's margin covers the entire source window.
        x, y, width, height = cv2.boundingRect(mask)
        if not width:
            return
        shared_view = brush_margin is not None and 2 * brush_margin + 1 >= max(w, h)
        if shared_view or cv2.countNonZero(mask[y:y + height, x:x + width]) == width * height:
            left, top, right, bottom = qwen_inpaint_window(
                (x, y, x + width, y + height), w, h, brush_margin=brush_margin,
            )
            region = np.s_[top:bottom, left:right]
            yield region, mask[region] != 0
            return
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    remaining = set(range(1, count))
    groups = []
    # Group glyphs within each supplied block before merging context windows.
    for block in blocks or ():
        left, top, right, bottom = map(int, block.xyxy)
        crop = labels[max(0, top):max(0, bottom), max(0, left):max(0, right)]
        members = remaining.intersection(np.unique(crop))
        if members:
            remaining.difference_update(members)
            groups.append(sorted(members))
    groups.extend([label] for label in sorted(remaining))
    merged = []
    for members in groups:
        left, top, width, height = stats[members, :4].T
        bounds = (int(left.min()), int(top.min()), int((left + width).max()), int((top + height).max()))
        x, y, r, b = qwen_inpaint_window(bounds, w, h, brush_margin=brush_margin)
        smallest_view = (r - x) * (b - y)
        i = 0
        while i < len(merged):
            xx, yy, rr, bb, others, other_smallest = merged[i]
            smallest = min(smallest_view, other_smallest)
            if brush_margin is not None and (x, y, r, b) == (xx, yy, rr, bb):
                # Keep an existing identical redraw in its original position.
                others.extend(members)
                merged[i] = (x, y, r, b, others, smallest)
                break
            union = min(x, xx), min(y, yy), max(r, rr), max(b, bb)
            area = (union[2] - union[0]) * (union[3] - union[1])
            # Above the usual limit, allow a brush group at most 12.5% more
            # area than its smallest original view, even after repeated merges.
            near_duplicate = brush_margin is not None and 8 * area <= 9 * smallest
            if x < rr and xx < r and y < bb and yy < b and (area <= 1024**2 or near_duplicate):
                x, y, r, b = union
                smallest_view = smallest
                others.extend(members)
                members = others
                merged.pop(i)
                i = 0
            else:
                i += 1
        else:
            merged.append((x, y, r, b, members, smallest_view))
    for x, y, r, b, members, _ in merged:
        yield np.s_[y:b, x:r], np.isin(labels[y:b, x:r], members)


class _CleanupColorFit(NamedTuple):
    """Global RGB fit and valid reference pixels shared by all tiles of one redraw."""

    samples: np.ndarray
    matrix: np.ndarray
    offset: np.ndarray
    center: np.ndarray | None  # The wide affine fit has no centering term.

    @property
    def sigma(self) -> int:
        return 24 if self.center is None else 12

    def match_region(self, original: np.ndarray, edited: np.ndarray, region: tuple[slice, slice]) -> np.ndarray:
        pixels = edited[region].astype(np.float32)
        if self.center is None:
            matched = np.clip(np.floor(pixels @ self.matrix + self.offset + 0.5), 0, 255).astype(np.float32)
            min_weight, border = 0.001, cv2.BORDER_REPLICATE
        else:
            shift = (pixels - self.center) @ self.matrix + self.offset
            matched = pixels + np.clip(shift, -32, 32)
            min_weight, border = 0.03, cv2.BORDER_DEFAULT

        # Extend local residuals into the selection. Keep the global fit where
        # the surrounding artwork has negligible weight.
        samples = self.samples[region]
        weights = cv2.GaussianBlur(samples.astype(np.float32), (0, 0), self.sigma, borderType=border)
        residual = cv2.GaussianBlur((original[region] - matched) * samples[..., None], (0, 0),
                                    self.sigma, borderType=border)
        local = residual / np.maximum(weights[..., None], min_weight)
        if self.center is None:
            # The wide fit rounds its residual separately, including half-level ties.
            local = np.floor(local.astype(np.float64) + 0.5)
        return np.clip(matched + local, 0, 255)


def _fit_cleanup_colors(original: np.ndarray, edited: np.ndarray, mask: np.ndarray,
                        wide: bool) -> _CleanupColorFit | None:
    """Fit every valid reference pixel while bounding the double-precision working set.

    >>> paper = np.full((16, 16, 3), 125, dtype=np.uint8)
    >>> fit = _fit_cleanup_colors(paper, paper - 8, np.zeros((16, 16), np.uint8), False)
    >>> fit.match_region(paper, paper - 8, np.s_[:, :])[8, 8].tolist()
    [125.0, 125.0, 125.0]
    """
    samples = 1 - mask
    if wide:
        cv2.erode(samples, np.ones((17, 17), np.uint8), dst=samples)
    # Summing the matrix products across stripes gives every tile the same
    # color fit, even when its reference pixels are far outside the tile.
    normal = np.zeros((4, 4), np.float64)
    target = np.zeros((4, 3), np.float64)
    rows = max(1, 65536 // mask.shape[1])
    for top in range(0, mask.shape[0], rows):
        stripe = slice(top, top + rows)
        valid = samples[stripe]
        diff = cv2.absdiff(original[stripe], edited[stripe])
        valid &= cv2.inRange(diff, (0, 0, 0), (32, 32, 32))
        selected = valid.view(np.bool_)
        count = cv2.countNonZero(valid)
        if count:
            features = np.ones((count, 4), np.float64)
            features[:, :3] = edited[stripe][selected]
            normal += features.T @ features
            target += features.T @ original[stripe][selected].astype(np.float64)

    count = normal[3, 3]
    if count == 0:
        return None
    if wide:
        ridge = 1e-4 * normal.trace() / 4
        transform = np.linalg.solve(normal + ridge * np.eye(4), target + ridge * np.eye(4, 3))
        return _CleanupColorFit(samples, transform[:3], transform[3], None)

    # Recover the centered residual fit from the RGB sums and cross-products.
    totals = normal[3, :3]
    center = totals / count
    offset = (target[3] - totals) / count
    covariance = normal[:3, :3] - np.outer(totals, center)
    cross = target[:3] - normal[:3, :3] - np.outer(totals, offset)
    ridge = max(1.0, 1e-4 * covariance.trace())
    slopes = np.linalg.solve(covariance + ridge * np.eye(3), cross)
    return _CleanupColorFit(samples, slopes.astype(np.float32), offset.astype(np.float32), center.astype(np.float32))


def _align_at_mask_edge(original: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Align the redraw using retained artwork within four pixels of the seam.

    >>> flat = np.zeros((16, 16, 3), np.uint8)
    >>> _align_at_mask_edge(flat, flat, np.eye(16, dtype=np.uint8)) is flat
    True
    """
    # OpenCV remap/warpAffine use signed 16-bit coordinates. Very long comic
    # strips can still be color-matched and feathered at their original size.
    if max(mask.shape) >= np.iinfo(np.int16).max:
        return edited
    ring = cv2.dilate(mask, np.ones((9, 9), np.uint8)) - mask
    y, x = np.nonzero(ring)
    if len(y) < 16:
        return edited
    # Bound the translation search even on a page full of disconnected glyphs.
    stride = (len(y) + 4095) // 4096
    y, x = y[::stride], x[::stride]
    reference = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)[y, x].astype(np.float32)
    if reference.std() < 4:
        return edited

    gray = cv2.cvtColor(edited, cv2.COLOR_RGB2GRAY)
    baseline = np.abs(gray[y, x] - reference).mean()
    if baseline == 0:
        return edited
    offsets = np.arange(-4, 5)[:, None]
    rows = np.clip(y + offsets, 0, gray.shape[0] - 1)
    cols = np.clip(x + offsets, 0, gray.shape[1] - 1)
    errors = np.array([[np.abs(gray[row, col] - reference).mean() for col in cols] for row in rows])
    # Prefer the smallest shift when e.g. a vertical line cannot resolve motion along it.
    iy, ix = min(zip(*np.where(errors == errors.min())), key=lambda p: (p[0] - 4)**2 + (p[1] - 4)**2)

    def subpixel(profile: np.ndarray, index: int) -> float:
        shift = float(index - 4)
        if profile[index] > 0 and 0 < index < len(profile) - 1:
            left, middle, right = profile[index - 1:index + 2]
            curvature = left + right - 2 * middle
            if curvature > 0:
                shift += float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
        return shift

    dx, dy = subpixel(errors[iy], ix), subpixel(errors[:, ix], iy)
    # Verify the actual fractional shift before resampling the RGB artwork.
    samples = cv2.remap(gray, (x + dx).astype(np.float32)[:, None], (y + dy).astype(np.float32)[:, None],
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if np.abs(samples[:, 0] - reference).mean() >= 0.9 * baseline:
        return edited
    motion = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(edited, motion, gray.shape[::-1], borderMode=cv2.BORDER_REPLICATE)


def _stroke_coverage(mask: np.ndarray, short_side: int) -> np.ndarray:
    """Feather inward and let even a one-pixel stroke receive the full edit."""
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # A stroke spanning a narrow reference is no thicker than its short side,
    # even when a tile has no background pixels of its own.
    np.minimum(distance, short_side, out=distance)
    coverage = 1 - np.exp(-0.5 * np.square(distance / 1.5))
    peak = cv2.dilate(coverage, np.ones((7, 7), np.uint8))
    return coverage / np.maximum(peak, 1e-6)


def _composite(original: np.ndarray, edited: np.ndarray, masked: np.ndarray,
               cleanup: bool, *, wide: bool = False) -> np.ndarray:
    """Align and fit the full reference, then blend only tiles containing painted pixels.

    >>> paper = np.zeros((12, 12, 3), np.uint8)
    >>> _composite(paper, paper + 80, np.eye(12, dtype=bool), False)[4, 4].tolist()
    [80, 80, 80]
    """
    if masked.all():
        return edited
    mask = np.asarray(masked, dtype=bool).view(np.uint8)
    x, y, width, height = cv2.boundingRect(mask)
    result = original.copy()
    if not width:
        return result
    edited = _align_at_mask_edge(original, edited, mask)
    fit = _fit_cleanup_colors(original, edited, mask, wide) if cleanup else None
    # OpenCV's float Gaussian spans four standard deviations on either side.
    # Without color correction 16px covers the saturated feather and its 3px peak filter.
    halo = 4 * fit.sigma if fit is not None else 16
    image_h, image_w = mask.shape
    tile_size = 512
    for top in range(y, y + height, tile_size):
        bottom = min(top + tile_size, y + height)
        for left in range(x, x + width, tile_size):
            right = min(left + tile_size, x + width)
            core = np.s_[top:bottom, left:right]
            if not cv2.countNonZero(mask[core]):
                continue
            x0, y0 = max(0, left - halo), max(0, top - halo)
            region = np.s_[y0:min(bottom + halo, image_h), x0:min(right + halo, image_w)]
            inner = np.s_[top - y0:bottom - y0, left - x0:right - x0]
            corrected = fit.match_region(original, edited, region)[inner] if fit is not None else edited[core]
            alpha = _stroke_coverage(mask[region], min(image_h, image_w))[inner]
            source = original[core]
            result[core] = np.rint(source + alpha[..., None] * (corrected.astype(np.float32, copy=False) - source))
    return result


_T = TypeVar('_T')


@cache
def _cuda_worker(device: str) -> ThreadPoolExecutor:
    # Reuse the same native thread across edits and model reloads. Windows can
    # otherwise retain several GiB of CPU tensor allocations per retired thread.
    # The executor lives for the process lifetime. Runtimes own the weights.
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'Qwen-{device}')


def _run_on_weight_thread(device: str, work: Callable[[], _T]) -> _T:
    if ON_WINDOWS and device.split(':', 1)[0] == 'cuda':
        return _cuda_worker(device).submit(work).result()
    return work()


class _QwenRuntime:
    """One set of weights and mutable Diffusers hooks for each active device.

    >>> from unittest.mock import Mock
    >>> runtime = _QwenRuntime('cpu', Mock())
    >>> runtime.place(False, 4)
    >>> runtime.blocks, runtime.offload
    (0, False)
    """

    def __init__(self, device: str, pipeline: QwenImage21Pipeline) -> None:
        self.device = device
        self.pipeline = pipeline
        self.lock = Lock()
        self.offload: bool | None = None
        self.blocks = 0
        self.stage_hooks: tuple[UserCpuOffloadHook, ...] = ()

    def _clear_blocks(self) -> None:
        from .qwen_image_weights import remove_block_offload

        remove_block_offload(self.pipeline)
        self.stage_hooks = ()
        self.blocks = 0
        self.offload = None

    def place(self, low_vram: bool, blocks: int = 0) -> None:
        backend = self.device.split(':')[0]
        blocks = blocks if backend == 'cuda' else 0
        offload = bool(blocks) or low_vram and backend in {'cuda', 'mps', 'xpu'}
        if self.offload == offload and self.blocks == blocks:
            return
        if self.blocks:
            self._clear_blocks()
        self.offload = None  # Allow a retry after a partial transfer.
        if blocks:
            from .qwen_image_weights import enable_block_offload

            self.blocks = blocks
            try:
                self.stage_hooks = enable_block_offload(self.pipeline, self.device, blocks)
            except Exception:
                self._clear_blocks()
                raise
        elif offload:
            self.pipeline.enable_model_cpu_offload(device=self.device)
        else:
            self.pipeline.remove_all_hooks()
            self.pipeline.to(self.device)
        self.offload = offload

    def finish(self, *, interrupted: bool = False) -> None:
        if interrupted:
            if self.blocks:
                self._clear_blocks()
            else:
                self.pipeline.maybe_free_model_hooks()
        elif self.blocks:
            import torch

            for hook in self.stage_hooks:
                hook.offload()
            # Return unused CUDA reservations between brush strokes.
            torch.cuda.empty_cache()


# Draw and Image have independent prompts and stop events. Only live module
# instances own weights, so closing the last owner still releases the pipeline.
_runtimes: WeakValueDictionary[str, _QwenRuntime] = WeakValueDictionary()
_load_lock = Lock()


@register_inpainter('qwen-image-2-1-turbo')
class QwenImageTurboInpainter(InpainterBase):
    """Generate Image effects and redraw masked artwork with the local Turbo pipeline.

    >>> QwenImageTurboInpainter.promptable_inpainter
    True
    """

    promptable_inpainter = True
    inpaint_by_block = False
    dependencies = ['torch', 'torchvision', 'diffusers>=0.41.0', 'transformers>=5.17,<6',
                    'gguf>=0.18', 'safetensors', 'accelerate>=1.0']
    params = {
        'device': DEVICE_SELECTOR(),
        'prompt': {'value': DEFAULT_PROMPT},
        'wide color correction': {
            'type': 'checkbox', 'value': False, 'display_name': 'Wide Color Correction',
            'description': 'Match text cleanup to a wider area of surrounding artwork.',
        },
        'low vram mode': {
            'type': 'checkbox', 'value': True, 'display_name': 'Low VRAM Mode',
            'description': 'Offload pipeline components to CPU between stages to reduce GPU memory use.',
        },
        'gpu blocks': {
            'type': 'int_slider', 'value': 0, 'minimum': 0, 'maximum': 32, 'zero_is_default': True,
            'display_name': 'GPU blocks',
            'description': 'Default follows Low VRAM Mode. On CUDA, 32 splits only the input encoder. '
                           'Lower values also split the generation model to save more VRAM.',
        },
    }
    _load_model_keys = {'_runtime'}
    download_file_list = [
        {'url': 'https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/resolve/bd53e520a64472adaff780da0b2f2d7eb1605e30/qwen-image-2.1-turbo-Q4_K_M.gguf',
         'files': MODEL_DIR + '/qwen-image-2.1-turbo-Q4_K_M.gguf'},
        {'url': 'https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/aacf31a6d48e707f352ecba714cee0680da3479b/vae/qwen_image_2.1_vae_bf16.safetensors',
         'files': MODEL_DIR + '/qwen_image_2.1_vae_bf16.safetensors'},
        {'url': 'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/',
         'files': ['Qwen3VL-8B-Instruct-Q4_K_M.gguf', 'mmproj-Qwen3VL-8B-Instruct-F16.gguf'],
         'concatenate_url_filename': 1, 'save_dir': MODEL_DIR},
        {'url': 'https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/resolve/fc13ba1986fcb905854dc8de2f52eee395f49b5b/',
         'files': ['model_index.json', 'scheduler/scheduler_config.json', 'text_encoder/config.json',
                   'transformer/config.json', 'vae/config.json', 'processor/tokenizer.json',
                   'processor/tokenizer_config.json', 'processor/chat_template.jinja',
                   'processor/processor_config.json'],
         'concatenate_url_filename': 1, 'save_dir': MODEL_DIR},
    ]

    def __init__(self, **params) -> None:
        self.params = deepcopy(type(self).params)
        super().__init__(**params)
        self.device = self.get_param_value('device')
        self.stop_event: Event | None = None
        self._runtime: _QwenRuntime | None = None

    def _load_model(self) -> None:
        from .qwen_image_weights import load_pipeline

        device = self.device
        with _load_lock:
            runtime = _runtimes.get(device)
            if runtime is None:
                placement = QwenPlacement.capture(self.params)

                def load() -> _QwenRuntime:
                    loaded = _QwenRuntime(device, load_pipeline(Path(MODEL_DIR), device))
                    loaded.place(*placement)
                    return loaded

                runtime = _run_on_weight_thread(device, load)
                _runtimes[device] = runtime
            self._runtime = runtime

    def set_stop_event(self, event: Event) -> None:
        self.stop_event = event

    def _check_stop(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise LLMRequestStopped()

    def generate_image(self, image: np.ndarray | None, prompt: str) -> np.ndarray:
        """Run a single edit, or text-to-image when an Image card has no context."""
        self._check_stop()
        placement = QwenPlacement.capture(self.params)
        if self._runtime is not None and self._runtime.device != self.device:
            # The new device can require a different checkpoint dtype.
            self.unload_model(empty_cache=True)
        if self._runtime is None:
            with placement.activate():
                self.load_model()
        runtime = self._runtime
        self._check_stop()
        source = None if image is None else Image.fromarray(image)
        side = 1024
        if source is not None:
            # Thin selections may otherwise round one side to zero on the 32px grid.
            w, h = source.size
            pad_w = max(32, w, math.ceil(h / 1024)) - w
            pad_h = max(32, h, math.ceil(w / 1024)) - h
            if pad_w or pad_h:
                source = Image.fromarray(np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge'))
            side = min(1024, round(math.sqrt(source.width * source.height)))

        def on_step_end(pipe, step, timestep, tensors):
            self._check_stop()
            return tensors

        def redraw() -> Image.Image:
            self._check_stop()
            runtime.place(*placement)
            try:
                edited = runtime.pipeline(
                    image=source, prompt=prompt, output_resolution=side,
                    callback_on_step_end=on_step_end,
                ).images[0]
            except Exception:
                # An interrupted step bypasses Diffusers' normal end-of-call offload.
                runtime.finish(interrupted=True)
                raise
            runtime.finish()
            return edited

        # Wait outside the worker so an Image card can cancel even during another edit.
        while not runtime.lock.acquire(timeout=0.1):
            self._check_stop()
        try:
            result = _run_on_weight_thread(runtime.device, redraw)
        finally:
            runtime.lock.release()
        self._check_stop()
        if source is not None:
            if result.size != source.size:
                result = result.resize(source.size, Image.Resampling.LANCZOS)
            if pad_w or pad_h:
                result = result.crop((0, 0, w, h))
        return np.array(result)

    def inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: list[TextBlock] | None = None,
                check_need_inpaint: bool = False, **kwargs: object) -> np.ndarray:
        # The base path can load weights and retry on OOM before or between windows.
        with QwenPlacement.capture(self.params).activate():
            return super().inpaint(img, mask, textblock_list, check_need_inpaint, **kwargs)

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: list[TextBlock] | None = None,
                 *, prompt: str | None = None, brush_margin: int | None = None,
                 selection_rect: tuple[int, int, int, int] | None = None) -> np.ndarray:
        result = img.copy()
        instruction = prompt or self.get_param_value('prompt') or DEFAULT_PROMPT
        cleanup = instruction.strip() == DEFAULT_PROMPT
        wide = self.get_param_value('wide color correction')
        for region, owned in _edit_windows((mask > 127).view(np.uint8), textblock_list,
                                           brush_margin=brush_margin, selection_rect=selection_rect):
            window = result[region]
            edited = self.generate_image(window, instruction)[..., :3]
            result[region] = _composite(window, edited, owned, cleanup=cleanup, wide=wide)
        return result

    def moveToDevice(self, device: str, precision: str | None = None) -> None:
        self.device = device

    def updateParam(self, param_key: str, param_content: object) -> None:
        if param_key == 'gpu blocks' and (type(param_content) is not int or not 0 <= param_content <= 32):
            raise ValueError('GPU blocks must be an integer from 0 to 32.')
        super().updateParam(param_key, param_content)
        if param_key == 'device':
            self.moveToDevice(self.get_param_value('device'))
