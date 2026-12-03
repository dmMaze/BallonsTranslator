"""Qwen-Image 2.1 Turbo inpainting, Koharu's redraw ported to BallonsTranslator.

Koharu cleans a page with an edit model in *windows*: each lettering is shown
to the model whole, with 256 px of artwork around it, and each is redrawn
once. What comes back is registered against the artwork around it (a
sub-pixel shift measured from the seam), tone-matched to the window away from
the mask, and blended in through a feathered mask, which is why the fill has
neither a colour cast nor an offset. This module keeps that pipeline and
swaps only the plumbing: the model runs on stable-diffusion.cpp, the same
ggml build and weights Koharu ships, through :mod:`sd_cpp`.

Koharu's sources, pinned at commit ``dcca364``:

* ``crates/koharu-pipeline/src/stages/inpaint/windows.rs`` — window planning
* ``crates/koharu-pipeline/src/stages/inpaint/redraw.rs`` — per-window redraw
* ``crates/koharu-pipeline/src/stages/inpaint/composite.rs`` — register, feather
* ``crates/koharu-pipeline/src/stages/inpaint/tone.rs`` — colour matching
* ``crates/koharu-ml/src/qwen_image/mod.rs`` — prompt, sigmas, output size

Example:
    >>> regions = [(10, 10, 60, 60)]
    >>> windows = plan_windows(regions, 200, 200)
    >>> windows[0][0]
    (0, 0, 200, 200)
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from ballontranslator.utils import shared
from ..exceptions import LLMRequestStopped
from ..textdetector import TextBlock
from . import sd_cpp
from .base import InpainterBase, register_inpainter

Rect = Tuple[int, int, int, int]

# The artwork around a lettering the model sees, in page pixels.
CONTEXT = 256
# The most pixels windows merge into, from koharu's `MOST`.
MOST = 1 << 20
# Pixels either way the redrawn window's shift is searched.
SEARCH = 4
# Below this relative drop in seam energy a shift is noise and is refused.
MIN_GAIN = 0.10
# How far apart a redrawn colour may be from the original's away from the mask
# and still count as artwork the edit kept.
CLEAR = 8
DRIFT = 32
SPREAD = 24.0
# Width of the blend across the mask's contour; above ~2 px thin line art
# washes out.
FEATHER = 1.5
# Pixels outside the contour the seam's quadratic extrapolation reads.
OUTSIDE = 3

# Koharu's default cleanup prompt, which Qwen-Image 2.1 Turbo answers with the
# lettering removed and the artwork under it kept.
DEFAULT_PROMPT = (
    'Remove all the text, including dialogue, sound effects, and handwritten '
    'notes. Leave speech bubbles empty and keep everything else exactly the same.'
)

MODEL_DIR = 'data/models/qwen-image-2.1-turbo'
RUNTIME_DIR = 'data/models/sdcpp'


@register_inpainter('qwen-image-2-1-turbo')
class QwenImageTurboInpainter(InpainterBase):
    """Lettering removed by Qwen-Image 2.1 Turbo, window by window.

    The pipeline hands over a page, its mask and the text blocks; the drawing
    panel hands over a brushed mask or a drawn rectangle. Each area is redrawn
    in its own window with context around it: a text block's own box (a
    polygon when the detector reports one), a brushed mask, or the rectangle a
    box repair declares.

    Example:
        >>> inpainter = QwenImageTurboInpainter()
        >>> inpainter.name
        'qwen-image-2-1-turbo'
        >>> inpainter.repair_area
        'box'
    """

    dependencies: List[str] = []
    # Windows are planned here, so the block-by-block crop would only chop the
    # context the model reads.
    inpaint_by_block = False
    # A drawn rectangle is an area to repair whole, not a hint to a mask.
    repair_area = 'box'

    params: Dict = {
        'repair area': {
            'type': 'selector',
            'options': ['text box', 'mask'],
            'value': 'text box',
            'display_name': 'Repair Area',
            'description': (
                'Text box repairs each detected block\'s box, along its polygon when '
                'the detector gives one; mask repairs only the lettering mask.'
            ),
        },
        'device': {
            'type': 'selector',
            'options': ['auto', 'CUDA0', 'CPU'],
            'value': 'auto',
            'display_name': 'Device',
            'description': (
                'ggml backend device: auto picks the first GPU stable-diffusion.cpp lists.'
            ),
        },
        'max resolution': {
            'type': 'selector',
            'options': [512, 768, 1024, 1280, 1536],
            'value': 1024,
            'display_name': 'Max Resolution',
            'description': (
                'The window is drawn at this side in pixels, then scaled back to page size.'
            ),
        },
        'prompt': {
            'value': DEFAULT_PROMPT,
            'display_name': 'Prompt',
            'description': 'What the model is asked to do with each window.',
        },
        'seed': {
            'value': -1,
            'display_name': 'Seed',
            'description': 'Use -1 for a different draw on every run.',
        },
        'model dir': {
            'value': MODEL_DIR,
            'display_name': 'Model Directory',
            'description': 'Folder holding the denoiser, VAE and Qwen3-VL text encoder.',
        },
        'runtime dir': {
            'value': RUNTIME_DIR,
            'display_name': 'Runtime Directory',
            'description': (
                'Folder holding stable-diffusion.dll and the CUDA DLLs it needs.'
            ),
        },
        'description': (
            'Koharu\'s Qwen-Image 2.1 Turbo inpaint on stable-diffusion.cpp: '
            'windowed redraw, seam registration, tone matching and feathering.'
        ),
    }

    download_file_list = [
        {
            'url': 'https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/resolve/bd53e520a64472adaff780da0b2f2d7eb1605e30/qwen-image-2.1-turbo-Q4_K_M.gguf',
            'files': 'data/models/qwen-image-2.1-turbo/qwen-image-2.1-turbo-Q4_K_M.gguf',
        },
        {
            'url': 'https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/aacf31a6d48e707f352ecba714cee0680da3479b/vae/qwen_image_2.1_vae_bf16.safetensors',
            'files': 'data/models/qwen-image-2.1-turbo/qwen_image_2.1_vae_bf16.safetensors',
        },
        {
            'url': 'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/Qwen3VL-8B-Instruct-Q4_K_M.gguf',
            'files': 'data/models/qwen-image-2.1-turbo/Qwen3VL-8B-Instruct-Q4_K_M.gguf',
        },
        {
            'url': 'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/mmproj-Qwen3VL-8B-Instruct-F16.gguf',
            'files': 'data/models/qwen-image-2.1-turbo/mmproj-Qwen3VL-8B-Instruct-F16.gguf',
        },
    ]

    _load_model_keys = {'model'}

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.model: Optional[sd_cpp.QwenImageModel] = None
        self._stop_event = None
        # The drawing panel's prompt for the run under way, as Koharu's area
        # bar carries one; blank falls back to the module's own prompt.
        self._run_prompt = ''

    def set_stop_event(self, event) -> None:
        """Stop the draw under way, as the pipeline's Stop button asks."""

        self._stop_event = event

    def set_run_prompt(self, prompt: str) -> None:
        """Ask the next run for ``prompt`` instead of the configured one.

        The drawing panel's box selection keeps a prompt of its own, as
        Koharu's Generative Fill bar does; an empty one leaves the module's
        "prompt" parameter in charge.
        """

        self._run_prompt = (prompt or '').strip()

    def _load_model(self) -> None:
        device = self.get_param_value('device')
        try:
            self.model = sd_cpp.QwenImageModel.load_files(
                _resolve(self.get_param_value('runtime dir')),
                _resolve(self.get_param_value('model dir')),
                device=None if device == 'auto' else device,
            )
        except sd_cpp.SdCppError as error:
            raise RuntimeError(
                f'Qwen-Image 2.1 Turbo could not load: {error}. '
                'Run "python scripts/setup_qwen_inpaint.py" to install '
                'stable-diffusion.cpp and its CUDA DLLs, or point '
                '"Runtime Directory" at a folder that already holds them.'
            ) from error
        self.logger.info(f'Qwen-Image 2.1 Turbo ready: {self.model.describe()}')

    def _stopped(self) -> bool:
        return self._stop_event is not None and self._stop_event.is_set()

    def _inpaint(
        self,
        img: np.ndarray,
        mask: np.ndarray,
        textblock_list: List[TextBlock] = None,
        **kwargs: object,
    ) -> np.ndarray:
        page = np.ascontiguousarray(img[..., :3])
        height, width = page.shape[:2]
        boxes = _box_areas(textblock_list, width, height) if self._boxes() else []
        masked = None
        if mask is not None:
            masked = np.where(np.asarray(mask) > 127, 255, 0).astype(np.uint8)
            if not masked.any():
                masked = None
        if boxes:
            # The boxes are what the run repairs, so a text mask the detector
            # also produced is not consulted.
            regions = boxes
        elif masked is not None:
            regions = [(rect, None) for rect in _mask_regions(masked, width, height)]
        else:
            return page.copy()
        if not regions:
            return page.copy()

        redrawn = page.copy()
        for (x0, y0, x1, y1), held in plan_windows([rect for rect, _ in regions], width, height):
            if self._stopped():
                raise LLMRequestStopped()
            area = _area_mask(
                (y1 - y0, x1 - x0),
                [regions[index] for index in held],
                (x0, y0),
                None if boxes else masked[y0:y1, x0:x1],
            )
            if not area.any():
                continue
            self.logger.info(f'Repairing window {x1 - x0}x{y1 - y0} at ({x0}, {y0})')
            edited = self._redraw(redrawn[y0:y1, x0:x1], area)
            redrawn[y0:y1, x0:x1] = paste(redrawn[y0:y1, x0:x1], edited, area)
        return redrawn

    def _boxes(self) -> bool:
        """Whether a run repairs each text block's box rather than its mask."""

        return self.get_param_value('repair area') == 'text box'

    def _redraw(self, window: np.ndarray, area: np.ndarray) -> np.ndarray:
        """``window`` redrawn by the model at its own size, tone matched."""

        prompt = (
            self._run_prompt
            or str(self.get_param_value('prompt')).strip()
            or DEFAULT_PROMPT
        )
        longest = int(self.get_param_value('max resolution'))
        side = int(round(min(math.sqrt(window.shape[0] * window.shape[1]), longest)))
        try:
            drawn = self.model.generate(
                prompt,
                [window],
                output_resolution=max(side, sd_cpp.MULTIPLE),
                seed=int(self.get_param_value('seed')),
                stop_event=self._stop_event,
            )
        except sd_cpp.GenerationCancelled as error:
            raise LLMRequestStopped() from error
        except sd_cpp.SdCppError as error:
            raise RuntimeError(f'Qwen-Image 2.1 Turbo failed: {error}') from error
        drawn = drawn[..., :3]
        if drawn.shape[:2] != window.shape[:2]:
            drawn = np.array(
                Image.fromarray(drawn).resize(
                    (window.shape[1], window.shape[0]), Image.Resampling.LANCZOS
                )
            )
        return tone_matched(window, drawn, area)


def _resolve(path: str) -> str:
    """``path`` as given, or relative to the program root as modules store them."""

    if not path or os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(shared.PROGRAM_PATH, path)


def _mask_regions(mask: np.ndarray, width: int, height: int) -> List[Rect]:
    """The blobs of a brushed mask, as the rectangles the windows plan by.

    Example:
        >>> mask = np.zeros((10, 20), np.uint8)
        >>> mask[2:6, 3:9] = 255
        >>> _mask_regions(mask, 20, 10)
        [(3, 2, 9, 6)]
    """

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rects = []
    for index in range(1, count):
        x, y, across, down, area = (int(value) for value in stats[index])
        if area <= 1 or across <= 0 or down <= 0:
            continue
        rects.append((x, y, min(width, x + across), min(height, y + down)))
    return rects


def _box_areas(
    textblock_list: Optional[Sequence[TextBlock]], width: int, height: int
) -> List[Tuple[Rect, Optional[np.ndarray]]]:
    """Each text block's own area: its outline when it has one, else its rect.

    A detector that reports rotated or polygonal text leaves the block's
    ``lines`` as quadrilaterals; their hull is the area the block covers, so a
    slanted block is repaired along its slant rather than through the corners
    of its bounding rectangle. A block of plain rectangles, or one switched to
    rectangular boxes, takes its ``xyxy``.

    Example:
        >>> _box_areas([TextBlock(xyxy=[5, 6, 30, 40])], 100, 100)
        [((5, 6, 30, 40), None)]
    """

    areas = []
    for block in textblock_list or []:
        polygon = _block_polygon(block)
        if polygon is None:
            x0, y0, x1, y1 = (int(round(value)) for value in block.xyxy)
            rect = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
        else:
            polygon = polygon.copy()
            polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
            rect = (
                int(polygon[:, 0].min()),
                int(polygon[:, 1].min()),
                int(polygon[:, 0].max()) + 1,
                int(polygon[:, 1].max()) + 1,
            )
        if rect[2] > rect[0] and rect[3] > rect[1]:
            areas.append((rect, polygon))
    return areas


def _block_polygon(block: TextBlock) -> Optional[np.ndarray]:
    """A block's outline, as the hull of its lines: ``Nx2`` int32 points."""

    lines = getattr(block, 'lines', None)
    if lines is None or len(lines) == 0:
        return None
    points = np.asarray(block.lines_array(), np.float32).reshape(-1, 2)
    if len(points) < 3:
        return None
    return cv2.convexHull(np.round(points).astype(np.int32)).reshape(-1, 2)


def plan_windows(regions: Sequence[Rect], width: int, height: int) -> List[Tuple[Rect, List[int]]]:
    """Each region's window, merged with the windows it overlaps.

    From koharu's ``windows::plan``: a window is its lettering grown by
    :data:`CONTEXT`, and windows that overlap merge while the result stays
    within :data:`MOST` pixels, so a lettering is redrawn exactly once.

    Example:
        >>> [window for window, _ in plan_windows([(0, 0, 10, 10)], 400, 400)]
        [(0, 0, 266, 266)]
    """

    page = (0, 0, width, height)
    windows = []
    for index, rect in enumerate(regions):
        lettering = _meet(rect, page)
        if lettering[2] <= lettering[0] or lettering[3] <= lettering[1]:
            continue
        grown = _meet(_grow(lettering, CONTEXT, CONTEXT), page)
        windows.append([page, _join(grown, lettering), [index]])

    merging = True
    while merging:
        merging = False
        for first in range(len(windows)):
            for second in range(first + 1, len(windows)):
                joined = _join(windows[first][1], windows[second][1])
                fits = _area(joined) <= MOST
                if windows[first][0] == windows[second][0] and _overlaps(
                    windows[first][1], windows[second][1]
                ) and fits:
                    windows[first][1] = joined
                    windows[first][2].extend(windows.pop(second)[2])
                    merging = True
                    break
            if merging:
                break

    planned = []
    for _limit, window, held in windows:
        if _area(window) <= 0:
            continue
        planned.append((window, list(held)))
    return planned


def _area_mask(
    size: Tuple[int, int],
    regions: Sequence[Tuple[Rect, Optional[np.ndarray]]],
    origin: Tuple[int, int],
    fallback: Optional[np.ndarray],
) -> np.ndarray:
    """Where a window's redraw is kept: its own areas, through ``fallback``.

    A box area is the whole rectangle or polygon; a brushed one is the mask
    inside it, so the brush still repairs only what it painted.

    Example:
        >>> mask = np.zeros((20, 20), np.uint8)
        >>> mask[5:10, 5:10] = 255
        >>> area = _area_mask((20, 20), [((2, 2, 15, 15), None)], (0, 0), mask)
        >>> int((area > 0).sum())
        25
    """

    down, across = size
    area = np.zeros((down, across), np.uint8)
    for rect, polygon in regions:
        if polygon is None:
            left = max(0, rect[0] - origin[0])
            top = max(0, rect[1] - origin[1])
            right = min(across, rect[2] - origin[0])
            bottom = min(down, rect[3] - origin[1])
            if right > left and bottom > top:
                area[top:bottom, left:right] = 255
        else:
            shifted = (polygon - np.asarray(origin)).astype(np.int32)
            cv2.fillPoly(area, [shifted], 255)
    if fallback is not None:
        area = np.where((area > 0) & (fallback > 0), 255, 0).astype(np.uint8)
    return area


def paste(window: np.ndarray, redrawn: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``redrawn`` laid into ``window`` where ``mask`` is set.

    The redraw is first moved to where the artwork around the mask says it
    belongs, then blended through a feathered mask, so placement error is
    spread over a pixel or two instead of cut into a step.

    Example:
        >>> base = np.zeros((64, 64, 3), np.uint8)
        >>> patch = np.full((64, 64, 3), 200, np.uint8)
        >>> mask = np.zeros((64, 64), np.uint8)
        >>> mask[16:48, 16:48] = 255
        >>> paste(base, patch, mask)[32, 32].tolist()
        [200, 200, 200]
        >>> paste(base, patch, mask)[0, 0].tolist()
        [0, 0, 0]
    """

    shift = register_shift(window, redrawn, mask)
    patch = redrawn if shift is None else shift_rgb(redrawn, shift[0], shift[1])
    return feather(window, patch, mask, FEATHER)


def register_shift(
    base: np.ndarray,
    comp: np.ndarray,
    mask: np.ndarray,
    radius: int = SEARCH,
    min_gain: float = MIN_GAIN,
) -> Optional[Tuple[float, float, float]]:
    """The sub-pixel shift putting ``comp`` where ``base`` is, or ``None``.

    The seam across the mask's contour is measured against a quadratic
    extrapolation of the artwork outside it, so a window that already
    continues the artwork measures no gain and is left exactly as it came.

    Example:
        >>> base = np.tile(np.arange(64, dtype=np.uint8) * 4, (16, 1))[..., None].repeat(3, 2)
        >>> mask = np.zeros((16, 64), np.uint8)
        >>> mask[:, 20:30] = 255
        >>> shift = register_shift(base, shift_rgb(base, 2.0, 0.0), mask)
        >>> round(shift[0] + 2.0, 1)
        0.0
    """

    before = seam_energy(base, comp, mask)
    if before <= np.finfo(float).eps:
        return None
    xs, ys, targets = _samples(_grey(base), mask)
    if len(xs) < 16:
        return None
    comp_grey = _grey(comp)
    least = before
    best = (0, 0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            energy = _step_at(comp_grey, xs, ys, targets, dx, dy)
            nearer = dx * dx + dy * dy < best[0] * best[0] + best[1] * best[1]
            if energy < least - 1e-9 or (energy <= least + 1e-9 and nearer):
                least = min(least, energy)
                best = (dx, dy)
    x, y = best
    center = _step_at(comp_grey, xs, ys, targets, x, y)
    across = _offset(
        _step_at(comp_grey, xs, ys, targets, x - 1, y),
        center,
        _step_at(comp_grey, xs, ys, targets, x + 1, y),
    )
    down = _offset(
        _step_at(comp_grey, xs, ys, targets, x, y - 1),
        center,
        _step_at(comp_grey, xs, ys, targets, x, y + 1),
    )
    gain = (before - center) / before
    if gain < min_gain:
        return None
    return (x + across, y + down, gain)


def seam_energy(base: np.ndarray, comp: np.ndarray, mask: np.ndarray) -> float:
    """Mean grey-level step across ``mask``'s contour between ``base`` and ``comp``."""

    xs, ys, targets = _samples(_grey(base), mask)
    return _step_at(_grey(comp), xs, ys, targets, 0, 0)


def shift_rgb(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """``image`` moved by ``dx``, ``dy`` pixels, sampled bilinearly."""

    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return image.copy()
    height, width = image.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    channels = [
        _bilinear(image[..., channel].astype(np.float32), grid_x - dx, grid_y - dy)
        for channel in range(3)
    ]
    return np.clip(np.round(np.dstack(channels)), 0, 255).astype(np.uint8)


def feather(base: np.ndarray, patch: np.ndarray, mask: np.ndarray, sigma: float = FEATHER) -> np.ndarray:
    """``patch`` laid over ``base`` through ``mask``, blurred by ``sigma`` pixels."""

    alpha = mask.astype(np.float32)
    if sigma > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
        alpha = np.clip(np.round(alpha), 0, 255)
    weight = (alpha / 255.0)[..., None]
    blended = base.astype(np.float32) * (1.0 - weight) + patch.astype(np.float32) * weight
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def tone_matched(original: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``edited``'s colours matched to ``original`` away from ``mask``.

    An edit model redraws the whole window and drifts its tone, so one colour
    transform is fitted where both should agree, and the original's local
    differences from it are spread across the mask; without it a fill pasted
    under a mask shows its seam.

    Example:
        >>> original = np.full((32, 32, 3), 90, np.uint8)
        >>> edited = np.full((32, 32, 3), 120, np.uint8)
        >>> mask = np.zeros((32, 32), np.uint8)
        >>> mask[12:20, 12:20] = 255
        >>> int(tone_matched(original, edited, mask)[16, 16, 0])
        90
    """

    near = cv2.dilate(mask, _square(CLEAR))
    drift = np.abs(original.astype(np.int16) - edited.astype(np.int16)).max(axis=2)
    kept = (near == 0) & (drift <= DRIFT)
    if not kept.any():
        return edited.copy()

    transform = _fit(original, edited, kept)
    features = _features(edited)
    fitted = features.reshape(-1, 4) @ transform
    global_tone = np.clip(np.floor(fitted.reshape(edited.shape) + 0.5), 0, 255)

    weight = cv2.GaussianBlur(
        kept.astype(np.float32), (0, 0), sigmaX=SPREAD, sigmaY=SPREAD, borderType=cv2.BORDER_REPLICATE
    )
    residual = np.where(
        kept[..., None],
        original.astype(np.float32) - global_tone.astype(np.float32),
        0.0,
    )
    residual = cv2.GaussianBlur(residual, (0, 0), sigmaX=SPREAD, sigmaY=SPREAD, borderType=cv2.BORDER_REPLICATE)
    matched = global_tone + residual / np.maximum(weight, 1e-3)[..., None]
    return np.clip(np.floor(matched + 0.5), 0, 255).astype(np.uint8)


def _fit(original: np.ndarray, edited: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """The affine colour transform taking ``edited`` to ``original`` on ``kept``."""

    features = _features(edited).reshape(-1, 4)[kept.reshape(-1)]
    targets = original.reshape(-1, 3)[kept.reshape(-1)].astype(np.float64)
    normal = features.T @ features
    target = features.T @ targets
    pull = 1e-4 * np.trace(normal) / 4.0
    normal = normal + np.eye(4) * pull
    target = target + np.eye(4, 3) * pull
    return np.linalg.solve(normal, target)


def _features(image: np.ndarray) -> np.ndarray:
    """Each pixel's channels and a constant, for the transform's offset."""

    height, width = image.shape[:2]
    features = np.empty((height, width, 4), np.float64)
    features[..., :3] = image[..., :3]
    features[..., 3] = 1.0
    return features


def _square(radius: int) -> np.ndarray:
    side = 2 * radius + 1
    return np.ones((side, side), np.uint8)


def _grey(image: np.ndarray) -> np.ndarray:
    rgb = image[..., :3].astype(np.float32)
    level = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(np.floor(level + 0.5), 0, 255).astype(np.float32)


def _samples(base: np.ndarray, mask: np.ndarray):
    """Contour pixels of ``mask``, with what the artwork outside predicts for them."""

    height, width = mask.shape
    inside = mask > 0
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    targets: List[np.ndarray] = []

    previous = np.concatenate([np.zeros((height, 1), bool), inside[:, :-1]], axis=1)
    rows, columns = np.where(inside != previous)
    if len(rows):
        edge = np.where(inside[rows, columns], columns, columns - 1)
        step = np.where(inside[rows, columns], -1, 1)
        found = _extrapolate(base, edge, rows, step, np.zeros_like(step))
        keep = found >= 0
        xs.append(edge[keep].astype(np.float32))
        ys.append(rows[keep].astype(np.float32))
        targets.append(found[keep])

    previous = np.concatenate([np.zeros((1, width), bool), inside[:-1, :]], axis=0)
    rows, columns = np.where(inside != previous)
    if len(rows):
        edge = np.where(inside[rows, columns], rows, rows - 1)
        step = np.where(inside[rows, columns], -1, 1)
        found = _extrapolate(base, columns, edge, np.zeros_like(step), step)
        keep = found >= 0
        xs.append(columns[keep].astype(np.float32))
        ys.append(edge[keep].astype(np.float32))
        targets.append(found[keep])

    if not xs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(targets)


def _extrapolate(base: np.ndarray, x: np.ndarray, y: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """The quadratic through the three pixels outside ``(x, y)``, or ``-1``."""

    height, width = base.shape

    def level(k: int) -> Tuple[np.ndarray, np.ndarray]:
        sample_x = x + dx * k
        sample_y = y + dy * k
        valid = (sample_x >= 0) & (sample_y >= 0) & (sample_x < width) & (sample_y < height)
        values = np.zeros(len(x), np.float32)
        values[valid] = base[
            np.clip(sample_y, 0, height - 1)[valid], np.clip(sample_x, 0, width - 1)[valid]
        ]
        return values, valid

    one, valid_one = level(1)
    two, valid_two = level(2)
    three, valid_three = level(OUTSIDE)
    valid = valid_one & valid_two & valid_three
    predicted = np.clip(3.0 * one - 3.0 * two + three, 0, 255)
    return np.where(valid, predicted, -1.0)


def _step_at(
    comp: np.ndarray, xs: np.ndarray, ys: np.ndarray, targets: np.ndarray, dx: float, dy: float
) -> float:
    """Mean step when ``comp`` is read ``dx``, ``dy`` pixels from where it lies."""

    if len(xs) == 0:
        return 0.0
    levels = _bilinear(comp, xs - dx, ys - dy)
    return float(np.mean(np.abs(levels - targets)))


def _bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``image`` sampled bilinearly, clamped at the border."""

    height, width = image.shape[:2]
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    x0 = np.clip(x0, 0, width - 1)
    y0 = np.clip(y0, 0, height - 1)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    top = image[y0, x0] * (1.0 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1.0 - fx) + image[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


def _offset(left: float, center: float, right: float) -> float:
    """The sub-pixel position of a parabola's minimum, within its pixel."""

    curvature = left - 2.0 * center + right
    if abs(curvature) < 1e-9:
        return 0.0
    return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))


def _meet(first: Rect, second: Rect) -> Rect:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    return (left, top, max(left, min(first[2], second[2])), max(top, min(first[3], second[3])))


def _join(first: Rect, second: Rect) -> Rect:
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def _grow(rect: Rect, across: int, down: int) -> Rect:
    return (rect[0] - across, rect[1] - down, rect[2] + across, rect[3] + down)


def _overlaps(first: Rect, second: Rect) -> bool:
    return (
        first[0] < second[2]
        and second[0] < first[2]
        and first[1] < second[3]
        and second[1] < first[3]
    )


def _area(rect: Rect) -> int:
    return (rect[2] - rect[0]) * (rect[3] - rect[1])
