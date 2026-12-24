"""Koharu Layout HighRes text regions and instance masks, using RF-DETR."""

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
from uuid import uuid4

import cv2
import numpy as np

from .base import DEVICE_SELECTOR, TextBlock, TextDetectorBase, dilate_mask, register_textdetectors
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import examine_textblk, sort_regions
from ballontranslator.utils.bubble_shape import partition_bubble, trace_bubble

if TYPE_CHECKING:
    import torch

_TEXT, _SFX, _BUBBLE = 0, 1, 2
_NMS_IOU = 0.5
_NESTED_COVERAGE = 0.8


def _suppress_duplicates(
    queries: np.ndarray, labels: np.ndarray, boxes: np.ndarray, image_shape: Tuple[int, int],
) -> np.ndarray:
    """Return surviving indices from thresholded query/class pairs in descending score order.

    >>> boxes = np.array([[0, 0, 20, 20], [0, 0, 20, 20], [2, 2, 8, 8]])
    >>> _suppress_duplicates(np.array([4, 4, 7]), np.array([1, 0, 0]), boxes, (32, 32)).tolist()
    [1]
    """
    # Koharu's one_label_per_query prefers text even over a higher-scoring
    # class. Keep the text score's position for the subsequent greedy NMS.
    chosen = {}
    for index, (query, label) in enumerate(zip(queries, labels)):
        if label == _TEXT or query not in chosen:
            chosen[query] = index
    keep = np.zeros(len(labels), dtype=bool)
    keep[list(chosen.values())] = True

    # Off-page boxes cannot suppress visible lettering. Compare the original
    # float boxes for NMS, before rounding and clipping them for OCR.
    height, width = image_shape
    left, top, right, bottom = boxes.T
    visible = ((np.minimum(right, width) > np.maximum(left, 0))
               & (np.minimum(bottom, height) > np.maximum(top, 0)))
    keep &= visible | (labels == _BUBBLE)
    if not np.any(keep & (labels != _BUBBLE)):
        return np.empty(0, dtype=np.intp)

    area = np.maximum(0, right - left) * np.maximum(0, bottom - top)
    for label in (_TEXT, _SFX, _BUBBLE):
        ranked = np.flatnonzero(keep & visible & (labels == label))
        while len(ranked) > 1:
            best, rest = ranked[0], ranked[1:]
            dx = np.minimum(right[best], right[rest]) - np.maximum(left[best], left[rest])
            dy = np.minimum(bottom[best], bottom[rest]) - np.maximum(top[best], top[rest])
            intersection = np.maximum(0, dx) * np.maximum(0, dy)
            duplicate = intersection >= _NMS_IOU * (area[best] + area[rest] - intersection)
            # Nested bubbles are valid. Use Koharu's text rule for SFX too,
            # in place of its separate glyph-mask merging pass.
            if label != _BUBBLE:
                duplicate |= intersection >= _NESTED_COVERAGE * np.minimum(area[best], area[rest])
            duplicate &= intersection > 0
            keep[rest[duplicate]] = False
            ranked = rest[~duplicate]
    return np.flatnonzero(keep)


def _source_breadth(profile: np.ndarray) -> Optional[float]:
    """Estimate line breadth in page pixels from the projection across the lines.

    >>> _source_breadth(np.array([0, 2, 2, 0, 10, 10, 10, 10, 0]))
    4.0
    """
    # As in Koharu's measure.rs, split faint bridges and weight runs by ink.
    # Taking the median again among the broader lines discounts ruby and
    # columns of narrow glyphs without choosing the widest outlier.
    edges = np.flatnonzero(np.diff(profile > profile.max() / 8, prepend=False, append=False))
    if not len(edges):
        return None
    widths = edges[1::2] - edges[::2]
    ink = np.diff(np.concatenate(([0], profile.cumsum()))[edges])[::2]
    order = widths.argsort()
    widths, ink = widths[order], ink[order]
    cumulative = ink.cumsum()
    middle = widths[np.searchsorted(cumulative, cumulative[-1] / 2)]
    broad = np.searchsorted(widths, middle)
    if broad:
        middle = widths[np.searchsorted(cumulative, (cumulative[broad - 1] + cumulative[-1]) / 2)]
    return float(middle) if middle > 1 else None


def _mask_typography(
    mask: np.ndarray, box: np.ndarray, *, measure_size: bool = True,
) -> Tuple[float, bool, Optional[float]]:
    """Infer rotation, writing direction and ink size from the same projections.

    >>> mask = np.zeros((90, 60), bool)
    >>> mask[10:14, 10:50] = mask[40:44, 10:50] = mask[70:74, 10:50] = True
    >>> _mask_typography(mask, np.array([0, 0, 60, 90]))
    (0.0, False, 4.0)
    """
    # Match koharu-pipeline/stages/detection.rs: sample pixel centers within a 2px margin.
    left, top, right, bottom = box
    height, width = mask.shape
    x1, y1 = max(0, math.floor(left - 2)), max(0, math.floor(top - 2))
    x2, y2 = min(width, math.ceil(right + 2)), min(height, math.ceil(bottom + 2))
    y, x = np.nonzero(mask[y1:y2, x1:x2])
    fallback_vertical = bool(bottom - top > right - left)
    if not len(x):
        return 0.0, fallback_vertical, None
    x = x.astype(np.float64) + x1 + 0.5
    y = y.astype(np.float64) + y1 + 0.5
    min_x, max_x, min_y, max_y = x.min(), x.max(), y.min(), y.max()
    scores = [float('-inf'), float('-inf')]
    # Retain only the winning axes, not two arrays of all foreground pixels.
    axes = [(0., 0., 1.), (0., 1., 0.)]
    for step in range(-90, 91):
        angle = step * 0.5
        radians = math.radians(angle)
        sin, cos = math.sin(radians), math.cos(radians)
        for direction, (axis_x, axis_y) in enumerate(((-sin, cos), (cos, sin))):
            minimum = (min_x if axis_x >= 0 else max_x) * axis_x + (min_y if axis_y >= 0 else max_y) * axis_y
            maximum = (max_x if axis_x >= 0 else min_x) * axis_x + (max_y if axis_y >= 0 else min_y) * axis_y
            origin = math.floor(minimum)
            length = math.ceil(maximum) - origin + 2
            projection = x * axis_x + y * axis_y - origin
            indices = projection.astype(np.intp)
            fraction = projection - indices
            histogram = np.bincount(indices, weights=1 - fraction, minlength=length)
            histogram += np.bincount(indices + 1, weights=fraction, minlength=length)
            score = float(histogram @ histogram) / len(x)
            if score > scores[direction]:
                scores[direction] = score
                axes[direction] = angle, axis_x, axis_y
    close = abs(scores[0] - scores[1]) <= max(scores) * 0.02
    vertical = fallback_vertical if close else scores[1] > scores[0]
    angle, axis_x, axis_y = axes[int(vertical)]
    size = None
    if measure_size:
        # Bin from the first ink pixel before snapping small tilts for OCR.
        # The interpolated angle histogram spreads each edge over two bins.
        across = x * axis_x + y * axis_y
        across -= across.min()
        size = _source_breadth(np.bincount(across.astype(np.intp)))
    return (0.0 if abs(angle) < 3 else angle), vertical, size


def _tilted_line(mask: np.ndarray, angle: float) -> List[float]:
    """Fit a line around the text of the mask along the axes of ``_mask_typography``.

    Return the xywh to tilt around its center.

    >>> mask = np.zeros((60, 60), bool)
    >>> mask[20:40, 10:50] = True
    >>> _tilted_line(mask, 0)
    [10.0, 20.0, 40.0, 20.0]
    """
    radians = math.radians(angle)
    sin, cos = math.sin(radians), math.cos(radians)
    axes = np.array([[cos, sin], [-sin, cos]])
    text = axes @ np.nonzero(mask)[::-1]
    size = np.ptp(text, axis=1) + 1
    center = (text.min(axis=1) + text.max(axis=1)) / 2 @ axes + 0.5
    # Shrink the line evenly if its corners leave the mask: clipping them would change its angle.
    bounds, limits = size @ np.abs(axes), np.array(mask.shape[::-1])
    scale = min(1, *(limits / bounds))
    center = np.clip(center, bounds * scale / 2, limits - bounds * scale / 2)
    return [*(center - size * scale / 2).tolist(), *(size * scale).tolist()]


@register_textdetectors('koharu')
class KoharuDetector(TextDetectorBase):
    """Load local Koharu weights only when the module worker requests them.

    >>> detector = KoharuDetector()
    >>> detector.name, detector.all_model_loaded()
    ('koharu', False)
    >>> detector.get_param_value('label')
    {'text': True, 'onomatopoeia': True}
    """

    dependencies = [
        'torch', 'torchvision', 'rfdetr==1.7.0', 'transformers>=5.1,<6', 'safetensors',
    ]
    download_file_list = [{
        'url': 'https://huggingface.co/mayocream/koharu-layout-highres/resolve/68077eb09401a46e548190ff2786bd405113ea8b/',
        'files': ['model.safetensors', 'config.json'],
        'sha256_pre_calculated': [
            '03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255',
            'ef4697d18fcdab4e9237e1e6890ea6e7efe4efa063f0088e3600e43fb72a7c29',
        ],
        'save_dir': 'data/models/koharu-layout-highres',
        'concatenate_url_filename': 1,
    }]
    _load_model_keys = {'model'}
    params = {
        'model path': {
            'type': 'selector',
            'options': ['data/models/koharu-layout-highres/model.safetensors'],
            'value': 'data/models/koharu-layout-highres/model.safetensors',
            'editable': True, 'path_selector': True,
            'path_filter': '*.safetensors', 'size': 'median',
            'display_name': 'Model path',
            'description': 'Default files download automatically. Custom weights need config.json in the same folder.',
        },
        'device': DEVICE_SELECTOR(not_supported=['xpu', 'privateuseone']),
        'detect size': {
            'type': 'selector', 'options': [768, 1152, 1536, 1920], 'value': 1152,
            'display_name': 'Detect size',
            'description': '1152 by default. Larger sizes may recover small text but use more memory.',
        },
        'text threshold': {
            'value': 0.25, 'display_name': 'Text threshold',
            'description': 'Minimum text confidence, from 0 to 1.',
        },
        'onomatopoeia threshold': {
            'value': 0.3, 'display_name': 'SFX threshold',
            'description': 'Minimum sound-effect confidence, from 0 to 1.',
        },
        'label': {
            'type': 'check_group', 'value': {'text': True, 'onomatopoeia': True},
            'display_name': 'Types',
            'description': (
                'text: dialogue/captions. onomatopoeia: sound effects. '
                'Unchecked types add no blocks or cleanup masks.'
            ),
        },
        # Older configs stored a nonzero 'mask dilate size' even when it was inactive.
        'extra mask dilation': {
            'type': 'int_slider', 'value': 0, 'minimum': 0, 'maximum': 100,
            'display_name': 'Mask dilation',
            'description': 'Expand the cleaned mask by this many pixels. Set to 0 to disable.',
        },
        'font size multiplier': {
            'value': 1.0, 'display_name': 'Font size multiplier',
            'description': 'Scales the fallback size. Auto layout instead fits translated text to the flow area.',
        },
        'description': (
            'Best suited to conventional manga, with limited training on '
            'Western comics and CG artwork.'
        ),
    }

    def __init__(self, **params: object) -> None:
        self.params = deepcopy(self.params)
        self.model = None
        self.num_select = 160
        # Sanitize saved values before BaseModule's permissive type coercion.
        clean = {}
        for key, content in params.items():
            if key.startswith('__') or key == 'description':
                continue
            value = content.get('value', content) if isinstance(content, dict) else content
            if key == 'label' and isinstance(value, dict):
                labels = self.params['label']['value'].copy()
                for label, enabled in value.items():
                    if label in labels and isinstance(enabled, bool):
                        labels[label] = enabled
                    else:
                        self.logger.warning('Discard invalid Koharu label %r: %r', label, enabled)
                value = labels
            try:
                clean[key] = self._validate_param(key, value)
            except (ValueError, TypeError, OverflowError) as error:
                self.logger.warning('Discard invalid Koharu setting %r: %s', key, error)
        super().__init__(**clean)

    def _validate_param(self, key: str, value: object) -> object:
        if key not in self.params or key.startswith('__') or key == 'description':
            raise ValueError(f'Unknown setting: {key}')
        if key == 'label':
            if (not isinstance(value, dict) or set(value) != {'text', 'onomatopoeia'}
                    or any(not isinstance(enabled, bool) for enabled in value.values())):
                raise ValueError('Labels must specify true/false for text and onomatopoeia')
            return value.copy()
        if key in {'model path', 'device'}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{key} must be a non-empty string')
            if key == 'device' and value not in {'cpu', 'cuda', 'mps'}:
                raise ValueError('Device must be cpu, cuda or mps')
            return value
        if key == 'extra mask dilation':
            maximum = self.params[key]['maximum']
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError(f'Mask dilation must be an integer from 0 to {maximum}')
            return value
        if isinstance(value, bool):
            raise ValueError(f'{key} must be numeric')
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f'{key} must be finite')
        if key.endswith('threshold') and not 0 <= number <= 1:
            raise ValueError(f'{key} must be between 0 and 1')
        if key == 'font size multiplier' and number <= 0:
            raise ValueError('Font size multiplier must be positive')
        if key == 'detect size':
            if not number.is_integer():
                raise ValueError(f'{key} must be an integer')
            if int(number) not in self.params[key]['options']:
                raise ValueError('Detect size must be 768, 1152, 1536 or 1920')
            return int(number)
        return number

    def updateParam(self, param_key: str, param_content: object) -> None:
        try:
            value = self._validate_param(param_key, param_content)
        except (ValueError, TypeError, OverflowError) as error:
            # Settings edits arrive through Qt slots; reject without escaping into Qt.
            self.logger.warning('Rejected Koharu setting %r: %s', param_key, error)
            return
        if value == self.get_param_value(param_key):
            return
        self.set_param_value(param_key, value, convert_dtype=False)
        if param_key in {'model path', 'device'}:
            # The existing module worker owns the next load, never the settings UI.
            self.unload_model()

    def _load_model(self) -> None:
        if self.model is not None:
            return
        path = Path(self.get_param_value('model path'))
        config_path = path.with_name('config.json')
        if not path.is_file() or not config_path.is_file():
            raise FileNotFoundError(
                'Koharu needs model.safetensors and config.json together. '
                f'Check Model path (currently {path}), or select the default path '
                'and reload Koharu to download its files automatically.'
            )
        with config_path.open(encoding='utf-8') as handle:
            config = json.load(handle)
        if (not isinstance(config, dict) or config.get('architecture') != 'RFDETRSeg2XLarge'
                or config.get('classes') != {'0': 'text', '1': 'onomatopoeia', '2': 'bubble', '3': 'panel'}):
            raise ValueError('Expected a Koharu RFDETRSeg2XLarge config with text, onomatopoeia, bubble and panel classes')
        resolution, num_select = config.get('resolution'), config.get('num_select')
        if type(resolution) is not int or resolution <= 0 or resolution % 24:
            raise ValueError('Koharu config resolution must be a positive multiple of 24')
        if type(num_select) is not int or not 1 <= num_select <= 1500:
            raise ValueError('Koharu config num_select must be between 1 and 1500')
        try:
            from rfdetr import RFDETRSeg2XLarge
            from safetensors.torch import load_file
        except ImportError as error:
            raise ImportError(
                'Koharu requires Python 3.10+, rfdetr==1.7.0, transformers>=5.1,<6 '
                'and safetensors. Install its optional dependencies in the module settings.'
            ) from error
        # Keep checkpoint positional embeddings at their trained size even when
        # inference is smaller; pretrain_weights=None prevents unrelated downloads.
        model = RFDETRSeg2XLarge(
            pretrain_weights=None, resolution=resolution,
            positional_encoding_size=resolution // 12,
            num_classes=4, num_select=num_select, device='cpu',
        ).model.model
        model.load_state_dict(load_file(str(path)), strict=True)
        model = model.to(self.get_param_value('device')).eval()
        self.num_select = num_select
        self.model = model

    def _detect(
        self, img: np.ndarray, proj: Optional[ProjImgTrans] = None,
    ) -> Tuple[np.ndarray, List[TextBlock]]:
        import torch
        import torch.nn.functional as F

        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8 or not all(img.shape[:2]):
            raise ValueError('Koharu expects a non-empty RGB uint8 image')
        if not any(self.get_param_value('label').values()):
            return np.zeros(img.shape[:2], np.uint8), []
        size = self.get_param_value('detect size')
        with torch.inference_mode():
            pixels = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0)
            pixels = pixels.to(device=self.get_param_value('device'), dtype=torch.float32) / 255
            # Match Koharu's bilinear RGB resize and ImageNet normalization.
            pixels = F.interpolate(pixels, (size, size), mode='bilinear', align_corners=False)
            mean = pixels.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = pixels.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            output = self.model((pixels - mean) / std)
            mask, blocks = self._postprocess(output, img.shape[:2])
        return self._refine_mask(mask), blocks

    def _postprocess(
        self, output: Dict[str, 'torch.Tensor'], image_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, List[TextBlock]]:
        """Select query/class pairs before projecting masks, as in Koharu's processor.

        >>> import torch
        >>> output = {'pred_logits': torch.full((1, 300, 5), -20.),
        ...           'pred_boxes': torch.zeros(1, 300, 4),
        ...           'pred_masks': torch.zeros(1, 300, 1, 1)}
        >>> mask, blocks = KoharuDetector()._postprocess(output, (4, 6))
        >>> mask.shape, bool(mask.any()), blocks
        ((4, 6), False, [])
        """
        import torch
        import torch.nn.functional as F

        height, width = image_shape
        mask = np.zeros(image_shape, np.uint8)
        logits = output['pred_logits'][0]
        scores, indexes = logits.sigmoid().flatten().topk(self.num_select)
        labels = indexes % logits.shape[-1]
        queries = indexes // logits.shape[-1]
        enabled = self.get_param_value('label')
        thresholds = scores.new_tensor([
            self.get_param_value('text threshold') if enabled['text'] else float('inf'),
            self.get_param_value('onomatopoeia threshold') if enabled['onomatopoeia'] else float('inf'),
            .5, float('inf'), float('inf'),
        ])
        pairs = torch.stack((queries, labels), dim=1)[scores > thresholds[labels]]
        if not len(pairs):
            return mask, []
        # Even a 256 x 256 box overflows a half-precision area calculation.
        boxes = output['pred_boxes'][0, pairs[:, 0]].float()
        centers, half_sizes = boxes[:, :2], boxes[:, 2:] / 2
        boxes = torch.cat((centers - half_sizes, centers + half_sizes), dim=-1)
        boxes = (boxes * boxes.new_tensor([width, height, width, height])).cpu().numpy()
        queries, labels = pairs.cpu().numpy().T
        invalid = ~np.isfinite(boxes).all(axis=1)
        if invalid.any():
            if np.any(labels[invalid] != _BUBBLE):
                raise ValueError('Koharu returned non-finite box coordinates')
            # Bubble association uses only the mask. Exclude an unusable
            # bubble box from NMS without losing its layout constraint.
            boxes[invalid] = 0
        kept = _suppress_duplicates(queries, labels, boxes, image_shape)
        if not len(kept):
            return mask, []
        labels, boxes = labels[kept], boxes[kept]
        # Transfer native masks once; projecting one at a time avoids an N-by-page allocation.
        pred_masks = output['pred_masks'][0]
        mask_queries = torch.as_tensor(queries[kept], device=pred_masks.device)
        masks = pred_masks.index_select(0, mask_queries).cpu()
        native_masks = masks.numpy() > 0
        mask_scale = np.array([native_masks.shape[2] / width, native_masks.shape[1] / height])
        bubbles = sorted((i for i, label in enumerate(labels) if label == _BUBBLE),
                         key=lambda i: np.count_nonzero(native_masks[i]))
        associations = {i: [] for i in bubbles}
        blocks = []
        multiplier = self.get_param_value('font size multiplier')
        for index, (label, box, instance) in enumerate(zip(labels, boxes, masks)):
            if label == _BUBBLE:
                continue
            x1, y1 = np.maximum(np.floor(box[:2]), 0).astype(int)
            x2, y2 = np.minimum(np.ceil(box[2:]), [width, height]).astype(int)
            projected = F.interpolate(instance[None, None], image_shape, mode='bilinear', align_corners=False)
            foreground = projected[0, 0].numpy() > 0
            mask[foreground] = 255
            angle, vertical, source_size = _mask_typography(foreground, box, measure_size=label == _TEXT)
            block = TextBlock(
                xyxy=[x1, y1, x2, y2], src_is_vertical=vertical,
                _source_font_size=source_size,
                label=('text', 'onomatopoeia')[label],
            )
            line, tilt = [x1, y1, x2 - x1, y2 - y1], 0
            text = foreground[y1:y2, x1:x2]
            if angle and text.any():
                # The box bounds the tilted text. Tilting the box itself would take the
                # line out of it, and out of the page near an edge.
                left, top, *size = _tilted_line(text, angle)
                if min(size) >= 2:  # Rounding its corners would collapse a thinner one.
                    line, tilt = [x1 + left, y1 + top, *size], -angle
            block.set_lines_by_xywh(line, angle=tilt, x_range=(x1, x2), y_range=(y1, y2))
            block.vertical = vertical
            examine_textblk(block, width, height)
            # Keep half-degree precision after the integer line-geometry estimates.
            block.angle = angle
            # The OCR crop is a region, not a measured source line. Keep a
            # numeric fallback; automatic typesetting measures its own range.
            block.font_size = max(1., min(x2 - x1, y2 - y1) * .25) * multiplier
            block._detected_font_size = -1
            blocks.append(block)
            if not bubbles:
                continue
            # Keep cells intersecting the text box; outliers must not guide bubble layout.
            mx1, my1 = np.floor(np.array([x1, y1]) * mask_scale).astype(int)
            mx2, my2 = np.ceil(np.array([x2, y2]) * mask_scale).astype(int)
            text_mask = native_masks[index]
            text_mask[:my1] = text_mask[my2:] = False
            text_mask[:, :mx1] = text_mask[:, mx2:] = False
            foreground_y, foreground_x = np.nonzero(text_mask)
            foreground_count = len(foreground_x)
            if foreground_count:
                for bubble in bubbles:
                    if np.count_nonzero(native_masks[bubble, foreground_y, foreground_x]) >= .9 * foreground_count:
                        associations[bubble].append((block, index))
                        break
        for bubble, members in associations.items():
            if not members:
                continue
            bubble_mask = native_masks[bubble]
            # Partitioned contours no longer identify their common source.
            group = uuid4().hex if len(members) > 1 else None
            if len(members) == 1:
                cells = [bubble_mask]
            else:
                anchors = np.array([(np.array(b.xyxy[:2]) + b.xyxy[2:]) / 2 for b, _ in members])
                cells = partition_bubble(bubble_mask, (width, height), anchors)
            for (block, index), cell in zip(members, cells):
                block.bubble_shape = trace_bubble(cell, (width, height), block.angle, native_masks[index])
                block.bubble_layout = block.bubble_shape is not None
                if block.bubble_layout:
                    block.bubble_group = group
        return mask, sort_regions(blocks)

    def _refine_mask(self, mask: np.ndarray) -> np.ndarray:
        """Clean the union of enabled instances without changing detection geometry.

        >>> detector = KoharuDetector()
        >>> mask = np.zeros((16, 16), np.uint8)
        >>> mask[8, 8] = 255
        >>> cleaned = detector._refine_mask(mask)
        >>> int(np.count_nonzero(cleaned)), int(np.count_nonzero(mask))
        (5, 1)
        """
        if not mask.any():
            return mask
        radius = min(255, max(1, math.floor(max(mask.shape) * 6 / 1024 + 0.5)))
        # Full-page L2 morphology preserves interactions and page-edge neighborhoods.
        for _ in range(2):
            distance = cv2.distanceTransform(255 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            mask = (distance <= radius).astype(np.uint8) * 255
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        mask = (distance > radius).astype(np.uint8) * 255
        return dilate_mask(mask, self.get_param_value('extra mask dilation'))
