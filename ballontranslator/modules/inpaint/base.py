import sys

import numpy as np
import cv2
from typing import List

from ballontranslator.utils.llm_profiles import LLM_INPAINT_KEY
from ballontranslator.utils.registry import Registry
from ballontranslator.utils.textblock_mask import extract_ballon_mask
from ballontranslator.utils.imgproc_utils import enlarge_window, rotate_polygons, xywh2xyxypoly
from ballontranslator.utils.config import pcfg

from ..base import BaseModule, soft_empty_cache
from ..textdetector import TextBlock

INPAINTERS = Registry('inpainters')
register_inpainter = INPAINTERS.register_module
INPAINT_ALPHA_RADIUS = 7

# Keep this file limited to shared base logic; concrete inpainters live elsewhere.


def filter_mask_by_bboxes(mask: np.ndarray, textblock_list: List[TextBlock] = None) -> np.ndarray:
    """Keep mask pixels inside detected text block rects, with a small margin.

    Example:
        >>> mask = np.full((4, 5), 255, dtype=np.uint8)
        >>> blk = TextBlock(xyxy=[1, 1, 3, 2])
        >>> filtered = filter_mask_by_bboxes(mask, [blk])
        >>> filtered.tolist()
        [[255, 255, 255, 255, 255], [255, 255, 255, 255, 255], [255, 255, 255, 255, 255], [255, 255, 255, 255, 255]]
    """
    if mask is None or not textblock_list:
        return mask

    rect_mask = np.zeros_like(mask)
    for blk in textblock_list:
        x1, y1, bbox_w, bbox_h = np.array(blk.bounding_rect()).astype(np.int64)
        y2, x2 = y1 + bbox_h, x1 + bbox_w
        if bbox_w <= 0 or bbox_h <= 0:
            continue
        rect = xywh2xyxypoly(np.array([[x1, y1, bbox_w, bbox_h]]))
        if blk.angle != 0:
            rect = rotate_polygons([x1 + bbox_w / 2, y1 + bbox_h / 2], rect, -blk.angle)
        rect = rect.reshape(-1, 4, 2).astype(np.int32)
        cv2.fillPoly(rect_mask, [rect], 255)
        cv2.polylines(rect_mask, [rect], True, 255, 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    rect_mask = cv2.dilate(rect_mask, kernel)
    return cv2.bitwise_and(mask, rect_mask)


def inpaint_handle_alpha_channel(original_alpha: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Restore each connected mark using only nearby unpainted alpha.

    >>> alpha = np.array([[0, 255, 0]], dtype=np.uint8)
    >>> inpaint_handle_alpha_channel(alpha, alpha).tolist()
    [[0, 0, 0]]
    """
    result_alpha = original_alpha.copy()
    selected = (mask > 127).view(np.uint8)
    x, y, w, h = cv2.boundingRect(selected)
    if not w:
        return result_alpha
    radius = INPAINT_ALPHA_RADIUS
    region = np.s_[max(0, y - radius):y + h + radius, max(0, x - radius):x + w + radius]
    source = original_alpha[region]
    if source.min() >= 128:
        return result_alpha
    selected = selected[region]
    dest = result_alpha[region]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(selected)
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    for label, (x, y, w, h, _) in enumerate(stats[1:], start=1):
        tile = np.s_[max(0, y - radius):y + h + radius, max(0, x - radius):x + w + radius]
        mark = labels[tile] == label
        expanded = cv2.dilate(mark.view(np.uint8), kernel)
        # Adjacent marks can share a background sample, but neither mark may
        # provide transparency evidence for the other.
        surrounding_alpha = source[tile][(expanded != 0) & (selected[tile] == 0)]
        if surrounding_alpha.size:
            median = np.median(surrounding_alpha)
            if median < 128:
                dest[tile][mark] = median
    return result_alpha


def is_promptable_inpainter(key: str, *, local_only: bool = False) -> bool:
    """Read the capability from either the lazy spec or its resolved class."""
    if local_only and key == LLM_INPAINT_KEY:
        return False
    return bool(getattr(INPAINTERS.module_dict.get(key), 'promptable_inpainter', False))


class InpainterBase(BaseModule):

    promptable_inpainter = False

    inpaint_by_block = True

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.name = ''
        for key in INPAINTERS.module_dict:
            if INPAINTERS.module_dict[key] == self.__class__:
                self.name = key
                break
    
    def memory_safe_inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None, **kwargs: object) -> np.ndarray:
        '''
        handle cuda out of memory
        '''
        def is_cuda_oom(exc: Exception) -> bool:
            # An optional backend cannot have raised a torch OOM before importing torch.
            torch = sys.modules.get('torch')
            return hasattr(torch, 'cuda') and isinstance(exc, torch.cuda.OutOfMemoryError)

        try:
            return self._inpaint(img, mask, textblock_list, **kwargs)
        except Exception as error:
            if not is_cuda_oom(error):
                raise
        # Leave the handler first: its traceback can retain the failed GPU tensors.
        soft_empty_cache()
        try:
            return self._inpaint(img, mask, textblock_list, **kwargs)
        except Exception as error:
            if not is_cuda_oom(error) or not self.params or 'device' not in self.params:
                raise
        original_device = self.get_param_value('device')
        self.logger.warning(f'CUDA out of memory while calling {self.name}, retrying on CPU.')
        try:
            self.moveToDevice('cpu')
            return self._inpaint(img, mask, textblock_list, **kwargs)
        finally:
            self.moveToDevice(original_device, getattr(self, 'precision', None))

    def inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None, check_need_inpaint: bool = False, **kwargs: object) -> np.ndarray:
        """Preserve crop and alpha handling for request-specific module options.

        >>> result = inpainter.inpaint(image, mask, profile=profile)  # doctest: +SKIP
        """
        
        if not self.all_model_loaded():
            self.load_model()
        
        # Handle RGBA images by preserving alpha channel
        original_alpha = None
        if len(img.shape) == 3 and img.shape[2] == 4:
            original_alpha = img[:, :, 3:4]  # Keep alpha channel
            img_rgb = img[:, :, :3]  # Use only RGB for inpainting
        else:
            img_rgb = img

        if pcfg.module.filter_mask_by_bboxes:
            mask = filter_mask_by_bboxes(mask, textblock_list)
        
        if not self.inpaint_by_block or textblock_list is None:
            if check_need_inpaint:
                ballon_msk, non_text_msk = extract_ballon_mask(img_rgb, mask)
                if ballon_msk is not None:
                    non_text_region = np.where(non_text_msk > 0)
                    non_text_px = img_rgb[non_text_region]
                    average_bg_color = np.median(non_text_px, axis=0)
                    std_rgb = np.std(non_text_px - average_bg_color, axis=0)
                    std_max = np.max(std_rgb)
                    inpaint_thresh = 7 if np.std(std_rgb) > 1 else 10
                    if std_max < inpaint_thresh:
                        result_rgb = img_rgb.copy()
                        result_rgb[np.where(ballon_msk > 0)] = average_bg_color
                        # Recombine with alpha if original was RGBA
                        if original_alpha is not None:
                            return np.concatenate([result_rgb, original_alpha], axis=2)
                        return result_rgb
            result_rgb = self.memory_safe_inpaint(img_rgb, mask, textblock_list, **kwargs)
            # Recombine with alpha if original was RGBA
            if original_alpha is not None:
                result_alpha = inpaint_handle_alpha_channel(original_alpha, mask)
                return np.concatenate([result_rgb, result_alpha], axis=2)
            return result_rgb
        else:
            im_h, im_w = img_rgb.shape[:2]
            inpainted = np.copy(img_rgb)
            
            # Preserve original mask for transparency analysis
            original_mask = mask.copy()
            
            for blk in textblock_list:
                xyxy = blk.xyxy
                xyxy_e = enlarge_window(xyxy, im_w, im_h, ratio=1.7)
                im = inpainted[xyxy_e[1]:xyxy_e[3], xyxy_e[0]:xyxy_e[2]]
                msk = mask[xyxy_e[1]:xyxy_e[3], xyxy_e[0]:xyxy_e[2]]
                need_inpaint = True
                if pcfg.module.check_need_inpaint or check_need_inpaint:
                    ballon_msk, non_text_msk = extract_ballon_mask(im, msk)
                    if ballon_msk is not None:
                        non_text_region = np.where(non_text_msk > 0)
                        non_text_px = im[non_text_region]
                        average_bg_color = np.median(non_text_px, axis=0)
                        std_rgb = np.std(non_text_px - average_bg_color, axis=0)
                        std_max = np.max(std_rgb)
                        inpaint_thresh = 7 if np.std(std_rgb) > 1 else 10
                        if std_max < inpaint_thresh:
                            need_inpaint = False
                            im[np.where(ballon_msk > 0)] = average_bg_color
                        # cv2.imshow('im', im)
                        # cv2.imshow('ballon', ballon_msk)
                        # cv2.imshow('non_text', non_text_msk)
                        # cv2.waitKey(0)
                
                if need_inpaint:
                    inpainted[xyxy_e[1]:xyxy_e[3], xyxy_e[0]:xyxy_e[2]] = self.memory_safe_inpaint(im, msk, **kwargs)

                mask[xyxy[1]:xyxy[3], xyxy[0]:xyxy[2]] = 0
            
            # Recombine with alpha if original was RGBA
            if original_alpha is not None:
                result_alpha = inpaint_handle_alpha_channel(original_alpha, original_mask)
                return np.concatenate([inpainted, result_alpha], axis=2)
            return inpainted

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None, **kwargs: object) -> np.ndarray:
        raise NotImplementedError
    
    def moveToDevice(self, device: str, precision: str = None) -> None:
        raise NotImplementedError
