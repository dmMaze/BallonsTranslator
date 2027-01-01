"""Rendering for complete text surfaces under nonlinear mappings."""

from __future__ import annotations

import math
import sys
from typing import Any, Callable, Optional, Tuple

import cv2
import numpy as np
from qtpy.QtCore import QRectF, Qt
from qtpy.QtGui import QImage, QPainter, QPixmap
from qtpy.QtWidgets import QStyleOptionGraphicsItem, QWidget

from ..transforms.mapping import CompositeTextTransformMapper
from .raster import (
    EffectRasterAllocationError,
    plan_effect_raster,
    quality_raster_request,
)


PaintSource = Callable[
    [QPainter, QStyleOptionGraphicsItem, Optional[QWidget]], Optional[Tuple[int, int, int]]
]


class NonlinearTextSurfaceRenderer:
    """Warp a complete source text composite through a visual mapper.

    Float remap coordinates are built in row bands and cached by geometry.
    Rendered pixels have a separate content key so text, selection, and IME
    changes can reuse the inverse map. Both caches remain item-local.

    >>> renderer = NonlinearTextSurfaceRenderer()
    >>> renderer.cached_pixmap is None
    True
    """

    REMAP_ROW_BAND = 64

    def __init__(self) -> None:
        self.cached_pixmap = None
        self.cached_key = None
        self.cached_remap = None
        self.cached_remap_key = None

    def invalidate_surface(self) -> None:
        self.cached_pixmap = None
        self.cached_key = None

    def release(self) -> None:
        self.invalidate_surface()
        self.cached_remap = None
        self.cached_remap_key = None

    @staticmethod
    def _device_scale(painter: QPainter) -> float:
        transform = painter.deviceTransform()
        x_scale = math.hypot(transform.m11(), transform.m12())
        y_scale = math.hypot(transform.m21(), transform.m22())
        return max(1.0, x_scale, y_scale)

    @staticmethod
    def raster_bounds(mapper: Any, rect: QRectF) -> tuple[QRectF, QRectF]:
        # Anchor both grids to the text, even when padding moves the capture
        # origin. Include the cubic kernel's support in the culling bounds.
        origin = getattr(mapper, 'logical_rect', rect).topLeft()
        output = mapper.visual_bounds(rect)
        source = QRectF(rect.translated(-origin).toAlignedRect())
        target = QRectF(output.translated(-origin).toAlignedRect())
        return source.translated(origin), target.adjusted(-2, -2, 2, 2).translated(origin)

    @classmethod
    def raster_plan(
        cls, mapper: Any, rect: QRectF, scale: float,
    ) -> tuple[QRectF, QRectF, float]:
        # A border must not lower the resolution or reject an otherwise valid
        # export at the full-surface limit.
        raw = rect, mapper.visual_bounds(rect)
        plans = [plan_effect_raster(r.width(), r.height(), scale) for r in raw]
        if any(p.mode != 'full' for p in plans):
            raise EffectRasterAllocationError(
                'nonlinear text surface exceeds bounded full-raster policy'
            )
        tier = min(p.tier for p in plans)
        aligned = cls.raster_bounds(mapper, rect)
        for r in aligned:
            plan = plan_effect_raster(r.width(), r.height(), tier)
            if plan.mode != 'full' or plan.tier < tier:
                return *raw, tier
        return *aligned, tier

    @staticmethod
    def _capture_source(
        source_rect: QRectF,
        scale: float,
        option: QStyleOptionGraphicsItem,
        paint_source: PaintSource,
    ) -> tuple[QImage, tuple[int, int, int]]:
        width = max(1, math.ceil(source_rect.width() * scale))
        height = max(1, math.ceil(source_rect.height() * scale))
        # Match Qt's native glyph raster. The sampler needs alpha in byte 3.
        fmt = (QImage.Format.Format_ARGB32_Premultiplied if sys.byteorder == 'little'
               else QImage.Format.Format_RGBA8888_Premultiplied)
        image = QImage(width, height, fmt)
        if image.isNull():
            raise EffectRasterAllocationError(
                f'failed to allocate nonlinear text source {width}x{height}'
            )
        image.fill(Qt.GlobalColor.transparent)
        source_option = QStyleOptionGraphicsItem(option)
        source_option.exposedRect = QRectF(source_rect)
        source_painter = QPainter(image)
        try:
            source_painter.setRenderHints(
                QPainter.RenderHint.Antialiasing
                | QPainter.RenderHint.TextAntialiasing
                | QPainter.RenderHint.SmoothPixmapTransform
            )
            source_painter.scale(scale, scale)
            source_painter.translate(-source_rect.topLeft())
            matte = paint_source(source_painter, source_option, None)
        finally:
            source_painter.end()
        if matte and sys.byteorder == 'little':
            matte = matte[::-1]  # BGRA
        return image, matte or (0, 0, 0)

    def _warp(
        self,
        image: QImage,
        source_rect: QRectF,
        destination_rect: QRectF,
        mapper: Any,
        scale: float,
        interpolation: int,
        *,
        matte: tuple[int, int, int],
    ) -> QPixmap:
        bits = image.bits()
        if hasattr(bits, 'setsize'):
            bits.setsize(image.sizeInBytes())
        source = np.frombuffer(bits, np.uint8).reshape(image.height(), -1, 4)
        output_width = max(1, math.ceil(destination_rect.width() * scale))
        output_height = max(1, math.ceil(destination_rect.height() * scale))
        remap_key = (mapper.geometry_key, source_rect.getRect(), destination_rect.getRect(), scale)
        remap = (
            self.cached_remap
            if self.cached_remap_key == remap_key
            else None
        )
        if remap is None:
            map_x = np.empty((output_height, output_width), dtype=np.float32)
            map_y = np.empty_like(map_x)
            x = destination_rect.left() + (np.arange(output_width, dtype=np.float64) + 0.5) / scale
            # The paint surface includes ink beyond the interaction frame.
            sampling = {}
            if isinstance(mapper, CompositeTextTransformMapper):
                # Samples just outside the capture still overlap its edge.
                margin = 2 / scale
                sampling['sample_rect'] = source_rect.adjusted(-margin, -margin, margin, margin)
            for top in range(0, output_height, self.REMAP_ROW_BAND):
                bottom = min(output_height, top + self.REMAP_ROW_BAND)
                y = destination_rect.top() + (np.arange(top, bottom, dtype=np.float64) + 0.5) / scale
                visual_x, visual_y = np.meshgrid(x, y, copy=False)
                source_x, source_y, valid = mapper.inverse_arrays(
                    visual_x, visual_y, return_valid=True, **sampling
                )
                # Select OpenCV's interpolation phase before the float32 cast.
                # Otherwise an integer padding shift can cross a rounding tie.
                for coords, origin, target in (
                    (source_x, source_rect.left(), map_x),
                    (source_y, source_rect.top(), map_y),
                ):
                    band = np.subtract(coords, origin, dtype=np.float64)
                    band *= scale * cv2.INTER_TAB_SIZE
                    np.rint(band, out=band)
                    band /= cv2.INTER_TAB_SIZE
                    band -= 0.5
                    band[~valid] = -1.0
                    target[top:bottom] = band
            remap = (map_x, map_y)
            self.cached_remap = remap
            self.cached_remap_key = remap_key
        # Cubic sampling can overshoot alpha. Interpolate the contrast
        # against the exterior paint and avoid introducing new color extrema.
        # Add matte * (1 - alpha) before sampling, then remove it at output alpha.
        channels = cv2.split(source)
        limits = []
        for c, value in zip(channels, matte):
            if value:
                cv2.addWeighted(c, 1, channels[3], -value / 255, value, dst=c)
            low, high = cv2.minMaxLoc(c)[:2]
            limits.append((min(value, int(low)), max(value, int(high))))
        if any(matte):
            cv2.merge(channels, dst=source)
        output = cv2.remap(
            source, *remap, interpolation=interpolation, borderValue=(*matte, 0),
        )
        channels = cv2.split(output)
        for c, value, (low, high) in zip(channels, matte, limits):
            if low or high < 255:
                np.clip(c, low, high, out=c)
            if value:
                cv2.addWeighted(c, 1, channels[3], value / 255, -value, dst=c)
            cv2.min(c, channels[3], dst=c)
        cv2.merge(channels, dst=output)
        # Qt can share native-format pixels, so detach from the NumPy buffer.
        pixmap = QPixmap.fromImage(QImage(
            output.data, output_width, output_height, image.format(),
        ).copy())
        if pixmap.isNull():
            raise EffectRasterAllocationError(
                f'failed to allocate nonlinear text output '
                f'{output_width}x{output_height}'
            )
        return pixmap

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        mapper: Any,
        source_rect: QRectF,
        cache_key: tuple,
        cache_allowed: bool,
        paint_source: PaintSource,
        maximum_scale: Optional[float] = None,
        high_quality: bool = True,
    ) -> bool:
        requested_scale = self._device_scale(painter)
        if maximum_scale is not None:
            requested_scale = min(requested_scale, float(maximum_scale))
        raster_request = requested_scale
        if high_quality:
            raster_request = quality_raster_request(requested_scale)
        source_rect, destination_rect, render_scale = self.raster_plan(
            mapper, source_rect, raster_request,
        )
        interpolation = (
            cv2.INTER_CUBIC if high_quality else cv2.INTER_LINEAR
        )
        key = cache_key + (render_scale, interpolation)
        pixmap = (
            self.cached_pixmap
            if cache_allowed and self.cached_key == key
            else None
        )
        cache_hit = pixmap is not None
        if pixmap is None:
            source, matte = self._capture_source(
                source_rect, render_scale, option, paint_source
            )
            pixmap = self._warp(
                source,
                source_rect,
                destination_rect,
                mapper,
                render_scale,
                interpolation,
                matte=matte,
            )
            if cache_allowed:
                self.cached_pixmap = pixmap
                self.cached_key = key
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(
                destination_rect,
                pixmap,
                QRectF(pixmap.rect()),
            )
        finally:
            painter.restore()
        return cache_hit
