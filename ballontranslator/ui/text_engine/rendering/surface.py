"""Rendering for complete text surfaces under nonlinear mappings."""

from __future__ import annotations

from functools import partial
import math
from typing import Any, Callable, Optional

import cv2
import numpy as np
from qtpy.QtCore import QRectF, Qt
from qtpy.QtGui import QPainter, QPixmap
from qtpy.QtWidgets import QStyleOptionGraphicsItem, QWidget

from ballontranslator.utils.rgba import (
    premultiply_rgba_in_place,
    unpremultiply_rgba_in_place,
)

from ...misc import ndarray2pixmap, pixmap2ndarray
from ..transforms.mapping import CompositeTextTransformMapper
from .raster import (
    EffectRasterAllocationError,
    plan_effect_raster,
    quality_raster_request,
)


PaintSource = Callable[
    [QPainter, QStyleOptionGraphicsItem, Optional[QWidget]],
    Optional[tuple[int, int, int]],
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
    def raster_bounds(mapper: Any, source_rect: QRectF) -> tuple[QRectF, QRectF]:
        """Keep both grids fixed to the logical origin as effects grow."""
        destination = mapper.visual_bounds(source_rect)
        origin = getattr(mapper, 'logical_rect', source_rect).topLeft()
        source = source_rect.translated(-origin).toAlignedRect()
        output = destination.translated(-origin).toAlignedRect()
        # Cubic sampling can still cover the last row of ink just beyond
        # the unpadded edge. Include its two-pixel footprint in paint bounds.
        return (
            QRectF(source).translated(origin),
            QRectF(output.adjusted(-2, -2, 2, 2)).translated(origin),
        )

    @classmethod
    def raster_plan(
        cls, mapper: Any, source_rect: QRectF, requested_scale: float,
    ) -> Optional[tuple[QRectF, QRectF, float]]:
        """Choose a full-surface grid for painting and preview restoration.

        >>> from ballontranslator.ui.text_engine.transforms.sine import SineMapper
        >>> from ballontranslator.utils.fontformat import SineTextTransform
        >>> box = QRectF(0, 0, 8192, 256)
        >>> mapper = SineMapper(box, box, SineTextTransform())
        >>> NonlinearTextSurfaceRenderer.raster_plan(mapper, box, 1.0)[1].width()
        8192.0
        """
        for padded in (True, False):
            if padded:
                source, output = cls.raster_bounds(mapper, source_rect)
            else:
                # Both outward rounding and the interpolation border can push
                # an otherwise valid export over the full-surface limits.
                source, output = source_rect, mapper.visual_bounds(source_rect)
            source_plan = plan_effect_raster(source.width(), source.height(), requested_scale)
            output_plan = plan_effect_raster(output.width(), output.height(), requested_scale)
            if source_plan.mode == output_plan.mode == 'full':
                return source, output, min(source_plan.tier, output_plan.tier)
        return None

    @staticmethod
    def _device_scale(painter: QPainter) -> float:
        transform = painter.deviceTransform()
        x_scale = math.hypot(transform.m11(), transform.m12())
        y_scale = math.hypot(transform.m21(), transform.m22())
        return max(1.0, x_scale, y_scale)

    @staticmethod
    def _capture_source(
        source_rect: QRectF,
        scale: float,
        option: QStyleOptionGraphicsItem,
        paint_source: PaintSource,
    ) -> tuple[QPixmap, tuple[int, int, int]]:
        width = max(1, math.ceil(source_rect.width() * scale))
        height = max(1, math.ceil(source_rect.height() * scale))
        pixmap = QPixmap(width, height)
        if pixmap.isNull():
            raise EffectRasterAllocationError(
                f'failed to allocate nonlinear text source {width}x{height}'
            )
        pixmap.fill(Qt.GlobalColor.transparent)
        source_option = QStyleOptionGraphicsItem(option)
        source_option.exposedRect = QRectF(source_rect)
        source_painter = QPainter(pixmap)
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
        return pixmap, matte or (0, 0, 0)

    @staticmethod
    def _apply_matte(
        rgba: np.ndarray, matte: tuple[int, int, int], *, remove: bool,
    ) -> None:
        """Convert premultiplied RGB to or from an opaque reference color."""
        clear = 255 - rgba[..., 3].astype(np.uint16)
        for channel, value in enumerate(matte):
            if not value:
                continue
            background = clear if value == 255 else (clear * value + 127) // 255
            color = rgba[..., channel]
            if remove:
                color[:] = np.maximum(color, background) - background
            else:
                color[:] = color + background

    def _warp(
        self,
        source_pixmap: QPixmap,
        source_rect: QRectF,
        destination_rect: QRectF,
        mapper: Any,
        scale: float,
        interpolation: int,
        *,
        matte: tuple[int, int, int],
    ) -> QPixmap:
        source = pixmap2ndarray(source_pixmap, keep_alpha=True)
        # Interpolate premultiplied color so transparent glyph edges do not
        # borrow RGB from fully transparent pixels.
        premultiply_rgba_in_place(source)
        # A cubic kernel can overshoot alpha. Sampling against the actual
        # exterior paint keeps the glyph contrast independent of that clamp.
        if any(matte):
            self._apply_matte(source, matte, remove=False)
        output_width = max(1, math.ceil(destination_rect.width() * scale))
        output_height = max(1, math.ceil(destination_rect.height() * scale))
        remap_key = (
            mapper.geometry_key,
            source_rect.x(),
            source_rect.y(),
            source_rect.width(),
            source_rect.height(),
            destination_rect.x(),
            destination_rect.y(),
            destination_rect.width(),
            destination_rect.height(),
            scale,
            output_width,
            output_height,
        )
        remap = (
            self.cached_remap
            if self.cached_remap_key == remap_key
            else None
        )
        if remap is None:
            map_x = np.empty(
                (output_height, output_width), dtype=np.float32
            )
            map_y = np.empty(
                (output_height, output_width), dtype=np.float32
            )
            x = (
                destination_rect.left()
                + (np.arange(output_width, dtype=np.float64) + 0.5) / scale
            )
            # Bounded stages extend only the sampling domain by the
            # interpolation footprint. This leaves editing bounds unchanged.
            inverse = mapper.inverse_arrays
            if isinstance(mapper, CompositeTextTransformMapper):
                inverse = partial(inverse, sampling=True)
            for top in range(0, output_height, self.REMAP_ROW_BAND):
                bottom = min(output_height, top + self.REMAP_ROW_BAND)
                y = (
                    destination_rect.top()
                    + (
                        np.arange(top, bottom, dtype=np.float64) + 0.5
                    ) / scale
                )
                visual_x, visual_y = np.meshgrid(x, y)
                source_x, source_y, valid = inverse(
                    visual_x, visual_y, return_valid=True
                )
                band_x = (
                    (source_x - source_rect.left()) * scale - 0.5
                ).astype(np.float32, copy=False)
                band_y = (
                    (source_y - source_rect.top()) * scale - 0.5
                ).astype(np.float32, copy=False)
                band_x[~valid] = -1.0
                band_y[~valid] = -1.0
                map_x[top:bottom] = band_x
                map_y[top:bottom] = band_y
            remap = (map_x, map_y)
            self.cached_remap = remap
            self.cached_remap_key = remap_key
        output = cv2.remap(
            source,
            remap[0],
            remap[1],
            interpolation=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(*matte, 0),
        )
        if any(matte):
            self._apply_matte(output, matte, remove=True)
        unpremultiply_rgba_in_place(output)
        pixmap = ndarray2pixmap(output)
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
        plan = self.raster_plan(mapper, source_rect, raster_request)
        if plan is None:
            raise EffectRasterAllocationError(
                'nonlinear text surface exceeds bounded full-raster policy'
            )
        source_rect, destination_rect, render_scale = plan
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
