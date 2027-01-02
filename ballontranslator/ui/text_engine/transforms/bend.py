"""Analytic circular text-surface mapping."""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import numpy as np
from qtpy.QtCore import QPointF, QRectF
from qtpy.QtGui import QPainterPath


MAX_BEND_SWEEP = math.radians(350.0)
BEND_RADIAL_GUARD_RATIO = 0.02
BEND_OUTLINE_TOLERANCE = 0.25
BEND_OUTLINE_MAX_SEGMENTS = 512


class BendMapper:
    """Map a source rectangle to an invertible circular strip.

    Geometry, interaction and raster sampling share the same mapping. The
    logical box fixes the arc. Only overflow near the seam or center contracts.

    >>> mapper = BendMapper(
    ...     QRectF(0, 0, 100, 20), QRectF(0, 0, 100, 20), False, 0.5
    ... )
    >>> point = QPointF(25, 8)
    >>> restored = mapper.inverse_point(mapper.forward_point(point))
    >>> (round(restored.x(), 6), round(restored.y(), 6))
    (25.0, 8.0)
    """

    def __init__(
        self,
        logical_rect: QRectF,
        source_rect: QRectF,
        vertical: bool,
        bend: float,
    ) -> None:
        self.logical_rect = QRectF(logical_rect)
        self.source_rect = QRectF(source_rect)
        self.vertical = bool(vertical)
        self.bend = float(bend)
        self.direction = 1.0 if bend >= 0.0 else -1.0
        self.center = self.logical_rect.center()
        self.translation = QPointF()
        self.cross_scale = 1.0
        self.radius = math.inf
        self.sweep = 0.0
        self.source_angle_limit = 0.0

        if bend == 0.0:
            return
        if self.logical_rect.isEmpty() or self.source_rect.isEmpty():
            raise ValueError('bend rectangles must have positive dimensions')

        self.half_flow, self.half_cross = self._flow_cross(self.logical_rect.bottomRight())
        self.sweep = min(abs(bend), 1.0) * MAX_BEND_SWEEP
        self.radius = 2 * self.half_flow / self.sweep
        self.cross_scale = min(1.0, self.radius * (1 - BEND_RADIAL_GUARD_RATIO) / self.half_cross)

        # Reserve half the angular and radial guards for edge interpolation.
        start, lo = self._flow_cross(self.source_rect.topLeft())
        end, hi = self._flow_cross(self.source_rect.bottomRight())
        flow_room = self.radius * (math.tau + MAX_BEND_SWEEP) / 4 - self.half_flow
        inner_room = self.radius * (1 - BEND_RADIAL_GUARD_RATIO / 2) / self.cross_scale - self.half_cross
        flow_margin = max(-start, end, self.half_flow) - self.half_flow
        inner_margin = (hi if bend > 0 else -lo) - self.half_cross
        self.flow_scale = flow_room / flow_margin if flow_margin > flow_room else 1.0
        self.inner_scale = inner_room / inner_margin if inner_margin > inner_room else 1.0
        self.source_angle_limit = (self.half_flow + flow_margin * self.flow_scale) / self.radius

        raw_logical_bounds = self._raw_mapped_path(
            self.logical_rect
        ).boundingRect()
        self.translation = (
            self.logical_rect.center() - raw_logical_bounds.center()
        )

    @property
    def is_identity(self) -> bool:
        return self.bend == 0.0

    @property
    def geometry_key(self) -> tuple:
        return type(self), self.bend, self.vertical, self.logical_rect.getRect(), self.source_rect.getRect()

    def _flow_cross(self, point: QPointF) -> Tuple[float, float]:
        if self.vertical:
            return point.y() - self.center.y(), point.x() - self.center.x()
        return point.x() - self.center.x(), point.y() - self.center.y()

    def _from_flow_cross(self, flow: float, cross: float) -> QPointF:
        if self.vertical:
            return QPointF(self.center.x() + cross, self.center.y() + flow)
        return QPointF(self.center.x() + flow, self.center.y() + cross)

    def _map_margins(
        self, flow: Union[float, np.ndarray], cross: Union[float, np.ndarray], *, inverse: bool = False,
    ) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """Scale excess distances from the logical edges in either direction."""
        if self.flow_scale < 1:
            slope = 1 / self.flow_scale if inverse else self.flow_scale
            excess = np.maximum(abs(flow) - self.half_flow, 0)
            flow = flow + np.copysign(excess, flow) * (slope - 1)
        if self.inner_scale < 1:
            slope = 1 / self.inner_scale if inverse else self.inner_scale
            excess = np.maximum(self.direction * cross - self.half_cross, 0)
            cross = cross + self.direction * excess * (slope - 1)
        return flow, cross

    def _raw_forward(self, flow: float, cross: float) -> QPointF:
        angle = flow / self.radius
        radial = self.radius - self.direction * self.cross_scale * cross
        mapped_flow = radial * math.sin(angle)
        mapped_cross = self.direction * (
            self.radius - radial * math.cos(angle)
        )
        return self._from_flow_cross(mapped_flow, mapped_cross)

    def forward_point(self, source: QPointF) -> QPointF:
        source = QPointF(source)
        if self.is_identity:
            return source
        return self._raw_forward(*self._map_margins(*self._flow_cross(source))) + self.translation

    def forward_arrays(
        self, source_x: np.ndarray, source_y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        source_x = np.asarray(source_x, dtype=np.float64)
        source_y = np.asarray(source_y, dtype=np.float64)
        if self.is_identity:
            return source_x, source_y
        x, y = source_x - self.center.x(), source_y - self.center.y()
        flow, cross = self._map_margins(y, x) if self.vertical else self._map_margins(x, y)
        angle = flow / self.radius
        radial = self.radius - self.direction * self.cross_scale * cross
        mapped_flow = radial * np.sin(angle)
        mapped_cross = self.direction * (
            self.radius - radial * np.cos(angle)
        )
        if self.vertical:
            visual_x = self.center.x() + mapped_cross
            visual_y = self.center.y() + mapped_flow
        else:
            visual_x = self.center.x() + mapped_flow
            visual_y = self.center.y() + mapped_cross
        return (
            visual_x + self.translation.x(),
            visual_y + self.translation.y(),
        )

    def inverse_point(
        self,
        visual: QPointF,
        previous_source: Optional[QPointF] = None,
        *,
        extrapolate: bool = False,
    ) -> QPointF:
        visual = QPointF(visual)
        if self.is_identity:
            return visual
        raw = visual - self.translation
        mapped_flow, mapped_cross = self._flow_cross(raw)
        circle_cross = mapped_cross - self.direction * self.radius
        radial = math.hypot(mapped_flow, circle_cross)
        angle = math.atan2(
            mapped_flow,
            -self.direction * circle_cross,
        )
        if extrapolate and previous_source is not None:
            previous_flow, _ = self._map_margins(*self._flow_cross(previous_source))
            angle += round((previous_flow / self.radius - angle) / math.tau) * math.tau
        elif abs(angle) > self.source_angle_limit:
            previous_flow = self._flow_cross(previous_source)[0] if previous_source is not None else 0
            angle = math.copysign(self.source_angle_limit, previous_flow or angle)
        cross = self.direction * (self.radius - radial) / self.cross_scale
        return self._from_flow_cross(*self._map_margins(angle * self.radius, cross, inverse=True))

    def inverse_arrays(
        self,
        visual_x: np.ndarray,
        visual_y: np.ndarray,
        *,
        return_valid: bool = False,
        sample_rect: Optional[QRectF] = None,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray],
    ]:
        """Vectorized inverse used by the bounded raster sampler."""
        if self.is_identity:
            if return_valid:
                return visual_x, visual_y, np.ones_like(
                    visual_x, dtype=bool
                )
            return visual_x, visual_y
        center = self.center + self.translation
        x, y = visual_x - center.x(), visual_y - center.y()
        mapped_flow, mapped_cross = (y, x) if self.vertical else (x, y)
        circle_cross = mapped_cross - self.direction * self.radius
        radial = np.hypot(mapped_flow, circle_cross)
        angle = np.arctan2(
            mapped_flow,
            -self.direction * circle_cross,
        )
        # Keep the edge samples required by the raster interpolation kernel.
        limit = self.source_angle_limit
        if sample_rect is not None:
            start, _ = self._flow_cross(sample_rect.topLeft())
            end, _ = self._flow_cross(sample_rect.bottomRight())
            limit = min(math.pi, self._map_margins(max(-start, end), 0)[0] / self.radius)
        valid = np.abs(angle) <= limit
        if sample_rect is None or not return_valid:
            angle = np.clip(angle, -limit, limit)
        cross = self.direction * (self.radius - radial) / self.cross_scale
        flow, cross = self._map_margins(angle * self.radius, cross, inverse=True)
        if self.vertical:
            source_x = self.center.x() + cross
            source_y = self.center.y() + flow
        else:
            source_x = self.center.x() + flow
            source_y = self.center.y() + cross
        if return_valid:
            return source_x, source_y, valid
        return source_x, source_y

    def _raw_mapped_path(self, rect: QRectF) -> QPainterPath:
        # Subdivide the two arcs uniformly after compressing the margins.
        # The connecting radial edges are straight.
        start, lo = self._map_margins(*self._flow_cross(rect.topLeft()))
        end, hi = self._map_margins(*self._flow_cross(rect.bottomRight()))
        radius = self.radius - self.cross_scale * min(self.direction * lo, self.direction * hi)
        # The sagitta of a chord is 2r sin²(angle / 4).
        step = 4 * math.asin(math.sqrt(min(.5, BEND_OUTLINE_TOLERANCE / (2 * radius))))
        count = math.ceil((end - start) / (self.radius * step))
        count = max(8, min(BEND_OUTLINE_MAX_SEGMENTS, count))
        path = QPainterPath(self._raw_forward(start, lo))
        for i in range(1, count + 1):
            path.lineTo(self._raw_forward(start + (end - start) * i / count, lo))
        for i in reversed(range(count + 1)):
            path.lineTo(self._raw_forward(start + (end - start) * i / count, hi))
        path.closeSubpath()
        return path

    def map_rect_path(self, rect: QRectF) -> QPainterPath:
        if self.is_identity:
            path = QPainterPath()
            path.addRect(rect)
            return path
        path = self._raw_mapped_path(rect)
        path.translate(self.translation)
        return path

    def visual_bounds(
        self, source_rect: Optional[QRectF] = None
    ) -> QRectF:
        rect = self.source_rect if source_rect is None else source_rect
        return self.map_rect_path(rect).boundingRect()

    def local_tangent(self, source: QPointF) -> QPointF:
        """Return the mapped unit-flow tangent at ``source``."""
        if self.is_identity:
            return QPointF(0.0, 1.0) if self.vertical else QPointF(1.0, 0.0)
        flow, _ = self._map_margins(*self._flow_cross(source))
        angle = flow / self.radius
        mapped_flow = math.cos(angle)
        mapped_cross = self.direction * math.sin(angle)
        return QPointF(mapped_cross, mapped_flow) if self.vertical else QPointF(mapped_flow, mapped_cross)
