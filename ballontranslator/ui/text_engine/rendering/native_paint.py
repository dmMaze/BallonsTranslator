"""Bound native Qt outline rasterization without changing its glyph paths."""

from __future__ import annotations

import math
import struct
from collections import OrderedDict
from typing import Callable, Iterable, Optional, Sequence, Union

from qtpy.QtCore import (
    QByteArray, QDataStream, QIODevice, QLine, QLineF, QPoint, QPointF,
    QRect, QRectF, Qt,
)
from qtpy.QtGui import (
    QBrush,
    QImage,
    QPaintDevice,
    QPaintEngine,
    QPaintEngineState,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRegion,
    QTextItem,
    QTextLayout,
    QTransform,
)


_PATH_ELEMENT_THRESHOLD = 512
_STRIP_WIDTH = 256
_CONTOUR_CACHE_MAX_ENTRIES = 8
_MAX_CACHED_PATH_ELEMENTS = 32768
_CONTOUR_CACHE: OrderedDict[bytes, list[QPainterPath]] = OrderedDict()


def padded_line_coordinate(value: float, padding: float) -> float:
    """Keep QTextLine's 1/64 px truncation in unpadded coordinates.

    >>> padded_line_coordinate(4 - 0.02, 4) - 4
    -0.015625
    """
    # Adding padding can move a negative origin across zero and reverse
    # Qt's truncation direction. Cancel floating-point noise on both paths.
    logical = round(value - padding, 9)
    return padding + math.trunc(logical * 64) / 64 if padding else logical


def _closed_contours(path: QPainterPath) -> Optional[list[QPainterPath]]:
    """Retain native curve coordinates and holes; leave open paths untouched.

    >>> _closed_contours(QPainterPath())
    []
    """
    count = path.elementCount()
    key = None
    if _PATH_ELEMENT_THRESHOLD <= count <= _MAX_CACHED_PATH_ELEMENTS:
        # Qt path equality tolerates small coordinate differences. They can
        # cross a raster rounding boundary, so reuse requires exact path data.
        # Key by that data directly so equal-bounds shapes can coexist.
        encoded = QByteArray()
        stream = QDataStream(encoded, QIODevice.OpenModeFlag.WriteOnly)
        stream << path
        key = bytes(encoded)
        cached = _CONTOUR_CACHE.get(key)
        if cached is not None:
            _CONTOUR_CACHE.move_to_end(key)
            return cached
    contours = []
    contour = None
    start = QPointF()
    index = 0
    while index < count:
        element = path.elementAt(index)
        if element.isMoveTo():
            if contour is not None and contour.elementCount() > 1:
                if contour.currentPosition() != start:
                    return None
                contour.closeSubpath()
                contours.append(contour)
            start = QPointF(element.x, element.y)
            contour = QPainterPath(start)
            contour.setFillRule(path.fillRule())
        elif element.isLineTo():
            contour.lineTo(element.x, element.y)
        elif element.isCurveTo():
            control = path.elementAt(index + 1)
            end = path.elementAt(index + 2)
            contour.cubicTo(
                element.x, element.y, control.x, control.y, end.x, end.y,
            )
            index += 2
        index += 1
    if contour is not None and contour.elementCount() > 1:
        if contour.currentPosition() != start:
            return None
        contour.closeSubpath()
        contours.append(contour)
    if key is not None:
        _CONTOUR_CACHE[key] = contours
        _CONTOUR_CACHE.move_to_end(key)
        while len(_CONTOUR_CACHE) > _CONTOUR_CACHE_MAX_ENTRIES:
            _CONTOUR_CACHE.popitem(last=False)
    return contours


def _draw_path_in_strips(painter: QPainter, path: QPainterPath) -> None:
    """Rasterize overlapping native contours once per device-aligned strip.

    Qt joins a whole text run into one potentially expensive outline path.
    Keep every contour that can affect a strip, including holes and stroke
    overhang. Disjoint integer device clips ensure each pixel is written once.

    >>> _STRIP_WIDTH > 0
    True
    """
    transform = painter.deviceTransform()
    bounds = transform.mapRect(path.controlPointRect())
    pen = painter.pen()
    if (
        path.elementCount() < _PATH_ELEMENT_THRESHOLD
        or bounds.width() <= _STRIP_WIDTH
        or transform.m12() != 0.0
        or transform.m21() != 0.0
        or not transform.isAffine()
        or pen.style() not in (Qt.PenStyle.NoPen, Qt.PenStyle.SolidLine)
    ):
        painter.drawPath(path)
        return
    brush_style = pen.brush().style()
    visible_stroke = (
        pen.style() != Qt.PenStyle.NoPen
        and brush_style != Qt.BrushStyle.NoBrush
        and (
            brush_style != Qt.BrushStyle.SolidPattern
            or pen.color().alpha() != 0
        )
    )
    pen_width_x = pen_width_y = 0.0
    if visible_stroke:
        if pen.isCosmetic():
            pen_width_x = pen_width_y = max(1.0, pen.widthF())
        else:
            pen_width_x = pen.widthF() * abs(transform.m11())
            pen_width_y = pen.widthF() * abs(transform.m22())
    if visible_stroke and min(pen_width_x, pen_width_y) <= 1.0:
        # Separately clipped draws change Qt's thin-stroke coverage throughout
        # the run. Transparent alignment outlines still accelerate native fill.
        painter.drawPath(path)
        return
    join_reach = 0.5
    if pen.joinStyle() in (Qt.PenJoinStyle.MiterJoin, Qt.PenJoinStyle.SvgMiterJoin):
        join_reach = max(join_reach, pen.miterLimit())
    reach_x = pen_width_x * join_reach
    reach_y = pen_width_y * join_reach
    device = painter.device()
    width, height = device.width(), device.height()
    if (
        width <= 0 or height <= 0
        or bounds.top() - reach_y < 0.0
        or bounds.bottom() + reach_y > height
        or (not visible_stroke and (bounds.left() < 0.0 or bounds.right() > width))
    ):
        # Device-edge clipping can change coverage after partitioning. Include
        # visible stroke overhang vertically; clipped fills also retain Qt's
        # horizontal-edge rounding without slowing long tiled stroke passes.
        painter.drawPath(path)
        return
    inverse, invertible = transform.inverted()
    if not invertible:
        painter.drawPath(path)
        return
    world_transform = painter.worldTransform()
    device_coordinates = inverse * world_transform
    contours = _closed_contours(path)
    if not contours:
        painter.drawPath(path)
        return

    margin = reach_x + 2.0
    strips: dict[int, QPainterPath] = {}
    last_strip = math.ceil(width / _STRIP_WIDTH) - 1
    for contour in contours:
        rect = transform.mapRect(contour.controlPointRect())
        first = max(0, math.floor((rect.left() - margin) / _STRIP_WIDTH))
        last = min(last_strip, math.floor((rect.right() + margin) / _STRIP_WIDTH))
        for index in range(first, last + 1):
            if index not in strips:
                combined = QPainterPath()
                combined.setFillRule(path.fillRule())
                strips[index] = combined
            strips[index].addPath(contour)

    for index, combined in strips.items():
        left = index * _STRIP_WIDTH if index else -_STRIP_WIDTH
        right = (index + 1) * _STRIP_WIDTH
        if index == last_strip:
            right = width + _STRIP_WIDTH
        # Preserve the raster engine's implicit outer-device clipping. Adding
        # another explicit clip at that edge can change its antialias rounding.
        device_rect = QRectF(
            left, -_STRIP_WIDTH, right - left, height + 2 * _STRIP_WIDTH,
        )
        painter.save()
        try:
            # Clip in integer device coordinates. Mapping fractional logical
            # rectangles back through Qt 5's high-DPI matrix can leave a seam.
            painter.setWorldTransform(device_coordinates)
            painter.setClipRegion(
                QRegion(device_rect.toRect()), Qt.ClipOperation.IntersectClip,
            )
            painter.setWorldTransform(world_transform)
            painter.drawPath(combined)
        finally:
            painter.restore()


class _NativePathEngine(QPaintEngine):
    """Forward Qt's native document paint, bounding only complex paths.

    >>> issubclass(_NativePathEngine, QPaintEngine)
    True
    """

    def __init__(self, painter: QPainter, probing: bool = False) -> None:
        super().__init__(QPaintEngine.PaintEngineFeature.AllFeatures)
        self.probing = probing
        self.has_text_items = False
        self.painter = painter
        self.proxy: Optional[QPainter] = None
        world_inverse, _ = painter.worldTransform().inverted()
        device_transform = world_inverse * painter.deviceTransform()
        self._device_to_world, _ = device_transform.inverted()

    def begin(self, device: QPaintDevice) -> bool:
        return True

    def end(self) -> bool:
        return True

    def type(self) -> QPaintEngine.Type:
        return QPaintEngine.Type.User

    def updateState(self, state: QPaintEngineState) -> None:
        if self.probing:
            return
        flags = state.state()
        dirty = QPaintEngine.DirtyFlag
        clip_changed = flags & (
            dirty.DirtyClipPath | dirty.DirtyClipRegion | dirty.DirtyClipEnabled
        )
        if clip_changed:
            # Keep the caller's existing rasterized clip intact. Re-encoding
            # it as a new path can shift a fractional high-DPI edge by a pixel.
            self.painter.restore()
            self.painter.save()
            flags = dirty.AllDirty
        for flag, setter, getter in (
            (dirty.DirtyPen, self.painter.setPen, state.pen),
            (dirty.DirtyBrush, self.painter.setBrush, state.brush),
            (dirty.DirtyBrushOrigin, self.painter.setBrushOrigin, state.brushOrigin),
            (dirty.DirtyFont, self.painter.setFont, state.font),
            (dirty.DirtyBackground, self.painter.setBackground, state.backgroundBrush),
            (dirty.DirtyBackgroundMode, self.painter.setBackgroundMode, state.backgroundMode),
            (dirty.DirtyCompositionMode, self.painter.setCompositionMode, state.compositionMode),
            (dirty.DirtyOpacity, self.painter.setOpacity, state.opacity),
        ):
            if flags & flag:
                setter(getter())
        if flags & dirty.DirtyTransform:
            # Engine state already includes the device pixel ratio. Applying
            # it as another world scale would double-scale high-DPI surfaces.
            self.painter.setWorldTransform(state.transform() * self._device_to_world)
        if flags & dirty.DirtyHints:
            self.painter.setRenderHints(self.painter.renderHints(), False)
            self.painter.setRenderHints(state.renderHints())
        if clip_changed and state.isClipEnabled() and self.proxy is not None:
            self.painter.setClipPath(
                self.proxy.clipPath(), Qt.ClipOperation.IntersectClip,
            )

    def drawPath(self, path: QPainterPath) -> None:
        if not self.probing:
            _draw_path_in_strips(self.painter, path)

    def drawPixmap(self, rect: QRectF, pixmap: QPixmap, source: QRectF) -> None:
        if not self.probing:
            self.painter.drawPixmap(rect, pixmap, source)

    def drawImage(
        self, rect: QRectF, image: QImage, source: QRectF,
        flags: Qt.ImageConversionFlag = Qt.ImageConversionFlag.AutoColor,
    ) -> None:
        if not self.probing:
            self.painter.drawImage(rect, image, source, flags)

    def drawPolygon(
        self, points: Iterable[Union[QPoint, QPointF]],
        mode: QPaintEngine.PolygonDrawMode,
    ) -> None:
        if self.probing:
            return
        if mode == QPaintEngine.PolygonDrawMode.PolylineMode:
            self.painter.drawPolyline(points)
        else:
            rule = (
                Qt.FillRule.WindingFill
                if mode == QPaintEngine.PolygonDrawMode.WindingMode
                else Qt.FillRule.OddEvenFill
            )
            self.painter.drawPolygon(points, rule)

    def drawRects(self, rectangles: Iterable[Union[QRect, QRectF]]) -> None:
        if not self.probing:
            self.painter.drawRects(rectangles)

    def drawLines(self, lines: Iterable[Union[QLine, QLineF]]) -> None:
        if not self.probing:
            self.painter.drawLines(lines)

    def drawTextItem(self, point: QPointF, item: QTextItem) -> None:
        # The dry run detects native glyph items before any target paint.
        # PyQt cannot forward them through QPainter without changing rendering.
        self.has_text_items = True


class _NativePathDevice(QPaintDevice):
    """Expose fixed raster metrics while Qt emits native paint commands.

    >>> issubclass(_NativePathDevice, QPaintDevice)
    True
    """

    def __init__(self, painter: QPainter, engine: _NativePathEngine) -> None:
        super().__init__()
        self.target = painter.device()
        self.engine = engine
        # The target is fixed for this paint. Snapshot public getters once:
        # Qt 6's protected metric() can report base-device defaults for a
        # Python-created QImage, even when these getters report the real values.
        metrics = QPaintDevice.PaintDeviceMetric
        ratio = self.target.devicePixelRatioF()
        self._metrics = {
            metrics.PdmWidth: self.target.width(),
            metrics.PdmHeight: self.target.height(),
            metrics.PdmWidthMM: self.target.widthMM(),
            metrics.PdmHeightMM: self.target.heightMM(),
            metrics.PdmNumColors: self.target.colorCount(),
            metrics.PdmDepth: self.target.depth(),
            metrics.PdmDpiX: self.target.logicalDpiX(),
            metrics.PdmDpiY: self.target.logicalDpiY(),
            metrics.PdmPhysicalDpiX: self.target.physicalDpiX(),
            metrics.PdmPhysicalDpiY: self.target.physicalDpiY(),
            metrics.PdmDevicePixelRatio: int(ratio),
            metrics.PdmDevicePixelRatioScaled: int(
                ratio * QPaintDevice.devicePixelRatioFScale()
            ),
        }
        if hasattr(metrics, 'PdmDevicePixelRatioF_EncodedA'):
            # Qt 6.8+ encodeMetricF copies a double into two native-order int32s
            # and selects metric & 1. PyQt6 does not expose that static helper.
            halves = struct.unpack('=ii', struct.pack('=d', ratio))
            self._metrics[metrics.PdmDevicePixelRatioF_EncodedA] = halves[1]
            self._metrics[metrics.PdmDevicePixelRatioF_EncodedB] = halves[0]

    def paintEngine(self) -> QPaintEngine:
        return self.engine

    def metric(self, metric: QPaintDevice.PaintDeviceMetric) -> int:
        if metric in self._metrics:
            return self._metrics[metric]
        return super().metric(metric)


# Every entry describes one ordered native path and its physical paint bounds.
OutlineSignature = tuple[tuple[bytes, QRect], ...]


class _OutlineProbe(_NativePathEngine):
    """Record only the solid, round outlines emitted by the stroke document."""

    def __init__(self, painter: QPainter) -> None:
        super().__init__(painter, probing=True)
        self.entries: list[tuple[bytes, QRect]] = []
        self.draws: list[tuple[QPainterPath, QTransform, QPen, QBrush]] = []
        self.elements = 0
        self.supported = True

    def reject(self, *args: object) -> None:
        self.supported = False

    # Mixed native text, images and decorations keep the normal paint path.
    drawPixmap = drawImage = drawPolygon = drawRects = drawLines = reject
    drawTextItem = drawEllipse = drawPoints = drawTiledPixmap = reject

    def drawPath(self, path: QPainterPath) -> None:
        proxy = self.proxy
        if not self.supported or proxy is None or path.isEmpty():
            return
        self.elements += path.elementCount()
        pen, brush = proxy.pen(), proxy.brush()
        transform = proxy.deviceTransform()
        if (
            self.elements > _MAX_CACHED_PATH_ELEMENTS
            or proxy.hasClipping() or proxy.opacity() != 1.0
            or proxy.renderHints() != self.painter.renderHints()
            or proxy.compositionMode() != QPainter.CompositionMode.CompositionMode_SourceOver
            or pen.style() != Qt.PenStyle.SolidLine or pen.isCosmetic()
            or pen.joinStyle() != Qt.PenJoinStyle.RoundJoin
            or pen.capStyle() != Qt.PenCapStyle.RoundCap
            or pen.brush().style() != Qt.BrushStyle.SolidPattern
            or brush.style() != Qt.BrushStyle.SolidPattern
            or not transform.isAffine()
        ):
            self.reject()
            return

        # A matching string can move after shaping or reflow. Compare exact
        # device geometry, including fractional pen widths, before reusing ink.
        encoded = QByteArray()
        stream = QDataStream(encoded, QIODevice.OpenModeFlag.WriteOnly)
        stream << path << transform << pen << brush
        radius = pen.widthF() / 2
        bounds = path.controlPointRect().adjusted(-radius, -radius, radius, radius)
        pixels = transform.mapRect(bounds).toAlignedRect().adjusted(-1, -1, 1, 1)
        self.entries.append((bytes(encoded), pixels))
        self.draws.append((QPainterPath(path), proxy.worldTransform(), pen, brush))


def draw_edit_outline(
    painter: QPainter,
    paint: Callable[[QPainter], None],
    previous: Optional[OutlineSignature],
) -> tuple[Optional[OutlineSignature], Optional[QRect]]:
    """Redraw paths touching the changed pixels. None requests a full capture.

    >>> callable(draw_edit_outline)
    True
    """
    probe = _OutlineProbe(painter)
    device = _NativePathDevice(painter, probe)
    proxy = QPainter(device)
    probe.proxy = proxy
    try:
        proxy.setWorldTransform(painter.worldTransform())
        proxy.setRenderHints(proxy.renderHints(), False)
        proxy.setRenderHints(painter.renderHints())
        paint(proxy)
    finally:
        proxy.end()
        probe.proxy = None
    if not probe.supported:
        paint(painter)
        return None, None

    dirty = None
    if previous is not None:
        # Inserting a character can split one shaped run into three. Match
        # both ends in paint order so shifted run indices do not force a repaint.
        head = tail = 0
        shared = min(len(previous), len(probe.entries))
        while head < shared and previous[head] == probe.entries[head]:
            head += 1
        while tail < shared - head and previous[-1 - tail] == probe.entries[-1 - tail]:
            tail += 1
        dirty = QRect()
        for entries in (previous, probe.entries):
            for _, bounds in entries[head:len(entries) - tail]:
                dirty = dirty.united(bounds)
        dirty = dirty.intersected(painter.device().rect())

    # Keep the original device clip and paint order. A tighter Qt clip can
    # change antialiasing, so only crop the pixels after rasterization.
    for (_, bounds), (path, transform, pen, brush) in zip(probe.entries, probe.draws):
        if dirty is None or dirty.intersects(bounds):
            painter.setWorldTransform(transform)
            painter.setPen(pen)
            painter.setBrush(brush)
            painter.drawPath(path)
    return tuple(probe.entries), dirty


def draw_native_layout(
    layout: QTextLayout,
    painter: QPainter,
    selections: Sequence[QTextLayout.FormatRange],
    clip: QRectF,
) -> None:
    """Bound long horizontal paths on independent raster surfaces.

    Stroke-aligned fill and cloned outlines share this transient raster device.
    Widget painting keeps Qt's native device geometry. The document and raster
    cache keys retain their existing ownership.

    >>> callable(draw_native_layout)
    True
    """
    device = painter.device()
    if isinstance(device, _NativePathDevice) and isinstance(device.engine, _OutlineProbe):
        # Long lines need the strip rasterizer on the real target.
        device.engine.reject()
        return
    transform = painter.worldTransform()
    # Widget painters carry backing-store offsets and logical device sizes that
    # this raster proxy does not share. Qt must own their complete screen paint,
    # including redirected captures and high-DPI clipping.
    if (
        not painter.isActive()
        or not isinstance(device, (QImage, QPixmap))
        or not transform.isInvertible()
        or not transform.isAffine()
        or transform.m12() != 0.0
        or transform.m21() != 0.0
        or painter.viewTransformEnabled()
        or bool(selections)
        or bool(layout.preeditAreaText())
    ):
        layout.draw(painter, QPointF(), selections, clip)
        return
    ratio = device.devicePixelRatioF()
    scaled_ratio = ratio * QPaintDevice.devicePixelRatioFScale()
    if (
        ratio <= 0.0
        or not math.isfinite(scaled_ratio)
        or scaled_ratio != int(scaled_ratio)
    ):
        # Require exact DPR in the fixed-point metric used by older Qt versions.
        layout.draw(painter, QPointF(), selections, clip)
        return
    expected_device_transform = transform * QTransform.fromScale(ratio, ratio)
    if painter.deviceTransform() != expected_device_transform:
        layout.draw(painter, QPointF(), selections, clip)
        return
    hints = painter.renderHints()
    opacity = painter.opacity()
    composition = painter.compositionMode()
    pen = painter.pen()
    brush = painter.brush()
    font = painter.font()
    brush_origin = painter.brushOrigin()
    background = painter.background()
    background_mode = painter.backgroundMode()
    # Additional formats and selections can remove an outline on just part of
    # a shaped run. Let Qt resolve those formats in a dry paint: if it emits any
    # native glyph items, draw the whole layout directly, preserving hinting and
    # color glyphs without partially painting the destination first.
    # These synchronous passes share unchanged layout and painter state, so Qt
    # emits the same primitives; only a path-only probe reaches the paint pass.
    for probing in (True, False):
        painter.save()
        device = _NativePathDevice(painter, _NativePathEngine(painter, probing))
        proxy = QPainter(device)
        device.engine.proxy = proxy
        try:
            proxy.setWorldTransform(transform)
            proxy.setPen(pen)
            proxy.setBrush(brush)
            proxy.setFont(font)
            proxy.setBrushOrigin(brush_origin)
            proxy.setBackground(background)
            proxy.setBackgroundMode(background_mode)
            proxy.setRenderHints(proxy.renderHints(), False)
            proxy.setRenderHints(hints)
            proxy.setOpacity(opacity)
            proxy.setCompositionMode(composition)
            layout.draw(proxy, QPointF(), selections, clip)
        finally:
            proxy.end()
            device.engine.proxy = None
            painter.restore()
        if probing and device.engine.has_text_items:
            layout.draw(painter, QPointF(), selections, clip)
            return
