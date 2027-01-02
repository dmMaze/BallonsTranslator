"""Geometry and transform lifecycle for one ``TextBlkItem``."""

from collections.abc import Generator
from contextlib import contextmanager
import math
from typing import Optional, Tuple, TYPE_CHECKING

import numpy as np
from qtpy.QtCore import QPointF, QRect, QRectF, QSizeF, Qt
from qtpy.QtGui import (
    QAbstractTextDocumentLayout,
    QPainter,
    QPainterPath,
    QPolygonF,
    QTransform,
)
from qtpy.QtWidgets import (
    QGraphicsItem,
    QGraphicsTextItem,
    QStyleOptionGraphicsItem,
    QWidget,
)

from ballontranslator.utils.fontformat import (
    GridTextTransform,
    ProjectiveTextTransform,
    TextTransformStack,
)
from ballontranslator.utils.textblock import TextAlignment
from .rendering.surface import NonlinearTextSurfaceRenderer
from .rendering.glyph_slant import GlyphSlantLayoutRenderer
from .rendering.raster import (
    EffectRasterAllocationError,
    RASTER_BOUNDARY_FAILURES,
)
from .transforms.mapping import (
    CompiledTextTransform,
    CompositeTextTransformMapper,
    compensated_native_transform_matrix,
    grid_transform_stage,
)
from .transforms.registry import compile_text_transform_stack

if TYPE_CHECKING:
    from .item import TextBlkItem


class TextItemGeometryController:
    """Own logical/display geometry and derived transform state.

    The graphics item retains only thin Qt virtual-method hooks. Effect and
    layout calls are explicit host boundaries so new transform stages do
    not need to grow ``TextBlkItem`` itself.

    >>> from ballontranslator.utils.fontformat import ProjectiveTextTransform
    >>> ProjectiveTextTransform().is_neutral()
    True
    """

    def __init__(self, item: "TextBlkItem") -> None:
        self.item = item
        self.display_rect = QRectF(0, 0, 1, 1)
        self.preview: Optional[TextTransformStack] = None
        self.compiled = CompiledTextTransform(
            TextTransformStack(), QTransform()
        )
        self._compiled_input_key = None
        self._native_bounds = None
        self._compile_deferred = False
        self._compile_defer_depth = 0
        self.layout_renderer = None
        self.visual_mapper = None
        self.surface_renderer = None
        self._retained_effect_preview_surface = None
        self._surface_cursor_position = -1
        self._input_previous_source = None
        self.installing = False
        self._update_depth = 1
        self._update_dirty = False

    def bind_model(self) -> None:
        """Reset transient state after the item adopts a ``TextBlock``."""
        self.preview = None
        self.detach_layout_renderer()
        self.detach_surface_mapper()
        self.compiled = CompiledTextTransform(
            self.canonical(), QTransform()
        )
        self._compiled_input_key = None
        self._native_bounds = None
        self._compile_deferred = False
        self._compile_defer_depth = 0
        self._retained_effect_preview_surface = None

    def item_change(self, change, value, base_item_change):
        item = self.item
        if self.installing:
            return base_item_change(change, value)

        if item.blk is None or not self.requires_custom_resize():
            return base_item_change(change, value)

        if change in (
            QGraphicsItem.GraphicsItemChange.ItemRotationHasChanged,
            QGraphicsItem.GraphicsItemChange.ItemTransformOriginPointHasChanged,
        ):
            # At HasChanged the Qt property already contains its final value.
            with self.update_transaction():
                self.install(
                    self.compiled,
                    angle=item.rotation(),
                    transform_pivot=item.logical_unpadded_rect().center(),
                    rotation_pivot=item.transformOriginPoint(),
                )
                result = base_item_change(change, value)
                self.request_update()
            return result

        result = base_item_change(change, value)
        if change in (
            QGraphicsItem.GraphicsItemChange.ItemScaleHasChanged,
            QGraphicsItem.GraphicsItemChange.ItemTransformHasChanged,
        ):
            self.request_update()
        return result

    def finish_initialization(self) -> None:
        self.refresh_compiled_geometry()
        self.request_update()
        self._update_depth = 0
        self._flush_update()

    def canonical(self) -> TextTransformStack:
        """Return the committed model state, excluding any active preview."""
        # Persistence and transform undo use the TextBlock-owned format.
        # item.fontformat may be a temporary render copy during formatting.
        fontformat = self.item.blk.fontformat
        if not isinstance(fontformat.text_transform, TextTransformStack):
            raise ValueError('live font format requires a typed transform stack')
        return fontformat.text_transform

    def effective(self) -> TextTransformStack:
        """Return the preview state when active, otherwise committed state."""
        return self.preview if self.preview is not None else self.canonical()

    def is_neutral(self) -> bool:
        return self.effective().is_neutral()

    def visual_is_neutral(self) -> bool:
        return (
            self.item.transform().isIdentity()
            and self.visual_mapper is None
            and not self.has_layout_distortion()
        )

    def uses_surface_warp(self) -> bool:
        return self.visual_mapper is not None

    @contextmanager
    def update_transaction(self):
        """Batch cache and input-method work across nested Qt changes."""
        self._update_depth += 1
        try:
            yield
        finally:
            self._update_depth -= 1
            if self._update_depth == 0:
                self._flush_update()

    @contextmanager
    def defer_compilation(self) -> "Generator[None, None, None]":
        """Compile once after a transient layout transaction settles."""
        self._compile_defer_depth += 1
        try:
            yield
        finally:
            self._compile_defer_depth -= 1
            if self._compile_defer_depth == 0:
                self.flush_deferred_compilation()

    def request_update(self) -> None:
        self._update_dirty = True
        if self._update_depth == 0:
            self._flush_update()

    def _flush_update(self) -> None:
        if not self._update_dirty:
            return
        self._update_dirty = False
        self.item.refresh_cache_policy()
        if self.item.isEditing():
            self.item.updateMicroFocus()

    def compensated_matrix(
        self,
        compiled: CompiledTextTransform = None,
        *,
        angle: Optional[float] = None,
        transform_pivot: Optional[QPointF] = None,
        rotation_pivot: Optional[QPointF] = None,
    ):
        """Build the derived Qt base transform for the current item state."""
        item = self.item
        if angle is None:
            angle = item.rotation()
        if transform_pivot is None:
            transform_pivot = item.logical_unpadded_rect().center()
        if rotation_pivot is None:
            rotation_pivot = item.transformOriginPoint()
        compiled = self.compiled if compiled is None else compiled
        return compensated_native_transform_matrix(
            compiled.native_matrix,
            transform_pivot,
            angle,
            rotation_pivot,
        )

    def bounding_rect(self) -> QRectF:
        """Reuse settled native bounds across scene culling and integer pans."""
        layout = getattr(self.item, 'layout', None)
        if (layout is not None and self.visual_mapper is None
                and self.layout_renderer is None and not self._compile_deferred):
            # Each completed layout replaces native_ink, including rotated
            # text. Ruby and emphasis may update independently of that path.
            key = (self.display_rect.width(), self.display_rect.height(), layout.effectPadding(),
                   self.item.effect_renderer.outside_padding, layout.annotation_ink_bounds())
            cache = self._native_bounds
            if cache is None or cache[0] is not layout.native_ink or cache[1] != key:
                self._native_bounds = layout.native_ink, key, self.source_paint_rect()
            return QRectF(self._native_bounds[2])
        rect = self.source_paint_rect()
        if self.visual_mapper is not None:
            source, target = NonlinearTextSurfaceRenderer.raster_bounds(self.visual_mapper, rect)
            rect = source.united(target)
        return rect

    def source_rect(self) -> QRectF:
        """Return the unwarped local paint surface, including effect padding."""
        return QRectF(0, 0, self.display_rect.width(), self.display_rect.height())

    def _source_ink_bounds(self) -> QRectF:
        """Return the one layout-owned source-ink union."""
        bounds = self.layout_ink_bounds()
        layout = getattr(self.item, 'layout', None)
        return bounds if layout is None else bounds.united(layout.annotation_ink_bounds())

    def _native_overhang(self, frame: QRectF) -> Optional[QPainterPath]:
        layout = getattr(self.item, 'layout', None)
        if layout is None or self.layout_renderer is not None or self._compile_deferred:
            return None
        ink = layout.native_ink
        if ink.isEmpty() or frame.contains(ink.boundingRect()):
            return None
        # Transient IME ink must not resize the nonlinear sampling grid.
        return None if self.item.pre_editing and self.effective().has_nonlinear else ink

    def source_paint_rect(self, *, projection_depth: float = 0.0) -> QRectF:
        """Include complete glyphs without changing the wrapping frame."""
        rect = self.source_rect()
        frame = self.unpad_rect(rect)
        bounds = self._source_ink_bounds()
        overhang = self._native_overhang(frame)
        if overhang is not None:
            # Allow for Qt's fractional raster rounding without moving the
            # logical frame, texture origin, or wrap boundary.
            origin = frame.topLeft()
            ink = overhang.boundingRect().translated(-origin)
            ink = QRectF(ink.toAlignedRect()).adjusted(-1, -1, 1, 1)
            bounds = bounds.united(ink.translated(origin))
        if not bounds.isEmpty():
            rect = rect.united(self.pad_rect(bounds))
        # A tilted projection uses the ink as its plane. The compiler checks
        # the full painted bounds separately, including through other stages.
        margin = 0 if projection_depth else self.item.effect_renderer.outside_padding
        return rect.adjusted(-margin, -margin, margin, margin)

    def logical_rect(self) -> QRectF:
        """Return the untransformed, effect-free local rectangle."""
        return self.unpad_rect(self.source_rect())

    def pad_rect(self, rect: QRectF) -> QRectF:
        padding = self.item.layout_padding()
        return rect.adjusted(-padding, -padding, padding, padding)

    def unpad_rect(self, rect: QRectF) -> QRectF:
        padding = self.item.layout_padding()
        return rect.adjusted(padding, padding, -padding, -padding)

    def _extra_ink_paths(self, frame: QRectF) -> tuple[QPainterPath, ...]:
        layout = getattr(self.item, 'layout', None)
        if layout is None:
            return ()
        paths = []
        for ink in (
            self._native_overhang(frame),
            self.layout_ink_path(),
            layout.annotation_ink,
        ):
            if (
                ink is not None
                and not ink.isEmpty()
                and not frame.contains(ink.boundingRect())
            ):
                paths.append(ink)
        return tuple(paths)

    def shape(self) -> QPainterPath:
        if not self.item.isEnabled():
            return QPainterPath()
        frame = self.logical_rect()
        extra_ink = self._extra_ink_paths(frame)
        mapper = self.visual_mapper
        if mapper is not None:
            path = mapper.map_rect_path(frame)
            for ink in extra_ink:
                # Preserve gaps between lines and exclude the effect margin.
                path = path.united(mapper.map_path(ink))
            return path
        path = QPainterPath()
        # Effect padding is a paint/culling bound, never an input target.
        path.setFillRule(Qt.FillRule.WindingFill)
        path.addRect(frame)
        for ink in extra_ink:
            path.addPath(ink)
        return path

    def contains(self, point: QPointF) -> bool:
        return self.shape().contains(QPointF(point))

    def hit_priority(self, scene_pos: QPointF) -> tuple[bool, float, float]:
        """Prefer text under the pointer, then the smaller enclosing frame."""
        point = self.map_visual_to_source(self.item.mapFromScene(scene_pos))
        layout = self.item.layout
        text = (
            (
                self.layout_ink_path().contains(point)
                if self.layout_renderer is not None
                else (
                    layout.native_ink.contains(point)
                    or layout.base_ink.contains(point)
                )
            )
            or layout.annotation_ink.contains(point)
        )
        frame = self.logical_rect()
        return not text, frame.width() * frame.height(), (point - frame.center()).manhattanLength()

    def visual_outline_in_item(self) -> QPainterPath:
        if self.visual_mapper is not None:
            return self.visual_mapper.map_rect_path(self.logical_rect())
        path = QPainterPath()
        path.addRect(self.logical_rect())
        return path

    def visual_outline_in_scene(self) -> QPainterPath:
        return self.item.sceneTransform().map(self.visual_outline_in_item())

    def bubble_outline_in_item(self) -> QPainterPath:
        """Map the live wrapping path, including an uncommitted anchor preview."""
        from ballontranslator.utils.bubble_shape import bubble_path

        profile = self.item.layout.flow_profile
        if profile is None:
            return QPainterPath()
        path = bubble_path(profile.shape.nodes, self.logical_rect())
        if self.visual_mapper is None:
            return path
        return self.visual_mapper.map_path(path)

    def map_source_to_visual(self, point: QPointF) -> QPointF:
        mapper = self.visual_mapper
        return QPointF(point) if mapper is None else mapper.forward_point(point)

    def map_visual_to_source(
        self,
        point: QPointF,
        previous_source: QPointF = None,
    ) -> QPointF:
        mapper = self.visual_mapper
        if mapper is None:
            return QPointF(point)
        if previous_source is None and self.item.layout.native_mouse_input:
            previous_source = self._input_previous_source
        source = mapper.inverse_point(point, previous_source)
        if self.item.layout.native_mouse_input:
            self._input_previous_source = QPointF(source)
        return source

    def begin_input_mapping(self) -> None:
        self.item.layout.native_mouse_input = True
        self._input_previous_source = None

    def end_input_mapping(self) -> None:
        if self.item.layout is not None:
            self.item.layout.native_mouse_input = False
        self._input_previous_source = None

    def map_source_to_scene(self, point: QPointF) -> QPointF:
        return self.item.mapToScene(self.map_source_to_visual(point))

    def _grid_stage(self, stack_index: int):
        stages = self.compiled.stages
        if stack_index < 0 or stack_index >= len(stages):
            return None
        record = stages[stack_index]
        if not isinstance(record.transform, GridTextTransform):
            return None
        mapper = record.mapper or grid_transform_stage(
            record.transform, record.context
        )
        prefix = tuple(
            stage.mapper
            for stage in stages[:stack_index]
            if stage.mapper is not None
        )
        return record, mapper, prefix

    def grid_control_geometry(self, stack_index: int):
        """Return batched handles and the compiled Grid-output mapper."""
        stage = self._grid_stage(stack_index)
        if stage is None:
            return None
        record, mapper, prefix = stage
        # Controls are expressed at this Grid's output, so their mapper keeps
        # the selected stage and every later stage while excluding its prefix.
        suffix_stages = (mapper,) + tuple(
            stage.mapper
            for stage in self.compiled.stages[stack_index + 1:]
            if stage.mapper is not None
        )
        output_mapper = (
            self.compiled.surface_mapper
            if record.mapper is not None and not prefix
            else CompositeTextTransformMapper(
                suffix_stages,
                record.context.logical_bounds,
                record.context.logical_bounds,
                record.context.vertical,
            )
        )
        points = mapper.control_source_points()
        coordinates = np.asarray(
            [(point.x(), point.y()) for point in points],
            dtype=np.float64,
        )
        visual_x, visual_y = output_mapper.forward_arrays(
            coordinates[:, 0], coordinates[:, 1]
        )
        visual_points = QPolygonF([
            QPointF(float(x), float(y))
            for x, y in zip(visual_x, visual_y)
        ])
        return (
            visual_points,
            output_mapper,
            QRectF(record.context.logical_bounds),
            record.transform,
        )

    def projective_control_center_in_scene(self, stack_index: int):
        """Return the selected stage's fixed pivot in scene coordinates."""
        stages = self.compiled.stages
        if stack_index < 0 or stack_index >= len(stages):
            return None
        record = stages[stack_index]
        if not isinstance(record.transform, ProjectiveTextTransform):
            return None
        # The control follows the logical box. The projected paint plane can
        # be wider on one side to keep an overflowing glyph at its native size.
        source = record.context.logical_bounds.center()
        for prefix in reversed(stages[:stack_index + 1]):
            if prefix.mapper is not None:
                source = prefix.mapper.inverse_point(
                    source, extrapolate=True
                )
        return self.map_source_to_scene(source)

    def capture_scene_to_grid_output_mapper(self, stack_index: int):
        """Freeze scene-to-grid coordinates for one control-point drag."""
        stage = self._grid_stage(stack_index)
        scene_to_visual, invertible = self.item.sceneTransform().inverted()
        if stage is None or not invertible:
            return None
        record, mapper, prefix = stage

        if record.mapper is not None and self.compiled.surface_mapper is not None:
            suffix_stages = tuple(
                stage.mapper
                for stage in self.compiled.stages[stack_index + 1:]
                if stage.mapper is not None
            )
            suffix_mapper = (
                CompositeTextTransformMapper(
                    suffix_stages,
                    record.context.logical_bounds,
                    record.context.logical_bounds,
                    record.context.vertical,
                )
                if suffix_stages
                else None
            )

            def map_point(scene_point: QPointF, previous_source=None):
                grid_output = scene_to_visual.map(QPointF(scene_point))
                if suffix_mapper is not None:
                    grid_output = suffix_mapper.inverse_point(
                        grid_output,
                        previous_source,
                        extrapolate=True,
                    )
                return grid_output

            return map_point, mapper.normalized_output_delta

        scene_to_source = self.capture_scene_to_source_mapper()
        if scene_to_source is None:
            return None

        def map_point(scene_point: QPointF, previous_source=None):
            source = scene_to_source(scene_point, previous_source)
            stage_input = QPointF(source)
            for prefix_mapper in prefix:
                stage_input = prefix_mapper.forward_point(stage_input)
            return mapper.forward_point(stage_input)

        return map_point, mapper.normalized_output_delta

    def capture_scene_to_grid_output_array_mapper(self, stack_index: int):
        """Freeze a batched scene-to-selected-Grid-output mapping.

        >>> callable(TextItemGeometryController.capture_scene_to_grid_output_array_mapper)
        True
        """
        stage = self._grid_stage(stack_index)
        scene_to_visual, invertible = self.item.sceneTransform().inverted()
        if stage is None or not invertible:
            return None
        record, mapper, prefix = stage

        def scene_arrays(scene_points):
            visual_points = scene_to_visual.map(QPolygonF(scene_points))
            coordinates = np.asarray(
                [(point.x(), point.y()) for point in visual_points],
                dtype=np.float64,
            )
            return coordinates[:, 0], coordinates[:, 1]

        if record.mapper is not None and self.compiled.surface_mapper is not None:
            suffix_stages = tuple(
                stage.mapper
                for stage in self.compiled.stages[stack_index + 1:]
                if stage.mapper is not None
            )
            suffix_mapper = (
                CompositeTextTransformMapper(
                    suffix_stages,
                    record.context.logical_bounds,
                    record.context.logical_bounds,
                    record.context.vertical,
                )
                if suffix_stages
                else None
            )

            def map_points(scene_points):
                visual_x, visual_y = scene_arrays(scene_points)
                if suffix_mapper is None:
                    valid = np.isfinite(visual_x) & np.isfinite(visual_y)
                    return visual_x, visual_y, valid
                return suffix_mapper.inverse_arrays(
                    visual_x, visual_y, return_valid=True
                )

            return map_points

        visual_mapper = self.visual_mapper

        def map_points(scene_points):
            source_x, source_y = scene_arrays(scene_points)
            valid = np.isfinite(source_x) & np.isfinite(source_y)
            if visual_mapper is not None:
                source_x, source_y, mapper_valid = visual_mapper.inverse_arrays(
                    source_x, source_y, return_valid=True
                )
                valid &= mapper_valid
            for prefix_mapper in prefix:
                source_x, source_y = prefix_mapper.forward_arrays(
                    source_x, source_y
                )
            output_x, output_y = mapper.forward_arrays(source_x, source_y)
            valid &= np.isfinite(output_x) & np.isfinite(output_y)
            return output_x, output_y, valid

        return map_points

    def capture_scene_to_source_mapper(self, *, resize: bool = False):
        """Freeze the item mapping used for one shape-controller drag.

        Resizing changes both the nonlinear mapper and the item's position.
        Mapping later mouse events through that moving geometry creates
        feedback, so a drag must stay in its start coordinate system.
        """
        scene_to_visual, invertible = self.item.sceneTransform().inverted()
        if not invertible:
            return None
        visual_mapper = self.visual_mapper
        if resize and visual_mapper is not None:
            for_resize = getattr(visual_mapper, 'for_resize', None)
            if for_resize is not None:
                visual_mapper = for_resize()

        def map_point(
            scene_point: QPointF,
            previous_source: QPointF = None,
        ) -> QPointF:
            visual_point = scene_to_visual.map(QPointF(scene_point))
            if visual_mapper is None:
                return visual_point
            return visual_mapper.inverse_point(
                visual_point,
                previous_source,
                # A reshape may continue outside the warped surface. Ordinary
                # text hit testing deliberately keeps the bounded inverse.
                extrapolate=True,
            )

        return map_point

    def source_handle_points(self):
        rect = self.logical_rect()
        return (
            rect.topLeft(),
            QPointF(rect.center().x(), rect.top()),
            rect.topRight(),
            QPointF(rect.right(), rect.center().y()),
            rect.bottomRight(),
            QPointF(rect.center().x(), rect.bottom()),
            rect.bottomLeft(),
            QPointF(rect.left(), rect.center().y()),
        )

    def visual_handle_points_in_scene(self):
        source_points = self.source_handle_points()
        return [
            self.map_source_to_scene(point) for point in source_points
        ]

    def visual_handle_tangents_in_scene(self):
        """Return local text-flow tangents at the eight visual handles."""
        mapper = self.visual_mapper
        vertical = self.item.fontformat.vertical
        source_flow = QPointF(0.0, 1.0) if vertical else QPointF(1.0, 0.0)
        tangents = []
        for source in self.source_handle_points():
            visual = self.map_source_to_visual(source)
            if mapper is None:
                next_visual = self.map_source_to_visual(source + source_flow)
            else:
                next_visual = visual + mapper.local_tangent(source)
            scene = self.item.mapToScene(visual)
            tangents.append(self.item.mapToScene(next_visual) - scene)
        return tangents

    def visual_rotation_center_in_scene(self) -> QPointF:
        # Bend is translated so its visual outline bounds remain centered
        # on the logical rectangle; Qt rotation uses that stable visual center.
        return self.item.mapToScene(self.logical_rect().center())

    def visual_bounds_in_scene(self) -> QRectF:
        return self.visual_outline_in_scene().boundingRect()

    def absolute_rect(self, max_h=None, max_w=None, qrect=False):
        """Return the persistent logical rectangle in parent coordinates."""
        rect = self.logical_rect()
        width, height = rect.width(), rect.height()
        pos = self.item.pos()
        x = pos.x() + rect.x()
        y = pos.y() + rect.y()
        if max_h is not None:
            y = min(max(0, y), max_h)
            height = min(max_h, y + height) - y
        if max_w is not None:
            x = min(max(0, x), max_w)
            width = min(max_w, x + width) - x
        if qrect:
            return QRectF(x, y, width, height)
        return [
            int(round(x)),
            int(round(y)),
            math.ceil(width),
            math.ceil(height),
        ]

    def logical_position(self) -> QPointF:
        return self.absolute_rect(qrect=True).topLeft()

    def set_logical_position(self, point: QPointF) -> bool:
        point = QPointF(point)
        delta = point - self.logical_position()
        if delta.isNull():
            return False
        item = self.item
        item.setPos(item.pos() + delta)
        item.blk._bounding_rect = self.absolute_rect()
        return True

    def set_rect(
        self,
        rect,
        *,
        padding: bool = True,
        repaint: bool = True,
        update_blk_rect: bool = True,
    ) -> None:
        """Set logical geometry while keeping paint padding derived."""
        item = self.item
        if isinstance(rect, list):
            rect = QRectF(*rect)
        else:
            rect = QRectF(rect)
        if padding:
            rect = self.pad_rect(rect)
        item.setPos(rect.topLeft())
        item.prepareGeometryChange()
        self.display_rect = rect
        item.layout.setMaxSize(rect.width(), rect.height())
        if self.effective().has_active_stages:
            self.refresh_compiled_geometry()
        self.sync_origin()
        if repaint:
            item.repaint_background()
        if update_blk_rect:
            item.blk._bounding_rect = self.absolute_rect()

    def _size_alignment_anchor(self, rect: QRectF) -> QPointF:
        item = self.item
        alignment = item.fontformat.alignment
        if item.fontformat.vertical:
            if alignment == TextAlignment.Left:
                return rect.topLeft()
            if alignment == TextAlignment.Center:
                return QPointF(rect.center().x(), rect.top())
            return rect.topRight()
        if alignment == TextAlignment.Right:
            return rect.topRight()
        if alignment == TextAlignment.Left:
            return rect.topLeft()
        return rect.center()

    def resize(
        self,
        width: float,
        height: float,
        *,
        set_layout_maxsize: bool = False,
        set_blk_size: bool = True,
    ) -> None:
        """Resize through the current transform strategy's geometry policy."""
        if self.requires_custom_resize() or self.has_layout_distortion():
            self._resize_transformed(
                width,
                height,
                set_layout_maxsize=set_layout_maxsize,
                set_blk_size=set_blk_size,
            )
            return
        self._resize_standard(
            width,
            height,
            set_layout_maxsize=set_layout_maxsize,
            set_blk_size=set_blk_size,
        )

    def _resize_standard(
        self,
        width: float,
        height: float,
        *,
        set_layout_maxsize: bool,
        set_blk_size: bool,
    ) -> None:
        item = self.item
        if set_layout_maxsize:
            item.layout.setMaxSize(width, height)

        old_rect = self.logical_rect()
        old_anchor_parent = item.mapToParent(
            self._size_alignment_anchor(old_rect)
        )
        self.display_rect.setWidth(width)
        self.display_rect.setHeight(height)
        self.sync_origin()
        new_anchor_parent = item.mapToParent(
            self._size_alignment_anchor(self.logical_rect())
        )
        item.setPos(item.pos() + old_anchor_parent - new_anchor_parent)
        if item.blk is not None and set_blk_size:
            item.blk._bounding_rect = self.absolute_rect()

    def _resize_transformed(
        self,
        width: float,
        height: float,
        *,
        set_layout_maxsize: bool,
        set_blk_size: bool,
    ) -> None:
        item = self.item
        if item.transformations():
            raise RuntimeError(
                'TextBlkItem requires an empty QGraphicsTransform list'
            )
        old_rect = self.logical_rect()
        old_anchor_parent = item.mapToParent(
            self._size_alignment_anchor(old_rect)
        )

        item.prepareGeometryChange()
        signals_were_blocked = None
        final_size = None
        if set_layout_maxsize:
            signals_were_blocked = item.layout.blockSignals(True)
        try:
            if set_layout_maxsize:
                item.layout.setMaxSize(width, height)
                final_size = QSizeF(item.layout.documentSize())
                width = final_size.width()
                height = final_size.height()

            with self.update_transaction():
                self.display_rect.setWidth(width)
                self.display_rect.setHeight(height)
                if self.effective().has_active_stages:
                    self.refresh_compiled_geometry()
                self.sync_origin()
                new_anchor_parent = item.mapToParent(
                    self._size_alignment_anchor(self.logical_rect())
                )
                item.setPos(item.pos() + old_anchor_parent - new_anchor_parent)

            if item.blk is not None and set_blk_size:
                item.blk._bounding_rect = self.absolute_rect()
        finally:
            if set_layout_maxsize:
                item.layout.blockSignals(signals_were_blocked)

        if set_layout_maxsize and not signals_were_blocked:
            item.layout.documentSizeChanged.emit(QSizeF(final_size))

    def requires_no_cache(self) -> bool:
        return not self.compiled.is_identity

    def requires_custom_resize(self) -> bool:
        return not self.compiled.is_identity

    def sync_ink_geometry(self) -> None:
        # A resize publishes its own settled geometry after relayout. A text
        # edit can move the projected ink even when the same frame is reused.
        if (
            self.compiled.needs_local_handle_frames
            and self.compiled.stages[0].context.logical_bounds == self.logical_rect()
            and self.refresh_compiled_geometry()
        ):
            self.item.visual_geometry_changed.emit()

    def _set_surface_mapper(self, mapper) -> bool:
        """Install the compiler's sole optional nonlinear surface mapper."""
        if mapper is None:
            return self.detach_surface_mapper()
        previous = self.visual_mapper
        geometry_changed = (
            previous is None
            or previous.geometry_key != mapper.geometry_key
        )
        if not geometry_changed:
            if self.item.layout is not None:
                self.item.layout.input_point_mapper = self.map_visual_to_source
            return False
        self.item.prepareGeometryChange()
        self.visual_mapper = mapper
        self._surface_cursor_position = -1
        if self.surface_renderer is None:
            self.surface_renderer = NonlinearTextSurfaceRenderer()
        else:
            self.surface_renderer.release()
        if self.item.layout is not None:
            self.item.layout.input_point_mapper = self.map_visual_to_source
        self.item.update()
        self.request_update()
        return geometry_changed

    def refresh_compiled_geometry(self, *, force: bool = False) -> bool:
        # Rich-text formatting emits several intermediate document sizes.
        # Only the settled geometry is observable after the edit block.
        if (
            self.item.is_formatting or self._compile_defer_depth > 0
        ) and not force:
            self._compile_deferred = True
            return False
        self._compile_deferred = False
        state = self.effective()
        logical_rect = self.logical_rect()
        depth = state.projection_depth
        source_rect = (self.source_paint_rect(projection_depth=depth)
                       if depth or state.has_nonlinear else self.source_rect())
        margin = self.item.effect_renderer.outside_padding if depth else 0
        vertical = self.item.fontformat.vertical
        input_key = (state.transforms, vertical, logical_rect.getRect(), source_rect.getRect(), margin)
        previous = self.compiled
        if input_key != self._compiled_input_key:
            if logical_rect.isEmpty() or source_rect.isEmpty():
                compiled = CompiledTextTransform(state, QTransform())
            elif margin:
                try:
                    compiled = compile_text_transform_stack(
                        state, logical_rect, source_rect, vertical, outside_padding=margin,
                    )
                    if compiled.surface_mapper is not None:
                        NonlinearTextSurfaceRenderer.raster_plan(
                            compiled.surface_mapper, compiled.surface_mapper.source_rect, 1.0,
                        )
                except (ValueError, EffectRasterAllocationError):
                    # A stroke can cross the horizon or exceed the final warp
                    # budget. Only then expand the plane to include the paint.
                    compiled = compile_text_transform_stack(state, logical_rect, self.source_paint_rect(), vertical)
            else:
                compiled = compile_text_transform_stack(state, logical_rect, source_rect, vertical)
            self.compiled = compiled
            self._compiled_input_key = input_key
        else:
            compiled = previous

        # Reapply cached output as well as reusing it: page/layout lifecycle
        # code may have released the mapper or changed Qt's installed matrix.
        surface_changed = self._set_surface_mapper(compiled.surface_mapper)
        box_changed = self._apply_box(compiled)
        return (
            surface_changed
            or box_changed
            or previous.geometry_key != compiled.geometry_key
        )

    def flush_deferred_compilation(self) -> bool:
        if not self._compile_deferred:
            return False
        changed = self.refresh_compiled_geometry(force=True)
        if changed:
            # Formatting can emit its last size signal before the deferred
            # mapper is rebuilt. Notify every visual overlay after the settled
            # geometry is installed, not while it still observes stale bounds.
            self.item.visual_geometry_changed.emit()
        return changed

    def detach_surface_mapper(self) -> bool:
        self.invalidate_effect_preview_surface()
        changed = (
            self.visual_mapper is not None
            or self.surface_renderer is not None
        )
        if not changed:
            if self.item.layout is not None:
                self.item.layout.input_point_mapper = None
            self.end_input_mapping()
            return False
        if self.item.layout is not None:
            self.item.prepareGeometryChange()
            self.item.layout.input_point_mapper = None
        if self.surface_renderer is not None:
            self.surface_renderer.release()
        self.visual_mapper = None
        self.surface_renderer = None
        self._surface_cursor_position = -1
        self.end_input_mapping()
        self.item.update()
        self.request_update()
        return True

    def release_render_resources(self) -> None:
        """Release every item-owned renderer/cache at the page boundary."""
        self.invalidate_effect_preview_surface()
        self.detach_layout_renderer()
        self.detach_surface_mapper()
        self.item.effect_renderer.release_caches()
        self._native_bounds = None

    def invalidate_surface_cache(self) -> None:
        self.invalidate_effect_preview_surface()
        if self.surface_renderer is not None:
            self.surface_renderer.invalidate_surface()

    def retain_effect_preview_surface(self) -> None:
        """Keep canonical nonlinear output outside temporary preview geometry."""
        if self._retained_effect_preview_surface is not None:
            return
        renderer = self.surface_renderer
        if renderer is None:
            return
        self._retained_effect_preview_surface = (
            renderer.cached_pixmap,
            renderer.cached_key,
            renderer.cached_remap,
            renderer.cached_remap_key,
        )

    def invalidate_effect_preview_surface(self) -> None:
        self._retained_effect_preview_surface = None

    def restore_effect_preview_surface(self) -> None:
        """Restore canonical pixels after canonical geometry is reinstated."""
        retained = self._retained_effect_preview_surface
        self._retained_effect_preview_surface = None
        renderer = self.surface_renderer
        if retained is None or renderer is None:
            return
        (
            cached_pixmap,
            cached_key,
            cached_remap,
            cached_remap_key,
        ) = retained
        base_key = self.surface_cache_key()
        current_key = (
            None
            if base_key is None or cached_key is None
            else base_key + cached_key[-2:]
        )
        # _warp validates the complete geometry and tier before any reuse.
        renderer.cached_remap = cached_remap
        renderer.cached_remap_key = cached_remap_key
        if (
            cached_pixmap is None
            or self._surface_semantic_key(cached_key)
            != self._surface_semantic_key(current_key)
        ):
            renderer.cached_pixmap = None
            renderer.cached_key = None
            return
        # Preview padding advances layout-only generations. Once all semantic
        # inputs match again, the canonical pixels can use the current key.
        renderer.cached_pixmap = cached_pixmap
        renderer.cached_key = current_key

    @staticmethod
    def _surface_semantic_key(cache_key):
        if cache_key is None or len(cache_key) < 10:
            return None
        layout_render_key = cache_key[2]
        if isinstance(layout_render_key, tuple) and layout_render_key:
            # Glyph geometry generation may advance during preview relayout;
            # its remaining fields describe the actual layout effect.
            layout_render_key = layout_render_key[1:]
        return (
            cache_key[0],
            layout_render_key,
            cache_key[3],
            cache_key[4],
            cache_key[5],
            cache_key[6],
            cache_key[7],
            cache_key[-2],
            cache_key[-1],
        )

    def paint_deferred_cursor(
        self,
        painter: QPainter,
        mapper: Optional[CompositeTextTransformMapper],
        *,
        export_render: bool,
    ) -> None:
        """Paint the caret after the completed effect/transform surface.

        >>> callable(TextItemGeometryController.paint_deferred_cursor)
        True
        """
        layout = self.item.layout
        if export_render:
            return
        cursor_position = layout.deferred_cursor_position
        cursor_changed = cursor_position != self._surface_cursor_position
        self._surface_cursor_position = cursor_position
        # Positions below -1 encode the caret inside active IME composition.
        if cursor_position == -1:
            if cursor_changed:
                self.item.update()
            return
        cursor_rect = layout.source_cursor_rect(cursor_position)
        if cursor_rect is None:
            cursor_rect = QGraphicsTextItem.inputMethodQuery(
                self.item, Qt.InputMethodQuery.ImCursorRectangle
            )
        if not isinstance(cursor_rect, (QRectF, QRect)):
            return
        if mapper is None:
            cursor_path = QPainterPath()
            cursor_path.addRect(QRectF(cursor_rect))
        else:
            cursor_path = mapper.map_rect_path(QRectF(cursor_rect))
        if cursor_path.isEmpty():
            return
        painter.save()
        try:
            # Invert the completed scene destination, not a transparent source
            # pixmap, so the caret contrasts with both text and page content.
            painter.setCompositionMode(
                QPainter.CompositionMode.RasterOp_NotDestination
            )
            painter.fillPath(cursor_path, Qt.GlobalColor.white)
        finally:
            painter.restore()
        if cursor_changed:
            # QWidgetTextControl may invalidate only the unwarped caret rect.
            # One full follow-up paint clears or redraws its mapped position.
            self.item.update()

    def _probe_surface_cursor(self, painter, option, widget, base_paint):
        """Refresh Qt's cursor visibility without repainting source pixels."""
        layout = self.item.layout
        previous = layout.defer_cursor_paint
        layout.defer_cursor_paint = True
        painter.save()
        try:
            painter.setOpacity(0.0)
            base_paint(
                painter,
                QStyleOptionGraphicsItem(option),
                widget,
            )
        finally:
            painter.restore()
            layout.defer_cursor_paint = previous

    def paint_item(self, painter, option, widget, base_paint) -> None:
        """Paint directly or through the active nonlinear surface warp."""
        mapper = self.visual_mapper
        renderer = self.surface_renderer
        if mapper is None or renderer is None:
            self.item.effect_renderer.paint_item(
                painter, option, widget, base_paint
            )
            return

        effect_renderer = self.item.effect_renderer
        _, export_render = effect_renderer.surface_cache_state()
        cache_key = self.surface_cache_key()

        def paint_source(
            source_painter: QPainter, source_option: QStyleOptionGraphicsItem,
            source_widget: Optional[QWidget],
        ) -> Optional[Tuple[int, int, int]]:
            layout = self.item.layout
            previous = layout.defer_cursor_paint
            layout.defer_cursor_paint = True
            try:
                effect_renderer.paint_item(
                    source_painter,
                    source_option,
                    source_widget,
                    base_paint,
                )
                return effect_renderer.surface_matte()
            finally:
                layout.defer_cursor_paint = previous

        degraded = (
            self.item.reshaping
            or self.preview is not None
            or effect_renderer.has_text_alpha_mask_preview()
            or effect_renderer.uses_faster_preview_surface()
        )
        if export_render:
            maximum_scale = None
        elif degraded:
            maximum_scale = 0.5
        else:
            maximum_scale = 2.0 if self.item.isEditing() else None
        try:
            cache_hit = renderer.paint(
                painter,
                option,
                mapper,
                self.source_paint_rect(),
                cache_key,
                cache_allowed=(
                    not export_render
                    and not self.item.reshaping
                    and self.preview is None
                    and not effect_renderer.uses_preview_surface()
                ),
                paint_source=paint_source,
                maximum_scale=maximum_scale,
                high_quality=export_render or not degraded,
            )
            if cache_hit and self.item.isEditing():
                self._probe_surface_cursor(
                    painter, option, widget, base_paint
                )
            self.paint_deferred_cursor(
                painter, mapper, export_render=export_render
            )
        except RASTER_BOUNDARY_FAILURES as error:
            # Exceptions cannot cross a Qt virtual paint callback. Export
            # records the failure; interactive rendering remains usable.
            failure = EffectRasterAllocationError(str(error))
            effect_renderer._warn_effect_allocation_once(failure)
            if effect_renderer.export_render:
                effect_renderer.export_error = failure
            effect_renderer.paint_item(
                painter, option, widget, base_paint
            )

    def surface_cache_key(self) -> Optional[tuple]:
        """Return every committed final-surface pixel and geometry input."""
        mapper = self.visual_mapper
        if mapper is None:
            return None
        effect_renderer = self.item.effect_renderer
        effect_generation, _ = effect_renderer.surface_cache_state()
        layout_generation = getattr(self.item.layout, 'layout_generation', 0)
        layout_render_key = (
            None
            if self.layout_renderer is None
            else self.layout_renderer.render_cache_key()
        )
        selection_key = None
        if self.item.isEditing():
            cursor = self.item.textCursor()
            if cursor.hasSelection():
                selection_key = (
                    cursor.selectionStart(),
                    cursor.selectionEnd(),
                    self.item.hasFocus(),
                )
        return (
            mapper.geometry_key,
            layout_generation,
            layout_render_key,
            effect_generation,
            (
                0
                if effect_renderer.background_pixmap is None
                else effect_renderer.background_pixmap.cacheKey()
            ),
            effect_renderer.surface_semantic_state(),
            self.item.document().revision(),
            selection_key,
        )

    def attach_layout_renderer(self):
        renderer = self.layout_renderer
        if renderer is None:
            renderer = GlyphSlantLayoutRenderer(self.item.layout)
            self.layout_renderer = renderer
        elif renderer.layout is not self.item.layout:
            raise RuntimeError(
                'glyph renderer must be detached before layout replacement'
            )
        self.item.layout.render_delegate = renderer
        self.item.layout.render_failure_handler = (
            self.item.effect_renderer._on_glyph_raster_failure
        )
        return renderer

    def detach_layout_renderer(self) -> bool:
        renderer = self.layout_renderer
        if renderer is None:
            if self.item.layout is not None:
                self.item.layout.render_delegate = None
                self.item.layout.render_failure_handler = None
            return False
        renderer.release_caches()
        layout = self.item.layout
        if layout is not None:
            layout.render_delegate = None
            layout.render_failure_handler = None
        self.layout_renderer = None
        if layout is not None and any(layout._ruby_metrics):
            # Ruby bounds are derived from the active Glyph Slant angle.
            layout._refresh_annotation_ink_bounds()
        return True

    def layout_ink_bounds(self) -> QRectF:
        renderer = self.layout_renderer
        if renderer is not None:
            return renderer.ink_bounds()
        layout = getattr(self.item, 'layout', None)
        return QRectF() if layout is None else layout.base_ink_bounds()

    def layout_ink_path(self) -> QPainterPath:
        renderer = self.layout_renderer
        if renderer is not None:
            ink_path = getattr(renderer, 'ink_path', None)
            if ink_path is not None:
                return ink_path()
            bounds = renderer.ink_bounds()
            path = QPainterPath()
            if not bounds.isEmpty():
                path.addRect(bounds)
            return path
        layout = getattr(self.item, 'layout', None)
        return QPainterPath() if layout is None else layout.base_ink

    def has_layout_distortion(self) -> bool:
        """Return whether glyph painting is delegated to a transform renderer."""
        return self.layout_renderer is not None

    def draw_layout_selection_mask(
        self,
        painter: QPainter,
        context: QAbstractTextDocumentLayout.PaintContext,
        *,
        include_annotations: bool = True,
    ) -> None:
        """Draw an effect mask through the active transform renderer."""
        renderer = self.layout_renderer
        if renderer is None:
            raise RuntimeError('no custom text layout renderer is active')
        renderer.draw_glyph_selection_mask(
            painter,
            context,
            include_annotations=include_annotations,
        )

    def draw_layout_annotations(
        self,
        painter: QPainter,
        context: QAbstractTextDocumentLayout.PaintContext,
    ) -> None:
        """Draw selected Ruby/emphasis through native annotation renderers."""
        renderer = self.layout_renderer
        if renderer is None:
            raise RuntimeError('no custom text layout renderer is active')
        renderer.draw_native_annotation_selection(painter, context)

    def initialize_layout(self, *, persistent_cache: bool = True) -> bool:
        state = self.effective()
        return self._apply_layout(
            state.glyph_slant_angle,
            persistent_cache=persistent_cache,
        )

    def _apply_layout(
        self,
        glyph_slant_angle: float,
        *,
        persistent_cache: bool = True,
    ) -> bool:
        if self.item.layout is None:
            return False
        if glyph_slant_angle == 0.0:
            return self.detach_layout_renderer()
        return self.attach_layout_renderer().apply(
            glyph_slant_angle, persistent_cache
        )

    def install(
        self,
        compiled: CompiledTextTransform = None,
        *,
        angle: Optional[float] = None,
        transform_pivot: Optional[QPointF] = None,
        rotation_pivot: Optional[QPointF] = None,
    ) -> bool:
        """Install derived Qt geometry without lifecycle side effects."""
        matrix = self.compensated_matrix(
            compiled,
            angle=angle,
            transform_pivot=transform_pivot,
            rotation_pivot=rotation_pivot,
        )
        if self.item.transform() == matrix:
            return False
        self.installing = True
        try:
            self.item.setTransform(matrix, combine=False)
        finally:
            self.installing = False
        return True

    def _apply_box(self, compiled: CompiledTextTransform) -> bool:
        self.item.setFlag(
            QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges,
            not compiled.is_identity,
        )
        with self.update_transaction():
            changed = self.install(compiled)
            if changed:
                self.request_update()
        return changed

    def _refresh_effect_geometry(self, rendering_changed: bool) -> bool:
        item = self.item
        if rendering_changed:
            if any(item.effect_renderer._effect_flags()):
                item.effect_renderer._mark_effect_cache_dirty()
            item.refresh_cache_policy()
            item.update()
        padding_changed = item.effect_renderer._update_effect_padding()
        if padding_changed and self.layout_renderer is not None:
            # Padding relayout advances the layout namespace after the first
            # ink measurement. Rebuild that small committed geometry now so a
            # later preview does not discover and evict stale entries.
            self.layout_renderer.ink_bounds()
        return padding_changed

    def _finalize_neutral(
        self,
        was_visual_neutral: bool,
        was_effect_neutral: bool,
        target: TextTransformStack,
    ) -> bool:
        item = self.item
        effect_neutral = item.effect_renderer._text_transform_is_neutral()
        became_effect_neutral = not was_effect_neutral and effect_neutral
        became_visual_neutral = (
            not was_visual_neutral
            and target.is_neutral()
        )
        if not became_effect_neutral and not became_visual_neutral:
            return False
        item.effect_renderer.finalize_neutral_cache()
        return True

    def _apply_effective_transition(
        self,
        target: TextTransformStack,
        *,
        was_visual_neutral: bool,
        was_effect_neutral: bool,
        persistent_cache: bool = True,
    ) -> bool:
        """Apply all layout, effect, and box consequences of one transition."""
        layout_changed = self._apply_layout(
            target.glyph_slant_angle,
            persistent_cache=persistent_cache,
        )
        padding_changed = (
            self._refresh_effect_geometry(True)
            if layout_changed
            else False
        )
        geometry_changed = (
            self.refresh_compiled_geometry()
            if self.compiled.stack.transforms != target.transforms
            or (layout_changed and self.compiled.needs_local_handle_frames)
            else False
        )
        finalized = self._finalize_neutral(
            was_visual_neutral,
            was_effect_neutral,
            target,
        )
        return (
            layout_changed
            or padding_changed
            or geometry_changed
            or finalized
        )

    def set(
        self,
        state: TextTransformStack,
        *,
        preview: bool = False,
    ) -> bool:
        """Apply complete stack/layout state, optionally as a preview."""
        item = self.item
        canonical = self.canonical()
        current = self.effective()
        if not isinstance(state, TextTransformStack):
            raise TypeError('text transform edits require TextTransformStack')
        target = state

        if preview:
            if target == current:
                return False
            if item.effect_renderer.has_preview():
                self.invalidate_effect_preview_surface()
            was_visual_neutral = self.visual_is_neutral()
            was_effect_neutral = (
                item.effect_renderer._text_transform_is_neutral()
            )
            self.preview = None if target == canonical else target
            return self._apply_effective_transition(
                target,
                was_visual_neutral=was_visual_neutral,
                was_effect_neutral=was_effect_neutral,
                persistent_cache=False,
            )

        model_format = item.blk.fontformat
        render_format = item.fontformat
        model_changed = canonical != target
        render_format_changed = (
            render_format is not None
            and render_format is not model_format
            and render_format.text_transform != target
        )
        if target == current and not model_changed and not render_format_changed:
            return False
        if item.effect_renderer.has_preview():
            self.invalidate_effect_preview_surface()
        had_preview = self.preview is not None
        was_visual_neutral = self.visual_is_neutral()
        was_effect_neutral = (
            item.effect_renderer._text_transform_is_neutral()
        )
        if model_changed:
            model_format.text_transform = target
        if render_format_changed:
            render_format.text_transform = target
        self.preview = None
        visual_changed = self._apply_effective_transition(
            target,
            was_visual_neutral=was_visual_neutral,
            was_effect_neutral=was_effect_neutral,
        )
        if had_preview and not visual_changed:
            # Committing identical preview geometry still switches surface
            # quality and glyph caches back to their persistent render path.
            item.update()
        changed = (
            model_changed
            or render_format_changed
            or visual_changed
        )
        return changed

    def clear_preview(self) -> bool:
        if self.preview is None:
            return False
        if self.item.effect_renderer.has_preview():
            self.invalidate_effect_preview_surface()
        was_visual_neutral = self.visual_is_neutral()
        was_effect_neutral = (
            self.item.effect_renderer._text_transform_is_neutral()
        )
        self.preview = None
        target = self.canonical()
        return self._apply_effective_transition(
            target,
            was_visual_neutral=was_visual_neutral,
            was_effect_neutral=was_effect_neutral,
        )

    def sync_origin(self) -> bool:
        """Keep the Qt transform origin aligned with logical geometry.

        ``ItemTransformOriginPointHasChanged`` installs the compensated matrix
        synchronously when the origin changes, so doing that again here would
        duplicate the same matrix calculation.
        """
        item = self.item
        center = self.logical_rect().center()
        if item.transformOriginPoint() == center:
            return False
        with self.update_transaction():
            item.setTransformOriginPoint(center)
        return True
