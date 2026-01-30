# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Tests for visualization functionality.
"""

import numpy as np
import pytest
from PIL import Image

from grounding_agent.viz import (
    Visualizer,
    VisImage,
    GenericMask,
    ColorMode,
    random_color,
    colormap,
    Color,
    ColorPalette,
    Boxes,
    BoxMode,
)


class TestVisImage:
    """Tests for VisImage class."""

    def test_init(self, sample_image):
        """Test VisImage initialization."""
        vis_img = VisImage(sample_image)
        assert vis_img.width == 100
        assert vis_img.height == 100
        assert vis_img.scale == 1.0

    def test_init_with_scale(self, sample_image):
        """Test VisImage initialization with scale."""
        vis_img = VisImage(sample_image, scale=2.0)
        assert vis_img.scale == 2.0

    def test_get_image(self, sample_image):
        """Test getting the rendered image."""
        vis_img = VisImage(sample_image)
        result = vis_img.get_image()
        assert isinstance(result, np.ndarray)
        assert result.shape[2] == 3  # RGB


class TestGenericMask:
    """Tests for GenericMask class."""

    def test_from_binary_mask(self, sample_binary_mask):
        """Test creating GenericMask from binary mask."""
        mask = GenericMask(sample_binary_mask, 100, 100)
        assert mask.height == 100
        assert mask.width == 100
        assert mask.area() > 0

    def test_mask_to_polygons(self, sample_binary_mask):
        """Test converting mask to polygons."""
        mask = GenericMask(sample_binary_mask, 100, 100)
        polygons = mask.polygons
        assert isinstance(polygons, list)


class TestVisualizer:
    """Tests for Visualizer class."""

    def test_init(self, sample_image):
        """Test Visualizer initialization."""
        viz = Visualizer(sample_image)
        assert viz.output is not None

    def test_init_with_params(self, sample_image):
        """Test Visualizer initialization with parameters."""
        viz = Visualizer(
            sample_image,
            font_size_multiplier=1.5,
            border_width_multiplier=2.0,
        )
        assert viz.border_width_multiplier == 2.0

    def test_draw_box(self, sample_image):
        """Test drawing a box."""
        viz = Visualizer(sample_image)
        viz.draw_box([10, 10, 40, 40])
        result = viz.output.get_image()
        assert result is not None

    def test_draw_text(self, sample_image):
        """Test drawing text."""
        viz = Visualizer(sample_image)
        viz.draw_text("Test", (50, 50))
        result = viz.output.get_image()
        assert result is not None

    def test_draw_binary_mask(self, sample_image, sample_binary_mask):
        """Test drawing a binary mask."""
        viz = Visualizer(sample_image)
        viz.draw_binary_mask(sample_binary_mask)
        result = viz.output.get_image()
        assert result is not None

    def test_overlay_instances_boxes_only(self, sample_image, sample_boxes):
        """Test overlay_instances with boxes only."""
        viz = Visualizer(sample_image)
        viz.overlay_instances(boxes=sample_boxes)
        result = viz.output.get_image()
        assert result is not None


class TestColors:
    """Tests for color utilities."""

    def test_random_color(self):
        """Test random_color function."""
        color = random_color(rgb=True, maximum=1)
        assert len(color) == 3
        assert all(0 <= c <= 1 for c in color)

    def test_random_color_255(self):
        """Test random_color with maximum=255."""
        color = random_color(rgb=True, maximum=255)
        assert len(color) == 3
        assert all(0 <= c <= 255 for c in color)

    def test_colormap(self):
        """Test colormap function."""
        cmap = colormap(rgb=True, maximum=1)
        assert cmap.shape[1] == 3
        assert len(cmap) > 0

    def test_color_from_hex(self):
        """Test Color.from_hex."""
        color = Color.from_hex("#ff0000")
        assert color.r == 255
        assert color.g == 0
        assert color.b == 0

    def test_color_to_hex(self):
        """Test Color.to_hex."""
        color = Color(r=255, g=0, b=0)
        hex_str = Color.to_hex(color)
        assert hex_str == "#ff0000"

    def test_color_palette_default(self):
        """Test default ColorPalette."""
        palette = ColorPalette.default()
        assert len(palette.colors) > 0

    def test_color_palette_by_idx(self):
        """Test ColorPalette.by_idx."""
        palette = ColorPalette.default()
        color = palette.by_idx(0)
        assert isinstance(color, Color)

    def test_color_palette_by_idx_wraps(self):
        """Test that ColorPalette.by_idx wraps around."""
        palette = ColorPalette.default()
        n_colors = len(palette.colors)
        color1 = palette.by_idx(0)
        color2 = palette.by_idx(n_colors)
        assert color1 == color2


class TestBoxes:
    """Tests for Boxes class."""

    def test_init(self, sample_boxes):
        """Test Boxes initialization."""
        boxes = Boxes(sample_boxes)
        assert len(boxes) == 3

    def test_area(self, sample_boxes):
        """Test computing box areas."""
        boxes = Boxes(sample_boxes)
        areas = boxes.area()
        assert len(areas) == 3
        assert all(a > 0 for a in areas)

    def test_clip(self, sample_boxes):
        """Test clipping boxes."""
        boxes = Boxes(sample_boxes)
        boxes.clip((50, 50))  # Clip to 50x50 region
        # All coordinates should be within [0, 50]
        assert boxes.tensor[:, 0].max() <= 50
        assert boxes.tensor[:, 1].max() <= 50

    def test_getitem(self, sample_boxes):
        """Test indexing boxes."""
        boxes = Boxes(sample_boxes)
        box0 = boxes[0]
        assert len(box0) == 1

    def test_cat(self, sample_boxes):
        """Test concatenating boxes."""
        boxes1 = Boxes(sample_boxes[:2])
        boxes2 = Boxes(sample_boxes[2:])
        combined = Boxes.cat([boxes1, boxes2])
        assert len(combined) == 3


class TestBoxMode:
    """Tests for BoxMode conversions."""

    def test_convert_xywh_to_xyxy(self):
        """Test XYWH to XYXY conversion."""
        box = [10, 20, 30, 40]  # x, y, w, h
        result = BoxMode.convert(box, BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)
        assert result == [10, 20, 40, 60]  # x1, y1, x2, y2

    def test_convert_xyxy_to_xywh(self):
        """Test XYXY to XYWH conversion."""
        box = [10, 20, 40, 60]  # x1, y1, x2, y2
        result = BoxMode.convert(box, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
        assert result == [10, 20, 30, 40]  # x, y, w, h

    def test_convert_identity(self):
        """Test identity conversion."""
        box = [10, 20, 30, 40]
        result = BoxMode.convert(box, BoxMode.XYXY_ABS, BoxMode.XYXY_ABS)
        assert result == box
