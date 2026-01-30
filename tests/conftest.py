# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Pytest fixtures for grounding-agent tests.
"""

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture
def sample_image():
    """Create a sample RGB image for testing."""
    # Create a 100x100 RGB image with some patterns
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Add some colored regions
    img[10:40, 10:40] = [255, 0, 0]  # Red square
    img[50:80, 50:80] = [0, 255, 0]  # Green square
    img[20:60, 60:90] = [0, 0, 255]  # Blue rectangle
    return img


@pytest.fixture
def sample_pil_image(sample_image):
    """Create a sample PIL Image for testing."""
    return Image.fromarray(sample_image)


@pytest.fixture
def sample_binary_mask():
    """Create a sample binary mask."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:40, 10:40] = 1
    return mask


@pytest.fixture
def sample_boxes():
    """Create sample bounding boxes in XYXY format."""
    return np.array([
        [10, 10, 40, 40],
        [50, 50, 80, 80],
        [60, 20, 90, 60],
    ], dtype=np.float32)


@pytest.fixture
def sample_rle_mask():
    """Create a sample RLE-encoded mask."""
    # This is a simplified RLE for a small region
    return {
        "size": [100, 100],
        "counts": "eNpjYBgFowCIAAABdgAB",  # Example RLE encoding
    }


@pytest.fixture
def sample_segmentation_result(sample_boxes, tmp_path):
    """Create a sample segmentation result JSON."""
    # Create a temporary test image
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[10:40, 10:40] = [255, 0, 0]
    img[50:80, 50:80] = [0, 255, 0]

    img_path = tmp_path / "test_image.png"
    Image.fromarray(img).save(img_path)

    return {
        "orig_img_h": 100,
        "orig_img_w": 100,
        "original_image_path": str(img_path),
        "pred_boxes": sample_boxes.tolist(),
        "pred_masks": [],  # Empty for basic tests
        "pred_scores": [0.95, 0.87, 0.72],
    }


@pytest.fixture
def mock_sam3_response():
    """Create a mock SAM3 API response."""
    return {
        "pred_boxes": [[10, 10, 40, 40], [50, 50, 80, 80]],
        "pred_masks": ["eNpjYBgFowCIAAABdgAB", "eNpjYBgFowCIAAABdgAB"],
        "pred_scores": [0.95, 0.87],
        "orig_img_h": 100,
        "orig_img_w": 100,
        "original_image_path": "/tmp/test.png",
    }
