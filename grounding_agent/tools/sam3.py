# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
SAM3 segmentation tool for the grounding agent.
"""

import json
import os
from typing import Any, Dict, List, Optional

import requests

from .base import BaseTool


class SAM3Tool(BaseTool):
    """SAM3 segmentation tool."""

    def __init__(
        self,
        endpoint_url: str = "http://localhost:8003/v1/segment",
        timeout: int = 300,
    ):
        """
        Initialize the SAM3 tool.

        Args:
            endpoint_url: URL of the SAM3 segmentation endpoint
            timeout: Request timeout in seconds
        """
        self.endpoint_url = endpoint_url
        self.timeout = timeout

    @property
    def name(self) -> str:
        return "segment_phrase"

    @property
    def description(self) -> str:
        return (
            "Segment objects in an image based on a text phrase. "
            "Returns bounding boxes and segmentation masks for matching objects."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "image_path": {
                    "type": "string",
                    "description": "Path to the image file to segment",
                },
                "phrase": {
                    "type": "string",
                    "description": "Text phrase describing the object(s) to segment",
                },
                "threshold": {
                    "type": "number",
                    "description": "Confidence threshold for detections (0-1)",
                    "default": 0.3,
                },
            },
            "required": ["image_path", "phrase"],
        }

    def execute(
        self,
        image_path: str,
        phrase: str,
        threshold: float = 0.3,
    ) -> Dict[str, Any]:
        """
        Execute segmentation on an image.

        Args:
            image_path: Path to the image file
            phrase: Text phrase describing object(s) to segment
            threshold: Confidence threshold for detections

        Returns:
            Dictionary containing:
                - pred_boxes: List of [x1, y1, x2, y2] bounding boxes
                - pred_masks: List of RLE-encoded masks
                - pred_scores: List of confidence scores
                - orig_img_h: Original image height
                - orig_img_w: Original image width
                - original_image_path: Path to the image
        """
        try:
            with open(image_path, "rb") as f:
                files = {"image": (os.path.basename(image_path), f, "image/png")}
                data = {
                    "prompt": phrase,
                    "return_masks_png_b64": "true",
                }
                response = requests.post(
                    self.endpoint_url,
                    files=files,
                    data=data,
                    timeout=self.timeout,
                )
            response.raise_for_status()

            result = response.json()
            return result

        except requests.exceptions.Timeout:
            return {
                "error": f"Request timed out after {self.timeout} seconds",
                "pred_boxes": [],
                "pred_masks": [],
                "pred_scores": [],
            }
        except requests.exceptions.RequestException as e:
            return {
                "error": str(e),
                "pred_boxes": [],
                "pred_masks": [],
                "pred_scores": [],
            }
        except json.JSONDecodeError as e:
            return {
                "error": f"Failed to parse response: {e}",
                "pred_boxes": [],
                "pred_masks": [],
                "pred_scores": [],
            }
