# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Tests for the QueryEachMaskTool.
"""

import numpy as np
import pytest
from PIL import Image
from unittest.mock import patch, MagicMock
import pycocotools.mask as mask_utils

from grounding_agent.tools.query_masks import (
    QueryEachMaskTool,
    _extract_answer,
    _pil_to_base64,
)
from grounding_agent.config import QueryMasksConfig


@pytest.fixture
def sample_masks_result(tmp_path):
    """Create a sample masks result with valid RLE masks."""
    # Create a test image
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[10:40, 10:40] = [255, 0, 0]  # Red square
    img[50:80, 50:80] = [0, 255, 0]  # Green square

    img_path = tmp_path / "test_image.png"
    Image.fromarray(img).save(img_path)

    # Create binary masks and encode to RLE
    mask1 = np.zeros((100, 100), dtype=np.uint8, order="F")
    mask1[10:40, 10:40] = 1
    rle1 = mask_utils.encode(mask1)

    mask2 = np.zeros((100, 100), dtype=np.uint8, order="F")
    mask2[50:80, 50:80] = 1
    rle2 = mask_utils.encode(mask2)

    return {
        "orig_img_h": 100,
        "orig_img_w": 100,
        "original_image_path": str(img_path),
        "pred_boxes": [[10, 10, 40, 40], [50, 50, 80, 80]],
        "pred_masks": [rle1["counts"].decode("utf-8"), rle2["counts"].decode("utf-8")],
        "pred_scores": [0.95, 0.87],
    }


@pytest.fixture
def query_masks_tool():
    """Create a QueryEachMaskTool instance."""
    return QueryEachMaskTool(
        vlm_endpoint="http://localhost:8002/v1/chat/completions",
        model_name="test-model",
        timeout=30,
        max_tokens=256,
    )


class TestExtractAnswer:
    """Tests for the _extract_answer helper function."""

    def test_extract_from_answer_tags(self):
        """Test extraction from <answer> tags."""
        response = "<observe>test</observe><reason>test</reason><answer>YES</answer>"
        assert _extract_answer(response, "yes_no") == "YES"

    def test_extract_no_from_answer_tags(self):
        """Test extraction of NO from <answer> tags."""
        response = "<answer>NO</answer>"
        assert _extract_answer(response, "yes_no") == "NO"

    def test_normalize_yes_variations(self):
        """Test normalization of various YES forms."""
        assert _extract_answer("<answer>yes</answer>", "yes_no") == "YES"
        assert _extract_answer("<answer>Y</answer>", "yes_no") == "YES"
        assert _extract_answer("<answer>true</answer>", "yes_no") == "YES"
        assert _extract_answer("<answer>Correct</answer>", "yes_no") == "YES"

    def test_normalize_no_variations(self):
        """Test normalization of various NO forms."""
        assert _extract_answer("<answer>no</answer>", "yes_no") == "NO"
        assert _extract_answer("<answer>N</answer>", "yes_no") == "NO"
        assert _extract_answer("<answer>false</answer>", "yes_no") == "NO"
        assert _extract_answer("<answer>Incorrect</answer>", "yes_no") == "NO"

    def test_fallback_search_yes(self):
        """Test fallback search for YES in response."""
        response = "After careful analysis, the answer is YES because..."
        assert _extract_answer(response, "yes_no") == "YES"

    def test_fallback_search_no(self):
        """Test fallback search for NO in response."""
        response = "The highlighted object is NO, it's not looking right."
        assert _extract_answer(response, "yes_no") == "NO"

    def test_free_form_answer(self):
        """Test free-form answer extraction."""
        response = "<answer>The object is a red apple</answer>"
        assert _extract_answer(response, "free_form") == "The object is a red apple"

    def test_case_insensitive_tags(self):
        """Test that answer tag matching is case insensitive."""
        response = "<ANSWER>Yes</ANSWER>"
        assert _extract_answer(response, "yes_no") == "YES"


class TestPilToBase64:
    """Tests for the _pil_to_base64 helper function."""

    def test_converts_image_to_base64(self):
        """Test that PIL image is converted to base64 string."""
        img = Image.new("RGB", (10, 10), color="red")
        result = _pil_to_base64(img)
        assert isinstance(result, str)
        assert len(result) > 0
        # Should be valid base64 (no whitespace, proper characters)
        import base64
        decoded = base64.b64decode(result)
        assert len(decoded) > 0


class TestQueryEachMaskTool:
    """Tests for the QueryEachMaskTool class."""

    def test_tool_properties(self, query_masks_tool):
        """Test tool name, description, and schema."""
        assert query_masks_tool.name == "query_each_mask"
        assert "iterate" in query_masks_tool.description.lower()
        assert "masks_result" in query_masks_tool.input_schema["properties"]
        assert "question" in query_masks_tool.input_schema["properties"]
        assert "answer_format" in query_masks_tool.input_schema["properties"]

    def test_to_dict(self, query_masks_tool):
        """Test tool serialization."""
        tool_dict = query_masks_tool.to_dict()
        assert tool_dict["name"] == "query_each_mask"
        assert "description" in tool_dict
        assert "input_schema" in tool_dict

    def test_execute_empty_masks(self, query_masks_tool):
        """Test execution with no masks."""
        result = query_masks_tool.execute(
            masks_result={"pred_masks": [], "pred_boxes": [], "original_image_path": "/tmp/test.png"},
            question="Is this a test?",
        )
        assert result["total_masks"] == 0
        assert result["summary"]["yes_count"] == 0
        assert result["summary"]["no_count"] == 0
        assert result["per_mask_results"] == []

    def test_execute_missing_pred_masks(self, query_masks_tool):
        """Test execution with invalid input."""
        result = query_masks_tool.execute(
            masks_result={"original_image_path": "/tmp/test.png"},
            question="Is this a test?",
        )
        assert "error" in result
        assert result["total_masks"] == 0

    @patch("grounding_agent.tools.query_masks.requests.post")
    @patch("grounding_agent.tools.query_masks.visualize")
    def test_execute_with_mocked_vlm(
        self, mock_visualize, mock_post, query_masks_tool, sample_masks_result
    ):
        """Test execution with mocked VLM responses."""
        # Mock visualize to return dummy images
        mock_img = Image.new("RGB", (100, 100), color="blue")
        mock_visualize.return_value = (mock_img, mock_img)

        # Mock VLM responses - first mask YES, second mask NO
        mock_responses = [
            {"choices": [{"message": {"content": "<answer>YES</answer>"}}]},
            {"choices": [{"message": {"content": "<answer>NO</answer>"}}]},
        ]
        mock_post.return_value = MagicMock(
            status_code=200,
            json=MagicMock(side_effect=mock_responses),
        )
        mock_post.return_value.raise_for_status = MagicMock()

        result = query_masks_tool.execute(
            masks_result=sample_masks_result,
            question="Is this person looking right?",
            answer_format="yes_no",
        )

        assert result["total_masks"] == 2
        assert result["summary"]["yes_count"] == 1
        assert result["summary"]["no_count"] == 1
        assert result["summary"]["yes_mask_indices"] == [0]
        assert len(result["per_mask_results"]) == 2

    @patch("grounding_agent.tools.query_masks.requests.post")
    @patch("grounding_agent.tools.query_masks.visualize")
    def test_execute_free_form(
        self, mock_visualize, mock_post, query_masks_tool, sample_masks_result
    ):
        """Test execution with free-form answer format."""
        mock_img = Image.new("RGB", (100, 100), color="blue")
        mock_visualize.return_value = (mock_img, mock_img)

        mock_responses = [
            {"choices": [{"message": {"content": "<answer>Red apple</answer>"}}]},
            {"choices": [{"message": {"content": "<answer>Green apple</answer>"}}]},
        ]
        mock_post.return_value = MagicMock(
            status_code=200,
            json=MagicMock(side_effect=mock_responses),
        )
        mock_post.return_value.raise_for_status = MagicMock()

        result = query_masks_tool.execute(
            masks_result=sample_masks_result,
            question="What type of apple is this?",
            answer_format="free_form",
        )

        assert result["total_masks"] == 2
        assert "answers" in result["summary"]
        assert result["summary"]["answers"] == ["Red apple", "Green apple"]

    @patch("grounding_agent.tools.query_masks.requests.post")
    @patch("grounding_agent.tools.query_masks.visualize")
    def test_execute_handles_vlm_error(
        self, mock_visualize, mock_post, query_masks_tool, sample_masks_result
    ):
        """Test that VLM errors are handled gracefully."""
        mock_img = Image.new("RGB", (100, 100), color="blue")
        mock_visualize.return_value = (mock_img, mock_img)

        # Simulate network error
        mock_post.side_effect = Exception("Connection refused")

        result = query_masks_tool.execute(
            masks_result=sample_masks_result,
            question="Is this a test?",
        )

        assert result["total_masks"] == 2
        # Both masks should have ERROR answers
        for mask_result in result["per_mask_results"]:
            assert mask_result["answer"] == "ERROR"
            assert "error" in mask_result


class TestQueryMasksConfig:
    """Tests for the QueryMasksConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = QueryMasksConfig()
        assert config.vlm_endpoint == "http://localhost:8002/v1/chat/completions"
        assert config.model_name == "Qwen/Qwen2-VL-7B-Instruct"
        assert config.timeout == 60
        assert config.max_tokens == 512

    def test_custom_values(self):
        """Test custom configuration values."""
        config = QueryMasksConfig(
            vlm_endpoint="http://custom:8000/v1/chat/completions",
            model_name="custom-model",
            timeout=120,
            max_tokens=1024,
        )
        assert config.vlm_endpoint == "http://custom:8000/v1/chat/completions"
        assert config.model_name == "custom-model"
        assert config.timeout == 120
        assert config.max_tokens == 1024

    @patch.dict(
        "os.environ",
        {
            "QUERY_MASKS_VLM_ENDPOINT": "http://env:9000/v1/chat/completions",
            "QUERY_MASKS_MODEL_NAME": "env-model",
            "QUERY_MASKS_TIMEOUT": "90",
            "QUERY_MASKS_MAX_TOKENS": "768",
        },
    )
    def test_from_env(self):
        """Test loading configuration from environment variables."""
        config = QueryMasksConfig.from_env()
        assert config.vlm_endpoint == "http://env:9000/v1/chat/completions"
        assert config.model_name == "env-model"
        assert config.timeout == 90
        assert config.max_tokens == 768


class TestPromptLoading:
    """Tests for prompt file loading."""

    def test_prompt_file_exists(self):
        """Test that the prompt file exists and can be loaded."""
        import os
        prompt_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "system_prompt_iterative_check.txt",
        )
        assert os.path.exists(prompt_path)

        with open(prompt_path, "r") as f:
            content = f.read()

        assert len(content) > 0
        assert "<observe>" in content
        assert "<reason>" in content
        assert "<answer>" in content
