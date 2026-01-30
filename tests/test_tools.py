# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Tests for tool abstractions.
"""

import pytest
from unittest.mock import Mock, patch

from grounding_agent.tools import BaseTool, SAM3Tool


class MockTool(BaseTool):
    """A mock tool for testing the base class."""

    @property
    def name(self) -> str:
        return "mock_tool"

    @property
    def description(self) -> str:
        return "A mock tool for testing."

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "input": {"type": "string"},
            },
            "required": ["input"],
        }

    def execute(self, input: str) -> dict:
        return {"result": f"processed: {input}"}


class TestBaseTool:
    """Tests for BaseTool abstract class."""

    def test_mock_tool_properties(self):
        """Test that mock tool has correct properties."""
        tool = MockTool()
        assert tool.name == "mock_tool"
        assert tool.description == "A mock tool for testing."
        assert "input" in tool.input_schema["properties"]

    def test_mock_tool_execute(self):
        """Test mock tool execution."""
        tool = MockTool()
        result = tool.execute(input="test")
        assert result == {"result": "processed: test"}

    def test_to_dict(self):
        """Test converting tool to dictionary."""
        tool = MockTool()
        d = tool.to_dict()
        assert d["name"] == "mock_tool"
        assert d["description"] == "A mock tool for testing."
        assert "input_schema" in d


class TestSAM3Tool:
    """Tests for SAM3Tool."""

    def test_init_default(self):
        """Test default initialization."""
        tool = SAM3Tool()
        assert tool.endpoint_url == "http://localhost:8003/v1/segment"
        assert tool.timeout == 300

    def test_init_custom(self):
        """Test custom initialization."""
        tool = SAM3Tool(
            endpoint_url="http://custom:9000/segment",
            timeout=60,
        )
        assert tool.endpoint_url == "http://custom:9000/segment"
        assert tool.timeout == 60

    def test_properties(self):
        """Test tool properties."""
        tool = SAM3Tool()
        assert tool.name == "segment_phrase"
        assert "segment" in tool.description.lower()
        assert "image_path" in tool.input_schema["properties"]
        assert "phrase" in tool.input_schema["properties"]

    def test_input_schema(self):
        """Test input schema structure."""
        tool = SAM3Tool()
        schema = tool.input_schema
        assert schema["type"] == "object"
        assert "image_path" in schema["required"]
        assert "phrase" in schema["required"]
        assert "threshold" not in schema["required"]  # Optional

    @patch("requests.post")
    def test_execute_success(self, mock_post, mock_sam3_response):
        """Test successful execution."""
        mock_response = Mock()
        mock_response.json.return_value = mock_sam3_response
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        tool = SAM3Tool()
        result = tool.execute(
            image_path="/tmp/test.png",
            phrase="red object",
        )

        assert "pred_boxes" in result
        assert "pred_masks" in result
        mock_post.assert_called_once()

    @patch("requests.post")
    def test_execute_with_threshold(self, mock_post, mock_sam3_response):
        """Test execution with custom threshold."""
        mock_response = Mock()
        mock_response.json.return_value = mock_sam3_response
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        tool = SAM3Tool()
        result = tool.execute(
            image_path="/tmp/test.png",
            phrase="red object",
            threshold=0.5,
        )

        # Check that threshold was passed
        call_args = mock_post.call_args
        assert call_args[1]["json"]["threshold"] == 0.5

    @patch("requests.post")
    def test_execute_timeout(self, mock_post):
        """Test timeout handling."""
        import requests
        mock_post.side_effect = requests.exceptions.Timeout()

        tool = SAM3Tool(timeout=1)
        result = tool.execute(
            image_path="/tmp/test.png",
            phrase="test",
        )

        assert "error" in result
        assert "timeout" in result["error"].lower()

    @patch("requests.post")
    def test_execute_request_error(self, mock_post):
        """Test request error handling."""
        import requests
        mock_post.side_effect = requests.exceptions.ConnectionError("Connection failed")

        tool = SAM3Tool()
        result = tool.execute(
            image_path="/tmp/test.png",
            phrase="test",
        )

        assert "error" in result
        assert result["pred_boxes"] == []
        assert result["pred_masks"] == []
