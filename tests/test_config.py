# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Tests for configuration management.
"""

import os
import pytest
from unittest.mock import patch

from grounding_agent.config import (
    AgentConfig,
    SAM3Config,
    VizConfig,
    load_config_from_env,
)


class TestAgentConfig:
    """Tests for AgentConfig."""

    def test_defaults(self):
        """Test default configuration values."""
        config = AgentConfig()
        assert config.model_endpoint == "http://localhost:8002/v1"
        assert config.model_name == "Qwen/Qwen3-VL-8B-Instruct"
        assert config.max_tokens == 4096
        assert config.temperature == 0.7

    def test_custom_values(self):
        """Test custom configuration values."""
        config = AgentConfig(
            model_endpoint="http://custom:8000/v1",
            model_name="custom-model",
            max_tokens=2048,
            temperature=0.5,
        )
        assert config.model_endpoint == "http://custom:8000/v1"
        assert config.model_name == "custom-model"
        assert config.max_tokens == 2048
        assert config.temperature == 0.5

    def test_from_env(self):
        """Test loading from environment variables."""
        env_vars = {
            "GROUNDING_AGENT_MODEL_ENDPOINT": "http://env:9000/v1",
            "GROUNDING_AGENT_MODEL_NAME": "env-model",
            "GROUNDING_AGENT_MAX_TOKENS": "1024",
            "GROUNDING_AGENT_TEMPERATURE": "0.3",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AgentConfig.from_env()
            assert config.model_endpoint == "http://env:9000/v1"
            assert config.model_name == "env-model"
            assert config.max_tokens == 1024
            assert config.temperature == 0.3


class TestSAM3Config:
    """Tests for SAM3Config."""

    def test_defaults(self):
        """Test default configuration values."""
        config = SAM3Config()
        assert config.endpoint_url == "http://localhost:8003/v1/segment"
        assert config.timeout == 300

    def test_custom_values(self):
        """Test custom configuration values."""
        config = SAM3Config(
            endpoint_url="http://custom:9000/segment",
            timeout=60,
        )
        assert config.endpoint_url == "http://custom:9000/segment"
        assert config.timeout == 60

    def test_from_env(self):
        """Test loading from environment variables."""
        env_vars = {
            "SAM3_ENDPOINT_URL": "http://env:9001/segment",
            "SAM3_TIMEOUT": "120",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = SAM3Config.from_env()
            assert config.endpoint_url == "http://env:9001/segment"
            assert config.timeout == 120


class TestVizConfig:
    """Tests for VizConfig."""

    def test_defaults(self):
        """Test default configuration values."""
        config = VizConfig()
        assert config.mask_alpha == 0.15
        assert config.font_size_multiplier == 1.2
        assert config.border_width_multiplier == 0.0
        assert config.label_mode == "1"

    def test_custom_values(self):
        """Test custom configuration values."""
        config = VizConfig(
            mask_alpha=0.5,
            font_size_multiplier=1.5,
            border_width_multiplier=2.0,
            label_mode="a",
        )
        assert config.mask_alpha == 0.5
        assert config.font_size_multiplier == 1.5
        assert config.border_width_multiplier == 2.0
        assert config.label_mode == "a"

    def test_from_env(self):
        """Test loading from environment variables."""
        env_vars = {
            "VIZ_MASK_ALPHA": "0.3",
            "VIZ_FONT_SIZE_MULTIPLIER": "2.0",
            "VIZ_BORDER_WIDTH_MULTIPLIER": "1.5",
            "VIZ_LABEL_MODE": "a",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = VizConfig.from_env()
            assert config.mask_alpha == 0.3
            assert config.font_size_multiplier == 2.0
            assert config.border_width_multiplier == 1.5
            assert config.label_mode == "a"


class TestLoadConfigFromEnv:
    """Tests for load_config_from_env function."""

    def test_returns_all_configs(self):
        """Test that function returns all config objects."""
        configs = load_config_from_env()
        assert "agent" in configs
        assert "sam3" in configs
        assert "viz" in configs
        assert isinstance(configs["agent"], AgentConfig)
        assert isinstance(configs["sam3"], SAM3Config)
        assert isinstance(configs["viz"], VizConfig)

    def test_respects_env_vars(self):
        """Test that function respects environment variables."""
        env_vars = {
            "GROUNDING_AGENT_MODEL_NAME": "env-model",
            "SAM3_TIMEOUT": "60",
            "VIZ_MASK_ALPHA": "0.5",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            configs = load_config_from_env()
            assert configs["agent"].model_name == "env-model"
            assert configs["sam3"].timeout == 60
            assert configs["viz"].mask_alpha == 0.5
