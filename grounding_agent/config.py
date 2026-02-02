# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Configuration management for the grounding agent.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class AgentConfig:
    """Configuration for the grounding agent."""

    model_name: str = "gpt-4o-mini"
    max_tokens: int = 4096
    temperature: float = 0.7
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    model_endpoint: Optional[str] = None

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Load configuration from environment variables."""
        return cls(
            model_name=os.environ.get("GROUNDING_AGENT_MODEL_NAME", cls.model_name),
            max_tokens=int(
                os.environ.get("GROUNDING_AGENT_MAX_TOKENS", cls.max_tokens)
            ),
            temperature=float(
                os.environ.get("GROUNDING_AGENT_TEMPERATURE", cls.temperature)
            ),
            openai_api_key=os.environ.get("OPENAI_API_KEY", cls.openai_api_key),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", cls.openai_base_url),
            model_endpoint=os.environ.get(
                "GROUNDING_AGENT_MODEL_ENDPOINT", cls.model_endpoint
            ),
        )


@dataclass
class SAM3Config:
    """Configuration for SAM3 tool."""

    endpoint_url: str = "http://localhost:8003/v1/segment"
    timeout: int = 300

    @classmethod
    def from_env(cls) -> "SAM3Config":
        """Load configuration from environment variables."""
        return cls(
            endpoint_url=os.environ.get("SAM3_ENDPOINT_URL", cls.endpoint_url),
            timeout=int(os.environ.get("SAM3_TIMEOUT", cls.timeout)),
        )


@dataclass
class VizConfig:
    """Visualization configuration."""

    mask_alpha: float = 0.15
    font_size_multiplier: float = 1.2
    border_width_multiplier: float = 0.0
    label_mode: str = "1"

    @classmethod
    def from_env(cls) -> "VizConfig":
        """Load configuration from environment variables."""
        return cls(
            mask_alpha=float(os.environ.get("VIZ_MASK_ALPHA", cls.mask_alpha)),
            font_size_multiplier=float(
                os.environ.get("VIZ_FONT_SIZE_MULTIPLIER", cls.font_size_multiplier)
            ),
            border_width_multiplier=float(
                os.environ.get(
                    "VIZ_BORDER_WIDTH_MULTIPLIER", cls.border_width_multiplier
                )
            ),
            label_mode=os.environ.get("VIZ_LABEL_MODE", cls.label_mode),
        )


@dataclass
class QueryMasksConfig:
    """Configuration for the query_each_mask tool."""

    model_name: str = "gpt-4o-mini"  # Same as AgentConfig default
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    vlm_endpoint: Optional[str] = None
    timeout: int = 60
    max_tokens: int = 512

    @classmethod
    def from_env(cls) -> "QueryMasksConfig":
        """Load configuration from environment variables."""
        return cls(
            model_name=os.environ.get("QUERY_MASKS_MODEL_NAME", cls.model_name),
            timeout=int(os.environ.get("QUERY_MASKS_TIMEOUT", cls.timeout)),
            max_tokens=int(os.environ.get("QUERY_MASKS_MAX_TOKENS", cls.max_tokens)),
            openai_api_key=os.environ.get("OPENAI_API_KEY", cls.openai_api_key),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", cls.openai_base_url),
            vlm_endpoint=os.environ.get("QUERY_MASKS_VLM_ENDPOINT", cls.vlm_endpoint),
        )


def load_config_from_env() -> Dict[str, Any]:
    """
    Load all configuration from environment variables.

    Returns:
        Dictionary with all configuration objects.

    Environment variables supported:
        - OPENAI_API_KEY
        - OPENAI_BASE_URL
        - GROUNDING_AGENT_MODEL_NAME
        - GROUNDING_AGENT_MAX_TOKENS
        - GROUNDING_AGENT_TEMPERATURE
        - GROUNDING_AGENT_MODEL_ENDPOINT
        - SAM3_ENDPOINT_URL
        - SAM3_TIMEOUT
        - VIZ_MASK_ALPHA
        - VIZ_FONT_SIZE_MULTIPLIER
        - VIZ_BORDER_WIDTH_MULTIPLIER
        - VIZ_LABEL_MODE
        - QUERY_MASKS_MODEL_NAME
        - QUERY_MASKS_TIMEOUT
        - QUERY_MASKS_MAX_TOKENS
        - QUERY_MASKS_VLM_ENDPOINT
    """
    return {
        "agent": AgentConfig.from_env(),
        "sam3": SAM3Config.from_env(),
        "viz": VizConfig.from_env(),
        "query_masks": QueryMasksConfig.from_env(),
    }
