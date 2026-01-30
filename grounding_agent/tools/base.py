# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Base class for all tools the agent can call.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseTool(ABC):
    """Base class for all tools the agent can call."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tool name for the agent to reference."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Description for the agent's system prompt."""
        pass

    @property
    @abstractmethod
    def input_schema(self) -> Dict[str, Any]:
        """JSON schema for tool input."""
        pass

    @abstractmethod
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the tool and return results."""
        pass

    def to_dict(self) -> Dict[str, Any]:
        """Convert tool to dict format for API calls."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
