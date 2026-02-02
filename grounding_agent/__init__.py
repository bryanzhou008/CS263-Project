# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Grounding Agent - Visual grounding agent with tool use.

A framework for building visual grounding agents that can analyze images,
identify objects, and perform segmentation using tools like SAM3.
"""

from .agent import GroundingAgent
from .config import (
    AgentConfig,
    SAM3Config,
    VizConfig,
    QueryMasksConfig,
    load_config_from_env,
)
from .tools import BaseTool, SAM3Tool, QueryEachMaskTool
from .viz import visualize, Visualizer, render_zoom_in

__version__ = "0.1.0"

__all__ = [
    # Agent
    "GroundingAgent",
    # Config
    "AgentConfig",
    "SAM3Config",
    "VizConfig",
    "QueryMasksConfig",
    "load_config_from_env",
    # Tools
    "BaseTool",
    "SAM3Tool",
    "QueryEachMaskTool",
    # Visualization
    "visualize",
    "Visualizer",
    "render_zoom_in",
]
