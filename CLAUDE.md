# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Grounding Agent is a visual grounding agent framework for image analysis and segmentation. It provides visualization utilities for rendering segmentation masks/bounding boxes, tool abstractions for AI agents interacting with vision models, and SAM3 integration for text-prompted segmentation.

## Development Commands

```bash
# Install in development mode
pip install -e .
pip install -e ".[dev]"          # With dev dependencies

# Testing
pytest tests/ -v                                        # All tests
pytest tests/test_visualize.py -v                       # Single test file
pytest tests/ --cov=grounding_agent --cov-report=html   # With coverage

# Code quality
black grounding_agent tests      # Format (88-char line length)
isort grounding_agent tests      # Sort imports
mypy grounding_agent             # Type check
flake8 grounding_agent tests     # Lint
```

## Architecture

### Tool Pattern
All tools extend `BaseTool` (in `tools/base.py`) and must implement:
- `name`, `description`, `input_schema` properties
- `execute(**kwargs)` method

See `tools/sam3.py` for the reference implementation.

### Perception-Reasoning-Action Framework
Agent responses follow a structured XML format (`agent.py:15-49`):
- `<perception>`: What the agent observes in the image/tool results
- `<thinking>`: Reasoning about the task and approach
- `<action>`: JSON action - one of `tool_call`, `final_answer`, or `select_masks`

### Configuration System
Three dataclasses in `config.py` manage settings:
- `AgentConfig`: Model endpoint, name, tokens, temperature
- `SAM3Config`: Segmentation service endpoint and timeout
- `VizConfig`: Mask alpha, font size, border width, label mode

All support `from_env()` for environment variable configuration.

### Visualization Pipeline
- Entry point: `visualize()` in `viz/core.py`
- Uses `Visualizer` class (Detectron2-based) for rendering
- Supports multiple mask formats: RLE, BitMasks, PolygonMasks, ROIMasks
- Masks are sorted left-to-right by bounding box center for consistent labeling

## Key Entry Points

```python
from grounding_agent import (
    visualize,           # Main visualization function
    GroundingAgent,      # Agent orchestration
    SAM3Tool,            # Segmentation tool
    AgentConfig, SAM3Config, VizConfig,  # Configuration
)
```

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `GROUNDING_AGENT_MODEL_ENDPOINT` | `http://localhost:8002/v1` | Model API |
| `GROUNDING_AGENT_MODEL_NAME` | `Qwen/Qwen3-VL-8B-Instruct` | Vision model |
| `SAM3_ENDPOINT_URL` | `http://localhost:8003/v1/segment` | SAM3 service |
| `VIZ_MASK_ALPHA` | `0.15` | Mask transparency |
| `VIZ_LABEL_MODE` | `1` | Label style ("1" numeric, "a" alphabetic) |

## Batch Inference Script

The `scripts/batch_inference.py` script runs the grounding agent on HuggingFace datasets:

```bash
cd scripts/
python batch_inference.py --config batch_inference_config.yaml --dry-run  # Verify config
python batch_inference.py --config batch_inference_config.yaml            # Run inference
```

Key features:
- **Multi-image support**: `image_index` parameter in `segment_phrase` tool
- **Resume capability**: Skips items already in `results.jsonl`
- **YAML config**: See `scripts/batch_inference_config.yaml` for all options
- **Command-line overrides**: `--dataset.split=test --output.run_tag=exp1`

Output structure:
```
outputs/<split>/<timestamp>_<run_tag>/
├── results.jsonl    # JSONL with question_id, final_answer, num_turns, etc.
├── summary.json     # Aggregated statistics
├── meta.json        # Run configuration snapshot
└── images/          # Rendered mask visualizations
```

## Testing

Use fixtures from `tests/conftest.py`: `sample_image`, `sample_binary_mask`, `sample_boxes`, `sample_rle_mask`, `sample_segmentation_result`, `mock_sam3_response`.

For visual changes, verify with `notebooks/quickstart.ipynb`.
