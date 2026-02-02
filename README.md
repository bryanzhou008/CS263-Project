# Grounding Agent

A visual grounding agent framework with tool use for image analysis and segmentation.

## Overview

Grounding Agent provides:
- **Visualization utilities** for rendering segmentation masks and bounding boxes
- **Tool abstractions** for building AI agents that can interact with vision models
- **Configuration management** for easy deployment across environments
- **SAM3 integration** for text-prompted image segmentation

## Installation

```bash
# Install from source
pip install -e .

# Install with development dependencies
pip install -e ".[dev]"
```

## Quick Start

### Basic Visualization

```python
from grounding_agent import visualize

# Segmentation result (from SAM3 or similar)
result = {
    "orig_img_h": 480,
    "orig_img_w": 640,
    "original_image_path": "image.png",
    "pred_boxes": [[100, 100, 200, 200]],
    "pred_masks": ["<rle_encoded_mask>"],
}

# Render visualization
pil_image = visualize(result)
pil_image.save("output.png")
```

### Using the Agent

```python
from grounding_agent import GroundingAgent, AgentConfig, SAM3Tool

# Create agent with SAM3 tool
agent = GroundingAgent(
    config=AgentConfig(),
    tools=[SAM3Tool()],
)

# Run query (requires model backend)
response = agent.run(
    query="How many objects are in this image?",
    image_path="image.png",
)
```

### Configuration

Configuration can be set via environment variables:

```bash
# OpenAI configuration
export OPENAI_API_KEY="your_api_key_here"
export OPENAI_BASE_URL=""  # optional override
export GROUNDING_AGENT_MODEL_NAME="gpt-4o-mini"

# SAM3 configuration
export SAM3_ENDPOINT_URL="http://localhost:8003/v1/segment"
export SAM3_TIMEOUT=300

# Visualization configuration
export VIZ_MASK_ALPHA=0.15
export VIZ_FONT_SIZE_MULTIPLIER=1.2
```

Or via Python:

```python
from grounding_agent.config import AgentConfig, SAM3Config, VizConfig

agent_config = AgentConfig(
    model_name="gpt-4o-mini",
)

viz_config = VizConfig(
    mask_alpha=0.3,
    font_size_multiplier=1.5,
)
```

### SAM3 Server (Local)

Start the SAM3 server with the bundled script:

```bash
pip install -r scripts/sam3_server/requirements-sam3.txt
bash scripts/sam3_server/run_sam3_server.sh
```

The server defaults to `http://127.0.0.1:8003/v1/segment`.

## Batch Inference

Run the grounding agent on HuggingFace datasets with multi-image support:

```bash
cd scripts/
python batch_inference.py --config batch_inference_config.yaml
```

Features:
- **Multi-image support**: Segment any image via `image_index` parameter
- **Resume capability**: Automatically skips already-processed items
- **YAML configuration**: Full config with command-line overrides
- **Progress tracking**: Real-time stats with tqdm

Override settings via command line:
```bash
python batch_inference.py --config batch_inference_config.yaml \
    --dataset.split=zerobench_subquestions \
    --output.run_tag=experiment1
```

Output structure:
```
outputs/<split>/<timestamp>_<run_tag>/
├── results.jsonl    # Full results per item
├── summary.json     # Run statistics
├── meta.json        # Run configuration
└── images/          # Rendered visualizations
```

## Project Structure

```
grounding-agent/
├── grounding_agent/          # Main package
│   ├── __init__.py           # Public API exports
│   ├── agent.py              # Agent class (tool orchestration)
│   ├── config.py             # Configuration management
│   ├── tools/                # Tool abstractions (extensible)
│   │   ├── __init__.py
│   │   ├── base.py           # BaseTool abstract class
│   │   ├── sam3.py           # SAM3 segmentation tool
│   │   └── query_masks.py    # Query each mask tool
│   ├── utils/                # Utility modules
│   │   └── memory.py         # CUDA OOM handling
│   └── viz/                  # Visualization utilities
│       ├── __init__.py
│       ├── core.py           # Main visualize() function
│       ├── visualizer.py     # Visualizer class
│       ├── zoom_in.py        # Zoom visualization
│       ├── colors.py         # Color utilities
│       ├── masks.py          # Mask handling
│       └── boxes.py          # Box utilities
├── scripts/                  # Standalone scripts
│   ├── batch_inference.py    # Batch inference on datasets
│   └── batch_inference_config.yaml
├── notebooks/                # Testing & experiments
│   ├── quickstart.ipynb      # Getting started demo
│   └── grounding_agent.ipynb # Full agent demo
├── tests/                    # Unit tests
├── assets/                   # Test assets
├── requirements.txt          # Dependencies
└── pyproject.toml            # Package config
```

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=grounding_agent --cov-report=html

# Run specific test file
pytest tests/test_visualize.py -v
```

## Creating Custom Tools

Extend `BaseTool` to create custom tools:

```python
from grounding_agent.tools import BaseTool

class MyCustomTool(BaseTool):
    @property
    def name(self) -> str:
        return "my_tool"

    @property
    def description(self) -> str:
        return "Description of what my tool does."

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
        # Tool implementation
        return {"result": "processed"}
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- OpenCV >= 4.8.0
- matplotlib >= 3.7.0
- pycocotools >= 2.0.6

## License

Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
