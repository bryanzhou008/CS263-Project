# Repository Guidelines

## Project Structure & Module Organization

```
grounding-agent/
├── grounding_agent/          # Main package
│   ├── __init__.py           # Public API exports
│   ├── agent.py              # Agent class (tool orchestration)
│   ├── config.py             # Configuration management
│   ├── tools/                # Tool abstractions (extensible)
│   │   ├── base.py           # BaseTool abstract class
│   │   └── sam3.py           # SAM3 segmentation tool
│   ├── utils/                # Utility modules
│   │   └── memory.py         # CUDA OOM handling
│   └── viz/                  # Visualization utilities
│       ├── core.py           # Main visualize() function
│       ├── visualizer.py     # Visualizer class
│       ├── zoom_in.py        # Zoom visualization
│       ├── colors.py         # Color utilities
│       ├── masks.py          # Mask handling
│       └── boxes.py          # Box utilities
├── notebooks/                # Testing & experiments
│   ├── quickstart.ipynb      # Getting started demo
│   └── grounding_agent.ipynb # Full agent demo
├── tests/                    # Unit tests
├── assets/                   # Test assets (test.png)
├── requirements.txt          # Dependencies
├── pyproject.toml            # Package config
└── README.md                 # Documentation
```

### Key Entry Points
- `grounding_agent.visualize()` - Main visualization function for rendering masks/boxes
- `grounding_agent.GroundingAgent` - Agent class for tool orchestration
- `grounding_agent.SAM3Tool` - SAM3 segmentation tool implementation
- `grounding_agent.config` - Configuration classes for all components

## Build, Test, and Development Commands

```bash
# Install package in development mode
pip install -e .

# Install with dev dependencies (pytest, black, etc.)
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run tests with coverage
pytest tests/ --cov=grounding_agent --cov-report=html

# Format code
black grounding_agent tests
isort grounding_agent tests

# Type checking
mypy grounding_agent
```

## Coding Style & Naming Conventions
- Follow PEP 8 with 88-character line length (Black formatting)
- Use type hints for all public functions and methods
- `snake_case` for functions/variables, `CapWords` for classes
- Module-level `__all__` exports for public APIs
- Comprehensive docstrings using Google style

## Testing Guidelines
- All new features should include unit tests in `tests/`
- Use pytest fixtures from `tests/conftest.py` for common test data
- For visual changes, verify using `notebooks/quickstart.ipynb`
- Test assets should go in `assets/` directory

## Commit & Pull Request Guidelines
- Use clear, imperative commit messages (e.g., "Add mask overlay option")
- Keep PRs scoped to a single feature or fix
- Include a description and, for visual changes, before/after screenshots
- Run tests and linting before submitting

## Configuration & Dependencies
- Core dependencies listed in `requirements.txt` and `pyproject.toml`
- Configuration can be set via:
  - Direct instantiation of config classes
  - Environment variables (see `grounding_agent/config.py`)
- Keep optional features isolated to minimize core dependencies

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GROUNDING_AGENT_MODEL_ENDPOINT` | Model API endpoint | `http://localhost:8002/v1` |
| `GROUNDING_AGENT_MODEL_NAME` | Model name | `Qwen/Qwen3-VL-8B-Instruct` |
| `SAM3_ENDPOINT_URL` | SAM3 API endpoint | `http://localhost:8003/v1/segment` |
| `SAM3_TIMEOUT` | SAM3 request timeout (seconds) | `300` |
| `VIZ_MASK_ALPHA` | Mask transparency | `0.15` |
| `VIZ_FONT_SIZE_MULTIPLIER` | Label font size multiplier | `1.2` |
| `VIZ_BORDER_WIDTH_MULTIPLIER` | Box border width multiplier | `0.0` |
| `VIZ_LABEL_MODE` | Label mode ("1" numeric, "a" alphabetic) | `1` |
