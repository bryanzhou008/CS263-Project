# Repository Guidelines

## Project Structure & Module Organization
- `viz.py` contains the primary visualization entry point (`visualize`) for overlaying boxes/masks.
- `helpers/` provides reusable geometry and visualization utilities such as `boxes.py`, `keypoints.py`, and `color_map.py`.
- `example_clients.ipynb` shows end-to-end usage patterns.
- `test.png` is a small sample asset useful for manual visual checks.

## Build, Test, and Development Commands
- This repo does not include a build system or task runner; run code directly with Python.
- Example: open the notebook for a guided workflow: `jupyter notebook example_clients.ipynb`.
- Example: verify helper imports from the repo root: `python -c "import helpers"`.

## Coding Style & Naming Conventions
- Follow the existing Python style: 4-space indentation, PEP 8-ish formatting, and clear docstrings.
- Use type hints when adding new public functions (see `viz.py` and `helpers/*.py`).
- Naming patterns: `snake_case` for functions/variables, `CapWords` for classes, and lowercase module names.

## Testing Guidelines
- No automated test suite is present today.
- For changes that affect rendering, add a quick manual check in `example_clients.ipynb` and verify output visually (use `test.png` or a local image).

## Commit & Pull Request Guidelines
- There is no commit history in this repository yet, so no established convention.
- Use clear, imperative commit messages (e.g., "Add mask overlay option") and keep PRs scoped.
- PRs should include a short description and, for visual changes, before/after screenshots or notebook output.

## Configuration & Dependencies
- Core dependencies are implied by imports in `viz.py` and `helpers/` (e.g., `numpy`, `torch`, `opencv-python`, `Pillow`, `pycocotools`).
- Document any new dependency in your PR description and keep optional features well isolated.
