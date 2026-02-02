#!/usr/bin/env python3
"""
Batch inference script for Grounding-Agent.

Runs the grounding agent on a HuggingFace dataset with multi-image support.
Supports resume capability, progress tracking, and YAML configuration.

Usage:
    python batch_inference.py --config batch_inference_config.yaml
    python batch_inference.py --config batch_inference_config.yaml --dataset.split zerobench_subquestions
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pycocotools.mask as mask_utils
import requests
import yaml
from datasets import load_dataset
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

# Add parent directory to path for grounding_agent imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from grounding_agent import visualize


# =============================================================================
# Helper Functions
# =============================================================================


def pil_to_data_url(img: Image.Image) -> str:
    """Convert PIL Image to data URL for message content."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def pil_to_base64(img: Image.Image) -> str:
    """Convert PIL Image to base64 string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def extract_tagged_content(text: str, tag: str) -> str:
    """Extract content between XML-style tags."""
    pattern = rf"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def extract_json_from_text(text: str) -> Optional[dict]:
    """Extract JSON object from text, handling various formats."""
    decoder = json.JSONDecoder()
    idx = 0
    candidates = []
    while idx < len(text):
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            candidates.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1

    # Return the last valid JSON object with an "action" key
    for obj in reversed(candidates):
        if isinstance(obj, dict) and "action" in obj:
            return obj

    # If no action found, return any JSON object
    if candidates:
        return candidates[-1]

    return None


def parse_agent_response(raw_reply: str) -> dict:
    """
    Parse the structured agent response with perception, thinking, and action sections.

    Returns a dict with:
        - perception: str (what the agent observes)
        - thinking: str (agent's reasoning)
        - action: dict (parsed action JSON)
        - action_type: str ('tool_call', 'final_answer', 'select_masks', or None)
        - raw: str (original response)
    """
    result = {
        "perception": extract_tagged_content(raw_reply, "perception"),
        "thinking": extract_tagged_content(raw_reply, "thinking"),
        "action": None,
        "action_type": None,
        "raw": raw_reply,
    }

    # Extract action section and parse JSON
    action_text = extract_tagged_content(raw_reply, "action")
    if action_text:
        action_json = extract_json_from_text(action_text)
        if action_json:
            result["action"] = action_json
            result["action_type"] = action_json.get("action")

    # Fallback: if no tagged action, try to find JSON anywhere in response
    if result["action"] is None:
        action_json = extract_json_from_text(raw_reply)
        if action_json:
            result["action"] = action_json
            result["action_type"] = action_json.get("action")

    return result


def png_b64_to_rle(png_b64: str, orig_h: int, orig_w: int) -> str:
    """Convert a base64-encoded PNG mask to COCO RLE format."""
    mask_bytes = base64.b64decode(png_b64)
    mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
    if mask_img.size != (orig_w, orig_h):
        mask_img = mask_img.resize((orig_w, orig_h), Image.NEAREST)
    mask_np = (np.array(mask_img) > 127).astype(np.uint8)
    mask_fortran = np.asfortranarray(mask_np)
    rle = mask_utils.encode(mask_fortran)
    return rle["counts"].decode("utf-8")


def sort_sam3_output_left_to_right(sam3_output: dict) -> dict:
    """
    Sort SAM3 output (boxes, masks, scores) from left to right based on box x-coordinate.
    """
    boxes = sam3_output.get("boxes", [])
    masks = sam3_output.get("masks_png_b64", [])
    scores = sam3_output.get("scores", [])

    if not boxes:
        return sam3_output

    # Create indices sorted by left x-coordinate of bounding box
    sorted_indices = sorted(range(len(boxes)), key=lambda i: boxes[i][0])

    # Reorder all lists using sorted indices
    sorted_boxes = [boxes[i] for i in sorted_indices]
    sorted_masks = [masks[i] for i in sorted_indices] if masks else []
    sorted_scores = [scores[i] for i in sorted_indices] if scores else []

    # Return new dict with sorted values
    result = dict(sam3_output)
    result["boxes"] = sorted_boxes
    result["masks_png_b64"] = sorted_masks
    result["scores"] = sorted_scores
    return result


def extract_answer_from_response(response_text: str, answer_format: str = "yes_no") -> str:
    """
    Extract the answer from VLM response for query_each_mask.
    """
    # Try to extract from <answer>...</answer> tags
    answer = extract_tagged_content(response_text, "answer")

    if not answer:
        if answer_format == "yes_no":
            text_upper = response_text.upper()
            if re.search(r"\bYES\b", text_upper):
                answer = "YES"
            elif re.search(r"\bNO\b", text_upper):
                answer = "NO"
            else:
                answer = response_text.strip()
        else:
            lines = response_text.strip().split("\n")
            answer = lines[-1].strip() if lines else response_text.strip()

    # Normalize yes/no answers
    if answer_format == "yes_no":
        answer_upper = answer.upper().strip()
        if answer_upper in ("Y", "YES", "TRUE", "CORRECT", "AFFIRMATIVE"):
            return "YES"
        elif answer_upper in ("N", "NO", "FALSE", "INCORRECT", "NEGATIVE"):
            return "NO"

    return answer


# =============================================================================
# Config Loading
# =============================================================================


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: dict, overrides: List[str]) -> dict:
    """Apply command-line overrides to config (e.g., --dataset.split=test)."""
    for override in overrides:
        if "=" in override:
            key, value = override.split("=", 1)
        else:
            # Handle --key value style by skipping (argparse will handle)
            continue

        # Remove leading dashes
        key = key.lstrip("-")

        # Navigate nested keys
        keys = key.split(".")
        d = cfg
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]

        # Try to parse value as appropriate type
        try:
            # Try int
            d[keys[-1]] = int(value)
        except ValueError:
            try:
                # Try float
                d[keys[-1]] = float(value)
            except ValueError:
                # Try bool
                if value.lower() in ("true", "false"):
                    d[keys[-1]] = value.lower() == "true"
                else:
                    d[keys[-1]] = value

    return cfg


# =============================================================================
# Output Management
# =============================================================================


def save_result_html(
    result: dict,
    output_path: str,
    images: List[Image.Image] = None,
    user_query: str = None,
    ground_truth: str = None,
):
    """
    Save inference result as a self-contained HTML file with embedded images.

    Args:
        result: The dict returned by run_grounding_inference()
        output_path: Path to save the HTML file
        images: Optional list of input PIL images (to include in report)
        user_query: Optional user query string
        ground_truth: Optional ground truth answer
    """
    import html as html_module

    # HTML template with embedded CSS
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Grounding Agent Result</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .header h1 {
            margin: 0 0 10px 0;
        }
        .header .query {
            font-size: 1.1em;
            opacity: 0.9;
        }
        .header .ground-truth {
            font-size: 1em;
            opacity: 0.85;
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid rgba(255,255,255,0.3);
        }
        .input-images {
            background: white;
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }
        .input-images h2 {
            margin-top: 0;
            color: #555;
        }
        .input-images .image-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
        }
        .input-images .image-item {
            flex: 1;
            min-width: 200px;
            max-width: 400px;
        }
        .input-images .image-item img {
            width: 100%;
            height: auto;
            border-radius: 5px;
            border: 1px solid #ddd;
        }
        .input-images .image-label {
            font-size: 0.85em;
            color: #666;
            margin-top: 5px;
            text-align: center;
        }
        .turn {
            background: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }
        .turn-header {
            font-size: 1.2em;
            font-weight: bold;
            color: #667eea;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #eee;
        }
        .section {
            margin-bottom: 15px;
            padding: 12px;
            border-radius: 8px;
        }
        .section-label {
            font-weight: bold;
            font-size: 0.85em;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }
        .perception {
            background-color: #e8f4fd;
            border-left: 4px solid #2196F3;
        }
        .perception .section-label {
            color: #1976D2;
        }
        .thinking {
            background-color: #fff3e0;
            border-left: 4px solid #FF9800;
        }
        .thinking .section-label {
            color: #F57C00;
        }
        .action {
            background-color: #f3e5f5;
            border-left: 4px solid #9C27B0;
        }
        .action .section-label {
            color: #7B1FA2;
        }
        .action pre {
            background-color: #2d2d2d;
            color: #f8f8f2;
            padding: 12px;
            border-radius: 5px;
            overflow-x: auto;
            margin: 8px 0 0 0;
            font-size: 0.9em;
        }
        .rendered-image {
            margin-top: 15px;
            text-align: center;
        }
        .rendered-image img {
            max-width: 100%;
            height: auto;
            border-radius: 5px;
            border: 1px solid #ddd;
        }
        .rendered-image .caption {
            font-size: 0.85em;
            color: #666;
            margin-top: 8px;
        }
        .final-answer {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
        }
        .final-answer h2 {
            margin-top: 0;
        }
        .final-answer .answer-text {
            font-size: 1.1em;
            line-height: 1.6;
        }
        .selected-masks {
            background-color: #e0f2f1;
            padding: 15px;
            border-radius: 8px;
            margin-top: 15px;
        }
        .selected-masks .label {
            font-weight: bold;
            color: #00796B;
        }
        .query-masks-result {
            background-color: #e8f5e9;
            border-left: 4px solid #4CAF50;
            padding: 12px;
            border-radius: 8px;
            margin-top: 15px;
        }
        .query-masks-result .section-label {
            color: #2E7D32;
        }
    </style>
</head>
<body>
"""

    # Header
    html_content += '<div class="header">\n'
    html_content += "    <h1>Grounding Agent Result</h1>\n"
    if user_query:
        html_content += f'    <div class="query"><strong>Query:</strong> {html_module.escape(user_query)}</div>\n'
    if ground_truth:
        html_content += f'    <div class="ground-truth"><strong>Ground Truth:</strong> {html_module.escape(str(ground_truth))}</div>\n'
    html_content += "</div>\n"

    # Input images
    if images:
        html_content += '<div class="input-images">\n'
        html_content += f"    <h2>Input Image{'s' if len(images) > 1 else ''}</h2>\n"
        html_content += '    <div class="image-grid">\n'
        for i, img in enumerate(images):
            img_b64 = pil_to_base64(img)
            html_content += '        <div class="image-item">\n'
            html_content += f'            <img src="data:image/png;base64,{img_b64}" alt="Input image {i}">\n'
            if len(images) > 1:
                html_content += f'            <div class="image-label">Image {i}</div>\n'
            html_content += "        </div>\n"
        html_content += "    </div>\n"
        html_content += "</div>\n"

    # Turns
    turns = result.get("turns", [])
    for turn_info in turns:
        turn_num = turn_info.get("turn", "?")
        html_content += '<div class="turn">\n'
        html_content += f'    <div class="turn-header">Turn {turn_num}</div>\n'

        # Perception
        perception = turn_info.get("perception", "")
        if perception:
            html_content += '    <div class="section perception">\n'
            html_content += '        <div class="section-label">Perception</div>\n'
            html_content += f"        <div>{html_module.escape(perception)}</div>\n"
            html_content += "    </div>\n"

        # Thinking
        thinking = turn_info.get("thinking", "")
        if thinking:
            html_content += '    <div class="section thinking">\n'
            html_content += '        <div class="section-label">Thinking</div>\n'
            html_content += f"        <div>{html_module.escape(thinking)}</div>\n"
            html_content += "    </div>\n"

        # Action
        action = turn_info.get("action")
        action_type = turn_info.get("action_type", "")
        if action:
            html_content += '    <div class="section action">\n'
            html_content += f'        <div class="section-label">Action: {html_module.escape(action_type or "unknown")}</div>\n'
            action_json = json.dumps(action, indent=2)
            html_content += f"        <pre>{html_module.escape(action_json)}</pre>\n"
            html_content += "    </div>\n"

        # Rendered image (if tool was called this turn)
        rendered_img = turn_info.get("rendered_image")
        if rendered_img is not None:
            img_b64 = pil_to_base64(rendered_img)
            html_content += '    <div class="rendered-image">\n'
            html_content += f'        <img src="data:image/png;base64,{img_b64}" alt="Rendered masks">\n'
            html_content += '        <div class="caption">Segmentation masks overlay</div>\n'
            html_content += "    </div>\n"

        # Query masks result (if query_each_mask was called)
        query_masks_result = turn_info.get("query_masks_result")
        if query_masks_result:
            html_content += '    <div class="query-masks-result">\n'
            html_content += '        <div class="section-label">Query Each Mask Result</div>\n'
            summary = query_masks_result.get("summary", {})
            html_content += f"        <pre>{html_module.escape(json.dumps(summary, indent=2))}</pre>\n"
            html_content += "    </div>\n"

        html_content += "</div>\n"

    # Final answer
    final_answer = result.get("final_answer")
    selected_masks = result.get("selected_masks")

    if final_answer or selected_masks:
        html_content += '<div class="final-answer">\n'
        html_content += "    <h2>Final Answer</h2>\n"
        if final_answer:
            html_content += f'    <div class="answer-text">{html_module.escape(str(final_answer))}</div>\n'
        if selected_masks:
            html_content += '    <div class="selected-masks">\n'
            html_content += f'        <span class="label">Selected Masks:</span> {html_module.escape(str(selected_masks))}\n'
            html_content += "    </div>\n"
        html_content += "</div>\n"

    html_content += """
</body>
</html>
"""

    # Write to file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_content)


def setup_output_dir(cfg: dict) -> str:
    """Create output directory structure and return the run directory path."""
    root_dir = cfg["output"]["root_dir"]
    dataset_split = cfg["dataset"].get("split", "default")
    run_tag = cfg["output"].get("run_tag", "default")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_dir = os.path.join(root_dir, dataset_split, f"{timestamp}_{run_tag}")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "results"), exist_ok=True)

    # Save config to run directory
    meta_path = os.path.join(run_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(
            {
                "config": cfg,
                "start_time": datetime.now().isoformat(),
                "script_version": "2.0.0",
            },
            f,
            indent=2,
        )

    return run_dir


def load_done_ids_from_jsonl(jsonl_path: str) -> set:
    """Load question IDs that have already been processed.

    Handles both compact JSON (one line per record) and indented JSON
    (multi-line records separated by closing braces).
    """
    done_ids = set()
    if not os.path.exists(jsonl_path):
        return done_ids

    with open(jsonl_path, "r") as f:
        content = f.read()

    # Try to parse as multiple JSON objects (handles indented format)
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(content):
        # Skip whitespace
        while idx < len(content) and content[idx] in " \t\n\r":
            idx += 1
        if idx >= len(content):
            break
        try:
            record, end = decoder.raw_decode(content, idx)
            if isinstance(record, dict) and "question_id" in record:
                done_ids.add(record["question_id"])
            idx = end
        except json.JSONDecodeError:
            # Skip to next character and try again
            idx += 1

    return done_ids


def safe_jsonl_append(jsonl_path: str, record: dict):
    """Safely append a record to JSONL file with indentation for readability."""
    with open(jsonl_path, "a") as f:
        f.write(json.dumps(record, indent=2) + "\n")


def save_instance_results(
    run_dir: str,
    question_id: str,
    item: dict,
    result: dict,
    images: List[Image.Image],
) -> dict:
    """
    Save all results for a single instance to its own folder.

    Args:
        run_dir: Base run directory
        question_id: Unique identifier for this question
        item: Original dataset item
        result: Inference result dict
        images: List of input PIL images

    Returns:
        dict with paths: result_dir, html_path, rendered_image_path
    """
    # Sanitize question_id for use as folder name
    safe_id = re.sub(r"[^\w\-_.]", "_", str(question_id))
    result_dir = os.path.join(run_dir, "results", safe_id)
    os.makedirs(result_dir, exist_ok=True)

    # Relative paths (relative to run_dir)
    rel_result_dir = f"results/{safe_id}"
    rel_html_path = f"results/{safe_id}/report.html"
    rel_rendered_path = None

    # Save full result.json
    result_json_path = os.path.join(result_dir, "result.json")
    # Create a serializable version of result (exclude PIL images in turns)
    result_serializable = {
        "final_answer": result.get("final_answer"),
        "selected_masks": result.get("selected_masks"),
        "num_turns": result.get("num_turns", 0),
        "num_masks": result.get("num_masks", 0),
        "error": result.get("error"),
        "turns": [],
    }
    for turn in result.get("turns", []):
        turn_copy = {
            "turn": turn.get("turn"),
            "perception": turn.get("perception"),
            "thinking": turn.get("thinking"),
            "action_type": turn.get("action_type"),
            "action": turn.get("action"),
            "raw": turn.get("raw"),
            "query_masks_result": turn.get("query_masks_result"),
        }
        result_serializable["turns"].append(turn_copy)

    with open(result_json_path, "w") as f:
        json.dump(result_serializable, f, indent=2)

    # Save rendered image if available
    rendered_img = result.get("rendered_image")
    if rendered_img is not None:
        rendered_path = os.path.join(result_dir, "rendered.png")
        rendered_img.save(rendered_path)
        rel_rendered_path = f"results/{safe_id}/rendered.png"

    # Save HTML report
    html_path = os.path.join(result_dir, "report.html")
    save_result_html(
        result=result,
        output_path=html_path,
        images=images,
        user_query=item.get("question_text", ""),
        ground_truth=item.get("question_answer", ""),
    )

    return {
        "result_dir": rel_result_dir,
        "html_path": rel_html_path,
        "rendered_image_path": rel_rendered_path,
    }


# =============================================================================
# Tool Functions
# =============================================================================


def segment_phrase(
    image: Image.Image,
    text_prompt: str,
    sam3_endpoint: str,
    sam3_timeout: int = 300,
) -> dict:
    """
    Call SAM3 endpoint to segment objects matching the text prompt.

    Args:
        image: PIL Image to segment
        text_prompt: Text description of objects to segment
        sam3_endpoint: SAM3 API endpoint URL
        sam3_timeout: Request timeout in seconds

    Returns:
        SAM3 response dict with boxes, masks_png_b64, scores
    """
    # Save image to temp file
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        image.save(f, format="PNG")
        temp_path = f.name

    try:
        with open(temp_path, "rb") as f:
            files = {"image": (os.path.basename(temp_path), f, "image/png")}
            data = {
                "prompt": text_prompt,
                "return_masks_png_b64": "true",
            }
            resp = requests.post(sam3_endpoint, files=files, data=data, timeout=sam3_timeout)
        resp.raise_for_status()
        return resp.json()
    finally:
        os.unlink(temp_path)


def query_single_mask(
    masks_result: dict,
    mask_index: int,
    question: str,
    query_mask_prompt: str,
    vlm_endpoint: str,
    model_name: str,
    max_tokens: int = 512,
    verbose: bool = False,
) -> dict:
    """
    Query the VLM about a single mask.
    """
    try:
        # Get visualization images for this specific mask
        single_mask_img, zoomed_img = visualize(
            masks_result,
            zoom_in_index=mask_index,
            mask_alpha=0.15,
            zoom_mask_alpha=0,
        )

        # Convert images to base64
        single_mask_b64 = pil_to_base64(single_mask_img)
        zoomed_b64 = pil_to_base64(zoomed_img)

        # Build the VLM request
        messages = [
            {"role": "system", "content": query_mask_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Context image (full scene with mask overlay):"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{single_mask_b64}"},
                    },
                    {"type": "text", "text": "Zoomed image (detailed view with mask border only):"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{zoomed_b64}"},
                    },
                    {"type": "text", "text": question},
                ],
            },
        ]

        # Extract base URL from endpoint
        base_url = vlm_endpoint.replace("/chat/completions", "")
        client = OpenAI(base_url=base_url, api_key="EMPTY")

        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
        )

        raw_response = resp.choices[0].message.content

        return {
            "mask_index": mask_index,
            "raw_response": raw_response,
            "success": True,
        }

    except Exception as e:
        return {
            "mask_index": mask_index,
            "raw_response": "",
            "error": str(e),
            "success": False,
        }


def query_each_mask(
    masks_result: dict,
    question: str,
    query_mask_prompt: str,
    vlm_endpoint: str,
    model_name: str,
    max_tokens: int = 512,
    answer_format: str = "yes_no",
    verbose: bool = False,
) -> dict:
    """
    Execute query_each_mask tool: iterate over masks and ask a question about each one.
    """
    num_masks = len(masks_result.get("pred_masks", []))

    if num_masks == 0:
        return {
            "total_masks": 0,
            "summary": {"yes_count": 0, "no_count": 0, "yes_mask_indices": []},
            "per_mask_results": [],
        }

    # Query each mask sequentially
    per_mask_results = []
    yes_count = 0
    no_count = 0
    yes_mask_indices = []
    other_answers = []

    for i in range(num_masks):
        result = query_single_mask(
            masks_result,
            i,
            question,
            query_mask_prompt,
            vlm_endpoint,
            model_name,
            max_tokens,
            verbose=verbose,
        )

        if result["success"]:
            answer = extract_answer_from_response(result["raw_response"], answer_format)
        else:
            answer = "ERROR"

        mask_result = {
            "mask_index": i,
            "answer": answer,
            "raw_response": result.get("raw_response", ""),
        }
        if "error" in result:
            mask_result["error"] = result["error"]

        per_mask_results.append(mask_result)

        # Aggregate for yes_no format
        if answer_format == "yes_no":
            if answer == "YES":
                yes_count += 1
                yes_mask_indices.append(i)
            elif answer == "NO":
                no_count += 1
            else:
                other_answers.append({"mask_index": i, "answer": answer})

    # Build summary
    if answer_format == "yes_no":
        summary = {
            "yes_count": yes_count,
            "no_count": no_count,
            "yes_mask_indices": yes_mask_indices,
        }
        if other_answers:
            summary["other_answers"] = other_answers
    else:
        summary = {
            "answers": [r["answer"] for r in per_mask_results],
        }

    return {
        "total_masks": num_masks,
        "summary": summary,
        "per_mask_results": per_mask_results,
    }


# =============================================================================
# Main Inference Function
# =============================================================================


def run_grounding_inference(
    images: List[Image.Image],
    user_query: str,
    system_prompt: str,
    user_prompt_template: str,
    query_mask_prompt: str,
    model_endpoint: str = "http://localhost:8002/v1",
    model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
    max_tokens: int = 4096,
    sam3_endpoint: str = "http://localhost:8003/v1/segment",
    sam3_timeout: int = 300,
    query_masks_endpoint: str = "http://localhost:8002/v1/chat/completions",
    query_masks_max_tokens: int = 512,
    max_turns: int = 100,
    mask_alpha: float = 0.15,
    label_mode: str = "1",
    font_size_multiplier: float = 1.2,
    border_width_multiplier: float = 0.0,
    verbose: bool = False,
) -> dict:
    """
    Run grounding agent inference on a question with multiple images.

    Args:
        images: List of PIL Images
        user_query: User's question about the image(s)
        system_prompt: System prompt for the agent
        user_prompt_template: Template for user prompt
        query_mask_prompt: System prompt for query_each_mask
        model_endpoint: VLM API endpoint
        model_name: Model name for API calls
        max_tokens: Max tokens for model responses
        sam3_endpoint: SAM3 segmentation endpoint
        sam3_timeout: SAM3 request timeout
        query_masks_endpoint: Endpoint for query_each_mask VLM calls
        query_masks_max_tokens: Max tokens for mask queries
        max_turns: Maximum agent turns
        mask_alpha: Mask overlay transparency
        label_mode: "1" for numeric, "a" for alphabetic
        font_size_multiplier: Label font size multiplier
        border_width_multiplier: Mask border width multiplier
        verbose: Print debug output

    Returns:
        dict with final_answer, rendered_image, selected_masks, num_turns, turns
    """
    if not images:
        return {
            "final_answer": None,
            "rendered_image": None,
            "selected_masks": None,
            "num_turns": 0,
            "num_masks": 0,
            "turns": [],
            "error": "No images provided",
        }

    client = OpenAI(base_url=model_endpoint, api_key="EMPTY")

    # Combine user prompt template with actual query
    full_user_prompt = f"{user_prompt_template}\n\n---\n\nUSER QUERY: {user_query}"

    # Build initial user content with all images
    initial_user_content = [
        {"type": "text", "text": full_user_prompt},
    ]

    # Add all images with labels
    for i, img in enumerate(images):
        initial_user_content.append({"type": "text", "text": f"Image {i}:"})
        initial_user_content.append(
            {"type": "image_url", "image_url": {"url": pil_to_data_url(img)}}
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": initial_user_content},
    ]

    rendered = None
    final_answer = None
    selected_masks = None
    turns_data = []
    last_viz_input = None
    last_image_index = 0  # Track which image was last segmented

    # Tool loop
    for turn in range(max_turns):
        if verbose:
            print(f"=== Turn {turn + 1} ===")

        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
        )

        raw_reply = resp.choices[0].message.content
        parsed = parse_agent_response(raw_reply)

        turn_info = {
            "turn": turn + 1,
            "perception": parsed["perception"],
            "thinking": parsed["thinking"],
            "action_type": parsed["action_type"],
            "action": parsed["action"],
            "raw": raw_reply,
            "rendered_image": None,
            "query_masks_result": None,
        }
        turns_data.append(turn_info)

        if verbose and parsed["action"]:
            print(f"Action: {json.dumps(parsed['action'], indent=2)}")

        action_type = parsed["action_type"]
        action = parsed["action"]

        # Handle different action types
        if action_type == "tool_call":
            tool_name = action.get("tool_name")
            tool_args = action.get("tool_args", {})

            if tool_name == "segment_phrase":
                text_prompt = tool_args.get("text_prompt", "")
                image_index = tool_args.get("image_index", 0)

                if not text_prompt:
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append(
                        {"role": "user", "content": "Error: text_prompt is required."}
                    )
                    continue

                # Validate image_index
                if image_index < 0 or image_index >= len(images):
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Error: image_index {image_index} is out of range. Valid range: 0 to {len(images) - 1}.",
                        }
                    )
                    continue

                if verbose:
                    print(f"Segmenting image {image_index} with prompt: '{text_prompt}'")

                try:
                    out = segment_phrase(
                        images[image_index], text_prompt, sam3_endpoint, sam3_timeout
                    )
                except Exception as e:
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append(
                        {"role": "user", "content": f"Tool execution failed: {str(e)}"}
                    )
                    continue

                # Sort masks left-to-right
                out = sort_sam3_output_left_to_right(out)
                mask_count = len(out.get("boxes", []))

                if verbose:
                    print(f"Generated {mask_count} masks")

                # Transform output for visualize()
                image = images[image_index]
                orig_img_w, orig_img_h = image.size

                # Save image to temp file for viz_input
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                    image.save(f, format="PNG")
                    temp_img_path = f.name

                rle_masks = [
                    png_b64_to_rle(png_b64, orig_img_h, orig_img_w)
                    for png_b64 in out.get("masks_png_b64", [])
                ]

                viz_input = {
                    "original_image_path": temp_img_path,
                    "orig_img_h": orig_img_h,
                    "orig_img_w": orig_img_w,
                    "pred_boxes": out.get("boxes", []),
                    "pred_scores": out.get("scores", []),
                    "pred_masks": rle_masks,
                }

                last_viz_input = viz_input
                last_image_index = image_index

                # Visualize
                try:
                    rendered = visualize(
                        viz_input,
                        mask_alpha=mask_alpha,
                        label_mode=label_mode,
                        font_size_multiplier=font_size_multiplier,
                        border_width_multiplier=border_width_multiplier,
                    )
                    turn_info["rendered_image"] = rendered
                except Exception as e:
                    if verbose:
                        print(f"Visualization failed: {e}")
                    rendered = None

                # Clean up temp file
                os.unlink(temp_img_path)

                # Continue conversation
                messages.append({"role": "assistant", "content": raw_reply})

                followup_content = [
                    {
                        "type": "text",
                        "text": f"segment_phrase on image {image_index} generated {mask_count} mask(s). Examine the masks carefully and continue.",
                    }
                ]
                if rendered is not None:
                    followup_content.append(
                        {"type": "image_url", "image_url": {"url": pil_to_data_url(rendered)}}
                    )

                messages.append({"role": "user", "content": followup_content})
                continue

            elif tool_name == "query_each_mask":
                question = tool_args.get("question", "")
                answer_format = tool_args.get("answer_format", "yes_no")

                if not question:
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Error: question is required for query_each_mask.",
                        }
                    )
                    continue

                if last_viz_input is None:
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Error: No masks available. Please run segment_phrase first.",
                        }
                    )
                    continue

                if verbose:
                    print(f"query_each_mask: '{question}'")

                try:
                    query_result = query_each_mask(
                        last_viz_input,
                        question,
                        query_mask_prompt,
                        query_masks_endpoint,
                        model_name,
                        query_masks_max_tokens,
                        answer_format=answer_format,
                        verbose=verbose,
                    )
                    turn_info["query_masks_result"] = query_result
                except Exception as e:
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append(
                        {"role": "user", "content": f"Tool execution failed: {str(e)}"}
                    )
                    continue

                messages.append({"role": "assistant", "content": raw_reply})

                summary = query_result.get("summary", {})
                total_masks = query_result.get("total_masks", 0)

                result_text = f"query_each_mask completed. Queried {total_masks} mask(s).\n"
                result_text += f"Summary: {json.dumps(summary, indent=2)}\n"
                result_text += "Use this information to answer the user's question."

                messages.append({"role": "user", "content": result_text})
                continue

            else:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Unknown tool '{tool_name}'. Available: segment_phrase, query_each_mask",
                    }
                )
                continue

        elif action_type == "final_answer":
            final_answer = action.get("answer", parsed["thinking"] or raw_reply)
            break

        elif action_type == "select_masks":
            selected_masks = action.get("mask_ids", [])
            final_answer = action.get("answer", "")
            break

        else:
            # No recognized action - extract answer from response
            if parsed["perception"] or parsed["thinking"]:
                final_answer = parsed["thinking"] or parsed["perception"] or raw_reply
            else:
                final_answer = raw_reply
            break

    # Calculate total masks from last viz_input
    num_masks = 0
    if last_viz_input:
        num_masks = len(last_viz_input.get("pred_masks", []))

    return {
        "final_answer": final_answer,
        "rendered_image": rendered,
        "selected_masks": selected_masks,
        "num_turns": len(turns_data),
        "num_masks": num_masks,
        "turns": turns_data,
        "error": None,
    }


# =============================================================================
# Record Building
# =============================================================================


def build_record(
    item: dict,
    result: dict,
    instance_paths: dict,
    elapsed_s: float,
    idx: int,
) -> dict:
    """Build a JSONL record from inference result.

    Args:
        item: Original dataset item
        result: Inference result dict
        instance_paths: Dict from save_instance_results with result_dir, html_path, rendered_image_path
        elapsed_s: Elapsed time in seconds
        idx: Item index
    """
    final_answer = result.get("final_answer")

    return {
        "idx": idx,
        "question_id": item.get("question_id", str(idx)),
        "question_text": item.get("question_text", ""),
        "ground_truth": item.get("question_answer", ""),
        "final_answer": final_answer,
        "num_images": len(item.get("question_images_decoded", [])),
        "num_masks": result.get("num_masks", 0),
        "num_turns": result.get("num_turns", 0),
        "elapsed_s": round(elapsed_s, 2),
        "result_dir": instance_paths.get("result_dir"),
        "html_path": instance_paths.get("html_path"),
        "rendered_image_path": instance_paths.get("rendered_image_path"),
        "error": result.get("error"),
    }


def build_error_record(
    item: dict,
    error: Exception,
    idx: int,
    instance_paths: Optional[dict] = None,
) -> dict:
    """Build a JSONL record for a failed inference."""
    return {
        "idx": idx,
        "question_id": item.get("question_id", str(idx)),
        "question_text": item.get("question_text", ""),
        "ground_truth": item.get("question_answer", ""),
        "final_answer": None,
        "num_images": len(item.get("question_images_decoded", [])),
        "num_masks": 0,
        "num_turns": 0,
        "elapsed_s": 0,
        "result_dir": instance_paths.get("result_dir") if instance_paths else None,
        "html_path": instance_paths.get("html_path") if instance_paths else None,
        "rendered_image_path": None,
        "error": str(error),
    }


def compute_summary_stats(jsonl_path: str) -> dict:
    """
    Compute summary statistics from results JSONL file.

    Returns dict with counts and averages.
    """
    stats = {
        "total": 0,
        "completed": 0,
        "errors": 0,
        "avg_turns": 0.0,
        "avg_masks": 0.0,
        "avg_time_s": 0.0,
        "total_time_s": 0.0,
    }

    if not os.path.exists(jsonl_path):
        return stats

    records = []
    with open(jsonl_path, "r") as f:
        for line in f:
            try:
                records.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue

    stats["total"] = len(records)

    if not records:
        return stats

    completed = [r for r in records if r.get("error") is None]
    errors = [r for r in records if r.get("error") is not None]

    stats["completed"] = len(completed)
    stats["errors"] = len(errors)

    if completed:
        stats["avg_turns"] = sum(r.get("num_turns", 0) for r in completed) / len(completed)
        stats["avg_masks"] = sum(r.get("num_masks", 0) for r in completed) / len(completed)
        stats["avg_time_s"] = sum(r.get("elapsed_s", 0) for r in completed) / len(completed)

    stats["total_time_s"] = sum(r.get("elapsed_s", 0) for r in records)

    return stats


def save_summary(run_dir: str, stats: dict):
    """Save summary statistics to the run directory."""
    summary_path = os.path.join(run_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(stats, f, indent=2)


# =============================================================================
# Main
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Run batch inference with grounding agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="batch_inference_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration and exit without running inference",
    )

    args, unknown = parser.parse_known_args()

    # Load config
    config_path = args.config
    if not os.path.exists(config_path):
        # Try relative to script directory
        script_dir = Path(__file__).parent
        config_path = script_dir / args.config
        if not config_path.exists():
            print(f"Error: Config file not found: {args.config}")
            sys.exit(1)
        config_path = str(config_path)

    cfg = load_config(config_path)

    # Apply command-line overrides
    cfg = apply_overrides(cfg, unknown)

    if args.dry_run:
        print("Configuration:")
        print(yaml.dump(cfg, default_flow_style=False))
        return

    # Load prompts
    script_dir = Path(__file__).parent

    def resolve_path(path_str: str) -> str:
        """Resolve path relative to script directory."""
        p = Path(path_str)
        if p.is_absolute():
            return str(p)
        return str(script_dir / p)

    system_prompt_path = resolve_path(cfg["prompts"]["system"])
    user_prompt_path = resolve_path(cfg["prompts"]["user"])
    query_mask_prompt_path = resolve_path(cfg["prompts"]["query_mask"])

    system_prompt = Path(system_prompt_path).read_text()
    user_prompt_template = Path(user_prompt_path).read_text()
    query_mask_prompt = Path(query_mask_prompt_path).read_text()

    # Modify system prompt for multi-image support
    multi_image_instruction = """

MULTI-IMAGE SUPPORT:
When calling segment_phrase, you can specify which image to segment using the image_index parameter (0-indexed).
If not specified, defaults to image 0.

Example: {"action": "tool_call", "tool_name": "segment_phrase", "tool_args": {"text_prompt": "person", "image_index": 1}}
"""
    system_prompt = system_prompt + multi_image_instruction

    # Load dataset
    print(f"Loading dataset: {cfg['dataset']['repo_id']}")
    ds = load_dataset(
        cfg["dataset"]["repo_id"],
        split=cfg["dataset"]["split"],
        cache_dir=cfg["dataset"].get("cache_dir"),
    )
    print(f"Dataset loaded: {len(ds)} items")

    # Setup output directory
    run_dir = setup_output_dir(cfg)
    results_jsonl = os.path.join(run_dir, "results.jsonl")
    print(f"Output directory: {run_dir}")

    # Resume support
    done_ids = set()
    if cfg["output"].get("resume", True):
        done_ids = load_done_ids_from_jsonl(results_jsonl)
        if done_ids:
            print(f"Resuming: {len(done_ids)} items already processed")

    # Stats tracking
    total_processed = 0
    total_errors = 0
    total_time = 0

    # Main loop
    pbar = tqdm(enumerate(ds), total=len(ds), desc="Processing")
    for idx, item in pbar:
        qid = item.get("question_id", str(idx))

        if qid in done_ids:
            pbar.set_postfix_str(f"Skipped (done): {qid}")
            continue

        start_time = time.time()

        try:
            # Get images from dataset
            images = item.get("question_images_decoded", [])
            if not images:
                # Try alternate field names
                images = item.get("images", [])
                if not images and "image" in item:
                    images = [item["image"]]

            # Ensure images are PIL Images
            pil_images = []
            for img in images:
                if isinstance(img, Image.Image):
                    pil_images.append(img)
                elif isinstance(img, str):
                    # Could be a path or base64
                    if os.path.exists(img):
                        pil_images.append(Image.open(img))
                    else:
                        # Assume base64
                        img_bytes = base64.b64decode(img)
                        pil_images.append(Image.open(io.BytesIO(img_bytes)))

            # Run inference
            result = run_grounding_inference(
                images=pil_images,
                user_query=item.get("question_text", ""),
                system_prompt=system_prompt,
                user_prompt_template=user_prompt_template,
                query_mask_prompt=query_mask_prompt,
                model_endpoint=cfg["model"]["endpoint"],
                model_name=cfg["model"]["name"],
                max_tokens=cfg["model"]["max_tokens"],
                sam3_endpoint=cfg["sam3"]["endpoint"],
                sam3_timeout=cfg["sam3"]["timeout"],
                query_masks_endpoint=cfg["query_masks"]["endpoint"],
                query_masks_max_tokens=cfg["query_masks"]["max_tokens"],
                max_turns=cfg["agent"]["max_turns"],
                mask_alpha=cfg["visualization"]["mask_alpha"],
                label_mode=cfg["visualization"]["label_mode"],
                font_size_multiplier=cfg["visualization"].get("font_size_multiplier", 1.2),
                border_width_multiplier=cfg["visualization"].get(
                    "border_width_multiplier", 0.0
                ),
                verbose=False,
            )

            elapsed_s = time.time() - start_time
            total_time += elapsed_s

            # Save all instance results (HTML report, result.json, rendered image)
            instance_paths = save_instance_results(
                run_dir=run_dir,
                question_id=qid,
                item=item,
                result=result,
                images=pil_images,
            )

            # Build and save record
            record = build_record(item, result, instance_paths, elapsed_s, idx)
            total_processed += 1

        except Exception as e:
            elapsed_s = time.time() - start_time
            record = build_error_record(item, e, idx, instance_paths=None)
            total_errors += 1

        safe_jsonl_append(results_jsonl, record)

        # Update progress bar
        avg_time = total_time / max(total_processed, 1)
        pbar.set_postfix_str(
            f"Done: {total_processed}, Errors: {total_errors}, Avg: {avg_time:.1f}s"
        )

    # Compute and save summary stats
    stats = compute_summary_stats(results_jsonl)
    stats["dataset"] = cfg["dataset"]["repo_id"]
    stats["split"] = cfg["dataset"]["split"]
    stats["model"] = cfg["model"]["name"]
    stats["end_time"] = datetime.now().isoformat()
    save_summary(run_dir, stats)

    # Final summary
    print("\n" + "=" * 60)
    print("Batch Inference Complete")
    print("=" * 60)
    print(f"Total processed: {stats['completed']}")
    print(f"Total errors: {stats['errors']}")
    print(f"Total time: {stats['total_time_s']:.1f}s")
    print(f"Average time per item: {stats['avg_time_s']:.1f}s")
    print(f"Average turns per item: {stats['avg_turns']:.1f}")
    print(f"Average masks per item: {stats['avg_masks']:.1f}")
    print(f"Results saved to: {results_jsonl}")
    print(f"Summary saved to: {os.path.join(run_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
