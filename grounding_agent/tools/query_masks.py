# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Query Each Mask tool for iterative mask questioning.
"""

import base64
import io
import os
import re
from typing import Any, Dict, List, Optional

from openai import OpenAI

from .base import BaseTool
from ..viz import visualize


# Load the prompt from external file
_PROMPT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "system_prompt_iterative_check.txt"
)


def _load_query_prompt() -> str:
    """Load the query prompt from the external file."""
    with open(_PROMPT_PATH, "r") as f:
        return f.read().strip()


def _pil_to_base64(pil_image) -> str:
    """Convert PIL image to base64 string."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def _extract_answer(response_text: str, answer_format: str) -> str:
    """
    Extract the answer from VLM response.

    Args:
        response_text: Raw text response from VLM
        answer_format: "yes_no" or "free_form"

    Returns:
        Extracted and normalized answer
    """
    # Try to extract from <answer>...</answer> tags
    match = re.search(r"<answer>(.*?)</answer>", response_text, re.IGNORECASE | re.DOTALL)
    if match:
        answer = match.group(1).strip()
    else:
        # Fallback: search for YES/NO in the response for yes_no format
        if answer_format == "yes_no":
            text_upper = response_text.upper()
            # Look for standalone YES or NO
            if re.search(r"\bYES\b", text_upper):
                answer = "YES"
            elif re.search(r"\bNO\b", text_upper):
                answer = "NO"
            else:
                answer = response_text.strip()
        else:
            # For free_form, return the last line as a fallback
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


class QueryEachMaskTool(BaseTool):
    """
    Tool to iterate over masks and ask a question about each one.

    This enables attribute-based counting by segmenting the base class first,
    then querying each mask individually with a yes/no or free-form question.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        openai_api_key: Optional[str] = None,
        openai_base_url: Optional[str] = None,
        vlm_endpoint: Optional[str] = None,
        timeout: int = 60,
        max_tokens: int = 512,
    ):
        """
        Initialize the QueryEachMask tool.

        Args:
            model_name: Name of the VLM model to use
            openai_api_key: Optional OpenAI API key (defaults to OPENAI_API_KEY env)
            openai_base_url: Optional OpenAI base URL override
            vlm_endpoint: Legacy VLM endpoint (used to derive base URL if provided)
            timeout: Request timeout in seconds per mask query
            max_tokens: Maximum tokens for VLM response
        """
        self.model_name = model_name
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._query_prompt = _load_query_prompt()
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if openai_base_url is None and vlm_endpoint:
            openai_base_url = vlm_endpoint.replace("/chat/completions", "").rstrip("/")
        self.openai_base_url = openai_base_url

    @property
    def name(self) -> str:
        return "query_each_mask"

    @property
    def description(self) -> str:
        return (
            "Iterates over masks from segment_phrase and asks a question about each one. "
            "Useful for attribute-based counting (e.g., 'How many people are looking right?') "
            "by first segmenting the base class, then querying each mask individually."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "masks_result": {
                    "type": "object",
                    "description": "Output from segment_phrase containing pred_masks, pred_boxes, and original_image_path",
                },
                "question": {
                    "type": "string",
                    "description": "Question to ask about each mask (e.g., 'Is this person looking right?')",
                },
                "answer_format": {
                    "type": "string",
                    "enum": ["yes_no", "free_form"],
                    "description": "Expected answer format: 'yes_no' for binary questions, 'free_form' for open-ended",
                    "default": "yes_no",
                },
            },
            "required": ["masks_result", "question"],
        }

    def _query_single_mask(
        self,
        masks_result: Dict[str, Any],
        mask_index: int,
        question: str,
    ) -> Dict[str, Any]:
        """
        Query the VLM about a single mask.

        Args:
            masks_result: Full segmentation result from segment_phrase
            mask_index: Index of the mask to query
            question: Question to ask about this mask

        Returns:
            Dict with mask_index, answer, and raw_response
        """
        try:
            # Get visualization images for this specific mask
            # zoom_mask_alpha=0 gives outline-only for the zoomed view
            single_mask_img, zoomed_img = visualize(
                masks_result,
                zoom_in_index=mask_index,
                mask_alpha=0.15,
                zoom_mask_alpha=0,  # Outline only, preserves original colors
            )

            # Convert images to base64
            single_mask_b64 = _pil_to_base64(single_mask_img)
            zoomed_b64 = _pil_to_base64(zoomed_img)

            # Build the VLM request
            messages = [
                {"role": "system", "content": self._query_prompt},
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

            client_kwargs: Dict[str, Any] = {}
            if self.openai_api_key:
                client_kwargs["api_key"] = self.openai_api_key
            if self.openai_base_url:
                client_kwargs["base_url"] = self.openai_base_url
            client = OpenAI(**client_kwargs)

            resp = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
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

    def execute(
        self,
        masks_result: Dict[str, Any],
        question: str,
        answer_format: str = "yes_no",
    ) -> Dict[str, Any]:
        """
        Execute the query on each mask.

        Args:
            masks_result: Output from segment_phrase (contains pred_masks, pred_boxes, original_image_path)
            question: Question to ask about each mask (e.g., "Is this person looking right?")
            answer_format: "yes_no" (default) or "free_form"

        Returns:
            Dictionary containing:
                - total_masks: Total number of masks queried
                - summary: Aggregated results (for yes_no: yes_count, no_count, yes_mask_indices)
                - per_mask_results: List of individual mask results
        """
        # Validate input
        if "pred_masks" not in masks_result:
            return {
                "error": "masks_result must contain 'pred_masks' from segment_phrase",
                "total_masks": 0,
                "summary": {},
                "per_mask_results": [],
            }

        num_masks = len(masks_result.get("pred_masks", []))
        if num_masks == 0:
            return {
                "total_masks": 0,
                "summary": {"yes_count": 0, "no_count": 0, "yes_mask_indices": []},
                "per_mask_results": [],
            }

        # Query each mask sequentially
        per_mask_results: List[Dict[str, Any]] = []
        yes_count = 0
        no_count = 0
        yes_mask_indices: List[int] = []
        other_answers: List[Dict[str, Any]] = []

        for i in range(num_masks):
            result = self._query_single_mask(masks_result, i, question)

            if result["success"]:
                answer = _extract_answer(result["raw_response"], answer_format)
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
            # For free_form, just list all answers
            summary = {
                "answers": [r["answer"] for r in per_mask_results],
            }

        return {
            "total_masks": num_masks,
            "summary": summary,
            "per_mask_results": per_mask_results,
        }
