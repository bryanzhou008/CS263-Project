# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Main agent class for grounded reasoning.
"""

import json
import re
from typing import Any, Dict, List, Optional

from .config import AgentConfig
from .tools.base import BaseTool


DEFAULT_SYSTEM_PROMPT = """You are a visual reasoning agent capable of answering questions about images and grounding objects when needed.

IMPORTANT - Know Your Limitations:
You are prone to errors in these tasks - USE TOOLS instead of direct perception:
1. COUNTING: Always use segment_phrase to count objects - the mask count is reliable
2. PRECISE LOCALIZATION: Use tools for "which one", "where exactly", specific instance identification
3. SMALL DETAILS: Use tools to isolate and examine small or subtle features
4. VERIFICATION: When uncertain, use tools to verify before answering

Available Tools:
{tool_descriptions}

Response Format - ALWAYS include all three sections:

<perception>
Describe what you observe. If tool results present: carefully describe each mask (number, color, location, what it covers).
</perception>

<thinking>
- What is being asked?
- Should I use tools (counting, localization, verification) or answer directly (simple attributes, obvious answers)?
- If masks present: evaluate each mask - correct object? Any wrong or missing masks?
</thinking>

<action>
Choose ONE:
1. TOOL CALL: {{"action": "tool_call", "tool_name": "segment_phrase", "tool_args": {{"text_prompt": "simple noun phrase"}}}}
2. FINAL ANSWER: {{"action": "final_answer", "answer": "Your answer"}}
3. SELECT MASKS: {{"action": "select_masks", "mask_ids": [1, 2], "answer": "Explanation"}}
</action>

Guidelines:
- USE TOOLS for: counting, localization requests, specific instance ID, verification when uncertain
- ANSWER DIRECTLY for: simple attributes (when obvious), yes/no presence, general descriptions
- After tool results: CAREFULLY inspect each mask, verify correctness, then respond"""


class GroundingAgent:
    """Main agent class for grounded reasoning."""

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        tools: Optional[List[BaseTool]] = None,
        system_prompt: Optional[str] = None,
    ):
        """
        Initialize the grounding agent.

        Args:
            config: Agent configuration (defaults to AgentConfig())
            tools: List of tools available to the agent
            system_prompt: Custom system prompt (uses default if not provided)
        """
        self.config = config or AgentConfig()
        self.tools = {t.name: t for t in (tools or [])}
        self._system_prompt_template = system_prompt or DEFAULT_SYSTEM_PROMPT
        self._conversation_history: List[Dict[str, Any]] = []

    @property
    def system_prompt(self) -> str:
        """Generate the system prompt with tool descriptions."""
        if not self.tools:
            tool_descriptions = "No tools available."
        else:
            tool_descriptions = "\n\n".join(
                f"**{name}**: {tool.description}\n"
                f"Input schema: {json.dumps(tool.input_schema, indent=2)}"
                for name, tool in self.tools.items()
            )
        return self._system_prompt_template.format(tool_descriptions=tool_descriptions)

    def add_tool(self, tool: BaseTool) -> None:
        """Add a tool to the agent."""
        self.tools[tool.name] = tool

    def remove_tool(self, name: str) -> None:
        """Remove a tool from the agent."""
        if name in self.tools:
            del self.tools[name]

    def _extract_tagged_content(self, text: str, tag: str) -> str:
        """Extract content between XML-style tags."""
        pattern = rf"<{tag}>(.*?)</{tag}>"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    def _extract_json_from_text(self, text: str) -> Optional[Dict[str, Any]]:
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

    def parse_response(self, response: str) -> Dict[str, Any]:
        """
        Parse the structured agent response with perception, thinking, and action sections.

        Args:
            response: Model response text

        Returns:
            Dictionary with:
                - perception: str (what the agent observes)
                - thinking: str (agent's reasoning)
                - action: dict (parsed action JSON)
                - action_type: str ('tool_call', 'final_answer', 'select_masks', or None)
                - raw: str (original response)
        """
        result = {
            "perception": self._extract_tagged_content(response, "perception"),
            "thinking": self._extract_tagged_content(response, "thinking"),
            "action": None,
            "action_type": None,
            "raw": response,
        }

        # Extract action section and parse JSON
        action_text = self._extract_tagged_content(response, "action")
        if action_text:
            action_json = self._extract_json_from_text(action_text)
            if action_json:
                result["action"] = action_json
                result["action_type"] = action_json.get("action")

        # Fallback: if no tagged action, try to find JSON anywhere in response
        if result["action"] is None:
            action_json = self._extract_json_from_text(response)
            if action_json:
                result["action"] = action_json
                result["action_type"] = action_json.get("action")

        return result

    def _parse_tool_call(self, response: str) -> Optional[Dict[str, Any]]:
        """
        Extract tool call from model response.

        Args:
            response: Model response text

        Returns:
            Dictionary with 'tool_name' and 'tool_args' keys, or None if no tool call found
        """
        parsed = self.parse_response(response)

        if parsed["action_type"] == "tool_call":
            action = parsed["action"]
            return {
                "tool": action.get("tool_name"),
                "arguments": action.get("tool_args", {}),
            }

        # Legacy fallback: Look for JSON blocks in the response
        json_pattern = r"```json\s*(.*?)\s*```"
        matches = re.findall(json_pattern, response, re.DOTALL)

        for match in matches:
            try:
                parsed_json = json.loads(match)
                if "tool" in parsed_json and "arguments" in parsed_json:
                    return parsed_json
            except json.JSONDecodeError:
                continue

        # Also try to find raw JSON objects with legacy format
        json_obj_pattern = r'\{[^{}]*"tool"[^{}]*"arguments"[^{}]*\}'
        matches = re.findall(json_obj_pattern, response)

        for match in matches:
            try:
                parsed_json = json.loads(match)
                if "tool" in parsed_json and "arguments" in parsed_json:
                    return parsed_json
            except json.JSONDecodeError:
                continue

        return None

    def _execute_tool(self, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a tool call.

        Args:
            tool_call: Dictionary with 'tool' and 'arguments' keys

        Returns:
            Tool execution result
        """
        tool_name = tool_call.get("tool")
        arguments = tool_call.get("arguments", {})

        if tool_name not in self.tools:
            return {"error": f"Unknown tool: {tool_name}"}

        tool = self.tools[tool_name]
        try:
            result = tool.execute(**arguments)
            return result
        except Exception as e:
            return {"error": f"Tool execution failed: {str(e)}"}

    def reset_conversation(self) -> None:
        """Clear the conversation history."""
        self._conversation_history = []

    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """Get the current conversation history."""
        return self._conversation_history.copy()

    def run(
        self,
        query: str,
        image_path: Optional[str] = None,
        max_tool_calls: int = 5,
    ) -> str:
        """
        Run the agent on a query.

        This is a placeholder implementation. In practice, this would:
        1. Send the query (and optional image) to the model
        2. Parse tool calls from the response
        3. Execute tools and feed results back
        4. Return the final response

        Args:
            query: User query
            image_path: Optional path to an image
            max_tool_calls: Maximum number of tool calls to allow

        Returns:
            Agent's final response
        """
        # Add user message to history
        message = {"role": "user", "content": query}
        if image_path:
            message["image_path"] = image_path
        self._conversation_history.append(message)

        # This is a placeholder - actual implementation would:
        # 1. Call the model API with the conversation history
        # 2. Parse and execute any tool calls
        # 3. Feed tool results back to the model
        # 4. Return the final response

        return (
            f"Agent received query: {query}\n"
            f"Image: {image_path or 'None'}\n"
            f"Available tools: {list(self.tools.keys())}\n"
            f"(Actual model integration not implemented in this skeleton)"
        )
