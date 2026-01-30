# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Main agent class for grounded reasoning.
"""

import json
import re
from typing import Any, Dict, List, Optional

from .config import AgentConfig
from .tools.base import BaseTool


DEFAULT_SYSTEM_PROMPT = """You are a visual grounding agent that can analyze images and identify objects within them.

You have access to the following tools:

{tool_descriptions}

When you need to identify or segment objects in an image, use the appropriate tool.
Always explain your reasoning and describe what you observe in the image.

To use a tool, output a JSON block in the following format:
```json
{{"tool": "tool_name", "arguments": {{"arg1": "value1", "arg2": "value2"}}}}
```

After receiving tool results, analyze them and provide a clear response to the user."""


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

    def _parse_tool_call(self, response: str) -> Optional[Dict[str, Any]]:
        """
        Extract tool call from model response.

        Args:
            response: Model response text

        Returns:
            Dictionary with 'tool' and 'arguments' keys, or None if no tool call found
        """
        # Look for JSON blocks in the response
        json_pattern = r"```json\s*(.*?)\s*```"
        matches = re.findall(json_pattern, response, re.DOTALL)

        for match in matches:
            try:
                parsed = json.loads(match)
                if "tool" in parsed and "arguments" in parsed:
                    return parsed
            except json.JSONDecodeError:
                continue

        # Also try to find raw JSON objects
        json_obj_pattern = r'\{[^{}]*"tool"[^{}]*"arguments"[^{}]*\}'
        matches = re.findall(json_obj_pattern, response)

        for match in matches:
            try:
                parsed = json.loads(match)
                if "tool" in parsed and "arguments" in parsed:
                    return parsed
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
