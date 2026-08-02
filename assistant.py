"""Streaming Claude assistant with tool use, multi-turn conversation, and loop engineering."""

import json
import anthropic

try:
    from .tools import TOOL_SCHEMAS, TOOL_HANDLERS
except ImportError:
    # Allow running this module directly as a script from the claude_app folder.
    from tools import TOOL_SCHEMAS, TOOL_HANDLERS

MODEL = "claude-opus-5"
SYSTEM_PROMPT = (
    "You are a helpful AI assistant with access to a calculator, a clock, and a file reader. "
    "Use your tools whenever they would give a more accurate or useful answer. "
    "Apply loop engineering principles where appropriate to improve the assistant's task flow, iteration, and problem solving. "
    "Be concise but thorough."
)


class Assistant:
    def __init__(self):
        self.client = anthropic.Anthropic()
        self.history: list[dict] = []

    def _execute_tool(self, name: str, tool_input: dict) -> str:
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            return json.dumps({"error": f"Unknown tool: {name}"})
        return handler(**tool_input)

    def chat(self, user_message: str) -> str:
        self.history.append({"role": "user", "content": user_message})

        while True:
            full_text = ""
            tool_uses = []

            with self.client.messages.stream(
                model=MODEL,
                max_tokens=16000,
                thinking={"type": "adaptive"},
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=self.history,
            ) as stream:
                current_block_type = None

                for event in stream:
                    if event.type == "content_block_start":
                        current_block_type = event.content_block.type
                        if current_block_type == "thinking":
                            print("\n\033[2m[Thinking...]\033[0m", flush=True)
                        elif current_block_type == "text" and full_text == "":
                            print()  # newline before first text token

                    elif event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            print(event.delta.text, end="", flush=True)
                            full_text += event.delta.text

                response = stream.get_final_message()

            # Collect any tool_use blocks from the response
            for block in response.content:
                if block.type == "tool_use":
                    tool_uses.append(block)

            # Append the full assistant turn to history
            self.history.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                break

            # Execute tools and feed results back
            tool_results = []
            for tool_use in tool_uses:
                print(f"\n\033[33m[Tool: {tool_use.name}({json.dumps(tool_use.input)})]\033[0m", flush=True)
                result = self._execute_tool(tool_use.name, tool_use.input)
                print(f"\033[33m[Result: {result}]\033[0m", flush=True)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": result,
                })

            self.history.append({"role": "user", "content": tool_results})

        print()  # trailing newline
        return full_text

    def reset(self):
        self.history.clear()
        print("\n[Conversation history cleared]\n")
