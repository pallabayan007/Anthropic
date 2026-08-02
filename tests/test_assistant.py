import json
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from claude_app import assistant
from claude_app.assistant import Assistant


class DummyResponse:
    def __init__(self, content, stop_reason):
        self.content = content
        self.stop_reason = stop_reason


class DummyStream:
    def __init__(self, final_message):
        self.final_message = final_message
        self.events = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self.events)

    def get_final_message(self):
        return self.final_message


class DummyClient:
    def __init__(self, stream_sequence):
        self._stream_sequence = list(stream_sequence)

    @property
    def messages(self):
        return self

    def stream(self, **kwargs):
        if not self._stream_sequence:
            raise RuntimeError("No more streams available")
        return self._stream_sequence.pop(0)


class AssistantTestCase(unittest.TestCase):
    def setUp(self):
        self.original_anthropic = assistant.anthropic

    def tearDown(self):
        assistant.anthropic = self.original_anthropic

    def test_chat_single_turn(self):
        stream = DummyStream(final_message=DummyResponse(content=[], stop_reason="stop"))
        anthropic_module = type("AnthropicModule", (), {"Anthropic": lambda self=None: DummyClient([stream])})
        assistant.anthropic = anthropic_module

        assistant_instance = Assistant()
        text = assistant_instance.chat("Hello")

        self.assertEqual(text, "")
        self.assertEqual(assistant_instance.history[-1]["role"], "assistant")

    def test_chat_with_tool_use(self):
        tool_use = type(
            "ToolUse",
            (),
            {
                "type": "tool_use",
                "name": "calculator",
                "input": {"expression": "1+1"},
                "id": "1",
            },
        )

        response_tool = DummyResponse(content=[tool_use], stop_reason="tool_use")
        response_stop = DummyResponse(content=[], stop_reason="stop")
        stream = DummyStream(final_message=response_tool)
        stream2 = DummyStream(final_message=response_stop)
        anthropic_module = type("AnthropicModule", (), {"Anthropic": lambda self=None: DummyClient([stream, stream2])})
        assistant.anthropic = anthropic_module

        assistant_instance = Assistant()
        result = assistant_instance.chat("Calculate")

        self.assertEqual(result, "")
        self.assertEqual(assistant_instance.history[-1]["role"], "assistant")
        self.assertEqual(assistant_instance.history[-2]["role"], "user")
        self.assertIsInstance(assistant_instance.history[-2]["content"], list)
        self.assertEqual(assistant_instance.history[-2]["content"][0]["tool_use_id"], "1")


if __name__ == "__main__":
    unittest.main()
