"""
Claude API App — interactive streaming assistant with tool use.

Usage:
    python main.py

Commands inside the session:
    /reset    — clear conversation history
    /quit     — exit
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from claude_app.assistant import Assistant


def main():
    print("Claude API App")
    print("Model : claude-opus-5  |  Streaming + Tools + Adaptive Thinking")
    print("Commands: /reset  /quit")
    print("-" * 60)

    assistant = Assistant()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            print("Goodbye.")
            break

        if user_input == "/reset":
            assistant.reset()
            continue

        print("\nAssistant:", end="", flush=True)
        try:
            assistant.chat(user_input)
        except Exception as exc:
            print(f"\n[Error] {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
