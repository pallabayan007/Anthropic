"""Tool definitions for the Claude assistant."""

import json
import math
import datetime
from pathlib import Path


def calculator(expression: str) -> str:
    """Evaluate a safe mathematical expression."""
    allowed = set("0123456789+-*/().%^ eE")
    if not all(c in allowed for c in expression):
        return json.dumps({"error": "Invalid characters in expression"})
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math, "sqrt": math.sqrt, "pi": math.pi})
        return json.dumps({"result": result})
    except Exception as e:
        return json.dumps({"error": str(e)})


def get_current_time(timezone: str = "UTC") -> str:
    """Return the current date and time."""
    now = datetime.datetime.now(datetime.timezone.utc)
    return json.dumps({"datetime": now.isoformat(), "timezone": "UTC", "requested_timezone": timezone})


def read_file(path: str) -> str:
    """Read content from a local file."""
    try:
        p = Path(path).expanduser()
        if not p.exists():
            return json.dumps({"error": f"File not found: {path}"})
        if p.stat().st_size > 100_000:
            return json.dumps({"error": "File too large (max 100 KB)"})
        return json.dumps({"content": p.read_text(encoding="utf-8"), "path": str(p)})
    except Exception as e:
        return json.dumps({"error": str(e)})


TOOL_SCHEMAS = [
    {
        "name": "calculator",
        "description": "Evaluate a mathematical expression. Supports +, -, *, /, **, %, sqrt(), pi, and standard math operations.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate, e.g. '2 ** 10' or 'sqrt(144)'",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_current_time",
        "description": "Get the current date and time in UTC.",
        "input_schema": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "The timezone name (informational only; result is always UTC).",
                    "default": "UTC",
                }
            },
            "required": [],
        },
    },
    {
        "name": "read_file",
        "description": "Read the content of a local file by its path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or home-relative path to the file (e.g. '~/notes.txt').",
                }
            },
            "required": ["path"],
        },
    },
]

TOOL_HANDLERS = {
    "calculator": calculator,
    "get_current_time": get_current_time,
    "read_file": read_file,
}
