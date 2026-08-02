import json
import datetime
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from claude_app import tools


class ToolsTestCase(unittest.TestCase):
    def test_calculator_valid_expression(self):
        result = tools.calculator("2 + 3 * 4")
        self.assertEqual(json.loads(result), {"result": 14})

    def test_calculator_invalid_characters(self):
        result = tools.calculator("__import__('os').system('echo hi')")
        self.assertTrue(json.loads(result)["error"].startswith("Invalid characters"))

    def test_get_current_time_default_timezone(self):
        result = tools.get_current_time()
        data = json.loads(result)
        self.assertEqual(data["timezone"], "UTC")
        self.assertEqual(data["requested_timezone"], "UTC")
        # ensure isoformat parses
        datetime.datetime.fromisoformat(data["datetime"])

    def test_read_file(self):
        # create a temp file under system temp
        import tempfile
        p = tempfile.NamedTemporaryFile(delete=False)
        p.write(b"hello world")
        p.flush()
        p.close()

        result = tools.read_file(p.name)
        self.assertEqual(json.loads(result), {"content": "hello world", "path": str(p.name)})

    def test_read_file_not_found(self):
        result = tools.read_file("/tmp/does_not_exist.txt")
        data = json.loads(result)
        self.assertIn("error", data)
import json
import datetime
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from claude_app import tools


def test_calculator_valid_expression():
    result = tools.calculator("2 + 3 * 4")
    assert json.loads(result) == {"result": 14}


def test_calculator_invalid_characters():
    result = tools.calculator("__import__('os').system('echo hi')")
    assert json.loads(result)["error"].startswith("Invalid characters")


def test_get_current_time_default_timezone():
    result = tools.get_current_time()
    data = json.loads(result)
    assert data["timezone"] == "UTC"
    assert data["requested_timezone"] == "UTC"
    datetime.datetime.fromisoformat(data["datetime"])


def test_read_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("hello world", encoding="utf-8")

    result = tools.read_file(str(file_path))
    assert json.loads(result) == {"content": "hello world", "path": str(file_path)}


def test_read_file_not_found():
    result = tools.read_file("/tmp/does_not_exist.txt")
    data = json.loads(result)
    assert "error" in data
