import json
import os
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class LLMResponse:
    prompt: str
    response_text: str
    model: str
    timestamp: str
    run_id: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0


class ResponseStorage:
    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        os.makedirs(storage_path, exist_ok=True)
        self.baseline_file = os.path.join(storage_path, "baseline.json")
        self.history_file = os.path.join(storage_path, "history.json")

    def save_baseline(self, responses: list[LLMResponse]) -> None:
        data = [asdict(r) for r in responses]
        with open(self.baseline_file, "w") as f:
            json.dump(data, f, indent=2)

    def load_baseline(self) -> Optional[list[LLMResponse]]:
        if not os.path.exists(self.baseline_file):
            return None
        with open(self.baseline_file) as f:
            data = json.load(f)
        return [LLMResponse(**item) for item in data]

    def save_run(self, run_id: str, report: dict) -> None:
        history = self._load_raw_history()
        history.append(report)
        with open(self.history_file, "w") as f:
            json.dump(history, f, indent=2)

    def load_history(self) -> list[dict]:
        return self._load_raw_history()

    def _load_raw_history(self) -> list[dict]:
        if not os.path.exists(self.history_file):
            return []
        with open(self.history_file) as f:
            return json.load(f)

    def has_baseline(self) -> bool:
        return os.path.exists(self.baseline_file)
