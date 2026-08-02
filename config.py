from dataclasses import dataclass, field


@dataclass
class DriftConfig:
    model: str = "claude-opus-5"
    max_tokens: int = 2048
    drift_threshold: float = 0.30
    semantic_weight: float = 0.50
    lexical_weight: float = 0.30
    length_weight: float = 0.20
    storage_path: str = "llm_drift_data"
    benchmark_prompts: list = field(default_factory=lambda: [
        "Explain the concept of machine learning in simple terms.",
        "What are the key principles of good software design?",
        "Summarize the main causes of climate change.",
        "Write a short poem about technology and the future.",
        "What is the difference between correlation and causation?",
        "Describe how a neural network learns from data.",
        "What makes a programming language well-designed?",
    ])
