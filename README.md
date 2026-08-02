# LLM Outcome Drift Calculator

A Python tool to detect and measure behavioural drift in LLM (Large Language Model) responses over time. It queries Claude with a fixed set of benchmark prompts, stores the responses as a baseline, and then compares future responses to that baseline using multiple similarity metrics.

---

## What is LLM Outcome Drift?

LLM providers silently update their models. A model that answered consistently last week may behave differently today — longer responses, different vocabulary, shifted tone, or changed reasoning. This project gives you a quantitative measure of how much a model's outputs have changed between two points in time.

Useful for:
- Detecting silent model updates by providers
- Regression testing prompts in production pipelines
- Monitoring consistency of LLM-powered features
- Auditing model behaviour over time

---

## Project Structure

```
llm_drift/
├── __init__.py          # Package exports
├── __main__.py          # Enables python -m llm_drift
├── config.py            # DriftConfig dataclass with all settings
├── storage.py           # JSON persistence for baselines and run history
├── metrics.py           # Drift metric calculations
├── drift_calculator.py  # Core logic — queries Claude, computes drift
├── reporter.py          # Rich terminal output (tables, panels, drift bars)
├── main.py              # Click CLI entry point
└── requirements.txt     # Python dependencies
```

---

## Installation

```bash
pip install -r llm_drift/requirements.txt
```

**Dependencies:**

| Package | Purpose |
|---|---|
| `anthropic` | Anthropic Python SDK for querying Claude |
| `scikit-learn` | TF-IDF vectorisation and cosine similarity |
| `scipy` | Kolmogorov–Smirnov distribution test |
| `numpy` | Numerical aggregation |
| `rich` | Colour-coded terminal output |
| `click` | CLI argument parsing |

Set your Anthropic API key before running:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## Usage

All commands are run from the project root (the directory containing the `llm_drift/` folder).

### 1. Capture a baseline

Queries every benchmark prompt and saves the responses as the reference point for future comparisons.

```bash
python -m llm_drift capture-baseline
```

With options:

```bash
python -m llm_drift capture-baseline \
  --model claude-opus-5 \
  --max-tokens 2048 \
  --storage llm_drift_data
```

Saves to: `llm_drift_data/baseline.json`

---

### 2. Measure drift

Queries all prompts again and compares the new responses to the baseline. Prints a full report to the terminal.

```bash
python -m llm_drift measure-drift
```

With options:

```bash
python -m llm_drift measure-drift \
  --model claude-opus-5 \
  --max-tokens 2048 \
  --storage llm_drift_data \
  --threshold 0.30
```

Saves each run to: `llm_drift_data/history.json`

Exit code `1` is returned when overall status is `DRIFTED` — useful for CI pipelines.

---

### 3. View history

Shows a summary table of all previous drift measurement runs.

```bash
python -m llm_drift history
```

---

## Drift Metrics

For each benchmark prompt, the following metrics are computed by comparing the baseline response to the new response:

| Metric | Method | Weight |
|---|---|---|
| Semantic similarity | TF-IDF cosine similarity | 50% |
| Lexical similarity | Jaccard word-set overlap | 30% |
| Length similarity | Word-count proximity (normalised) | 20% |

**Drift score** = `1 − weighted_similarity`. A score of `0.0` means identical; `1.0` means completely different.

In addition, a **Kolmogorov–Smirnov test** is run over the distribution of response lengths (word counts) across all prompts to detect population-level shifts.

---

## Drift Status Levels

| Status | Condition |
|---|---|
| `STABLE` | Mean drift score ≤ 50% of threshold |
| `WARNING` | Mean drift score between 50% and 100% of threshold |
| `DRIFTED` | Mean drift score exceeds threshold |

Default threshold: **0.30** (30%). Configurable via `--threshold`.

---

## Sample Report Output

```
╭─── LLM Drift Report — STABLE ───────────────────────────────────╮
│ Run ID:   a3f21c88                                               │
│ Model:    claude-opus-5                                          │
│ Time:     2026-08-02T12:34:56+00:00                              │
│ Baseline: 2026-08-01T09:00:00+00:00                              │
╰──────────────────────────────────────────────────────────────────╯

╭─── Per-Prompt Drift Metrics ─────────────────────────────────────╮
│  #  Prompt                      Semantic  Lexical  Length  Drift │
│  1  Explain machine learning…    0.88      0.71     0.95   ██░░  │
│  2  Key principles of design…    0.91      0.74     0.97   █░░░  │
│  …                                                               │
╰──────────────────────────────────────────────────────────────────╯

╭─── Aggregate Summary ────────────────────────────────────────────╮
│ Mean drift score   : 0.1120                                      │
│ Max drift score    : 0.1850                                      │
│ Drifted prompts    : 0 / 7                                       │
│ KS statistic       : 0.1429                                      │
│ KS p-value         : 0.9802                                      │
│ Length distribution: STABLE                                       │
│ Overall status     : STABLE                                      │
╰──────────────────────────────────────────────────────────────────╯
```

---

## Configuration

All settings live in `DriftConfig` (`config.py`) and can be overridden via CLI flags or by instantiating the class directly in Python.

| Setting | Default | Description |
|---|---|---|
| `model` | `claude-opus-5` | Claude model ID to query |
| `max_tokens` | `2048` | Maximum output tokens per response |
| `drift_threshold` | `0.30` | Drift score that triggers a DRIFTED status |
| `semantic_weight` | `0.50` | Weight of semantic similarity in overall score |
| `lexical_weight` | `0.30` | Weight of lexical (word-set) similarity |
| `length_weight` | `0.20` | Weight of length similarity |
| `storage_path` | `llm_drift_data` | Directory for baseline and history JSON files |
| `benchmark_prompts` | 7 built-in prompts | List of prompts used for drift testing |

---

## Using as a Python Library

```python
from llm_drift import DriftConfig, DriftCalculator
from llm_drift.reporter import print_drift_report

config = DriftConfig(
    model="claude-opus-5",
    drift_threshold=0.25,
    benchmark_prompts=[
        "Explain quantum entanglement.",
        "What is the CAP theorem?",
    ],
)

calc = DriftCalculator(config)

# First time: capture baseline
calc.capture_baseline()

# Later: measure drift
report = calc.measure_drift()
print_drift_report(report)

# Access metrics directly
for m in report["per_prompt_metrics"]:
    print(m["prompt"], "→ drift:", m["drift_score"])
```

---

## Storage Format

**`llm_drift_data/baseline.json`** — array of response objects:

```json
[
  {
    "prompt": "Explain machine learning in simple terms.",
    "response_text": "...",
    "model": "claude-opus-5",
    "timestamp": "2026-08-01T09:00:00+00:00",
    "run_id": "baseline-a1b2c3d4",
    "prompt_tokens": 12,
    "output_tokens": 184
  }
]
```

**`llm_drift_data/history.json`** — array of run reports, each containing `per_prompt_metrics`, `distribution_drift`, and `aggregate` keys.

---

## CI Integration

Because `measure-drift` exits with code `1` on a `DRIFTED` result, it can be dropped into any CI pipeline:

```yaml
# GitHub Actions example
- name: Check LLM drift
  run: python -m llm_drift measure-drift --threshold 0.25
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

---

## Model

This project defaults to **`claude-opus-5`** — Anthropic's flagship model ($5 / $25 per million input/output tokens). To use a cheaper model for frequent monitoring runs, pass `--model claude-haiku-4-5` or `--model claude-sonnet-5`.
