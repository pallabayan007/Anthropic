"""
Loop Engineering with Multiple Claude Agents
=============================================
A multi-agent system where agents iteratively refine outputs
through feedback loops until a quality threshold is met.

Architecture:
  Generator Agent  →  produces initial output
  Critic Agent     →  evaluates and scores the output
  Refiner Agent    →  improves the output based on critique
  Judge Agent      →  decides whether to continue or stop the loop

Install:
  pip install anthropic
"""

import anthropic
import json
import os
import time
from dataclasses import dataclass, field
from typing import Optional

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

MODEL = "claude-sonnet-4-6"
MAX_ITERATIONS = 5          # Hard cap on loop iterations
QUALITY_THRESHOLD = 8       # Score out of 10; loop stops when reached
INTER_CALL_DELAY = 0.5      # Seconds between API calls (rate-limit courtesy)

# Resolve API key explicitly and construct client
# API_KEY = os.environ.get("ANTHROPIC_API_KEY")

API_KEY = ""
if not API_KEY:
    raise RuntimeError(
        "Anthropic API key not found. Set the ANTHROPIC_API_KEY environment variable,\n"
        "for example: export ANTHROPIC_API_KEY=your_key_here"
    )

# Use explicit client construction to avoid ambiguous auth resolution errors
client = anthropic.Client(api_key=API_KEY)


# ──────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────

@dataclass
class AgentState:
    """Shared state passed between agents each iteration."""
    task: str
    current_output: str = ""
    critique: str = ""
    score: int = 0
    iteration: int = 0
    history: list[dict] = field(default_factory=list)
    should_continue: bool = True
    stop_reason: str = ""


# ──────────────────────────────────────────────
# Helper
# ──────────────────────────────────────────────

def call_claude(system_prompt: str, user_message: str, label: str) -> str:
    """Single Claude API call with simple error handling."""
    print(f"  [{label}] calling API…")
    time.sleep(INTER_CALL_DELAY)
    response = client.messages.create(
        model=MODEL,
        max_tokens=1500,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text.strip()


# ──────────────────────────────────────────────
# Agent 1 — Generator
# ──────────────────────────────────────────────

def generator_agent(state: AgentState) -> AgentState:
    """Produces the initial output for the given task."""
    system = (
        "You are a skilled content creator. "
        "Produce a clear, well-structured, and high-quality response to the task. "
        "Focus on accuracy, completeness, and readability."
    )

    if state.iteration == 0:
        user_msg = f"Task: {state.task}"
    else:
        user_msg = (
            f"Task: {state.task}\n\n"
            f"Previous output:\n{state.current_output}\n\n"
            f"Feedback received:\n{state.critique}\n\n"
            "Improve the output significantly based on this feedback."
        )

    state.current_output = call_claude(system, user_msg, "Generator")
    return state


# ──────────────────────────────────────────────
# Agent 2 — Critic
# ──────────────────────────────────────────────

def critic_agent(state: AgentState) -> AgentState:
    """Evaluates the current output and provides structured feedback."""
    system = (
        "You are a rigorous quality evaluator. "
        "Analyse the provided output against the original task and return ONLY valid JSON "
        "with exactly these keys:\n"
        '  "score": integer 1-10,\n'
        '  "strengths": [list of strings],\n'
        '  "weaknesses": [list of strings],\n'
        '  "specific_improvements": [list of actionable strings]\n'
        "Be honest and critical. Reserve 9-10 for truly exceptional work."
    )

    user_msg = (
        f"Original task: {state.task}\n\n"
        f"Output to evaluate:\n{state.current_output}"
    )

    raw = call_claude(system, user_msg, "Critic")

    # Parse JSON, fall back gracefully
    try:
        # Strip markdown fences if present
        clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(clean)
        state.score = int(data.get("score", 5))
        strengths = "\n".join(f"  • {s}" for s in data.get("strengths", []))
        weaknesses = "\n".join(f"  • {w}" for w in data.get("weaknesses", []))
        improvements = "\n".join(f"  • {i}" for i in data.get("specific_improvements", []))
        state.critique = (
            f"Score: {state.score}/10\n\n"
            f"Strengths:\n{strengths}\n\n"
            f"Weaknesses:\n{weaknesses}\n\n"
            f"Improvements needed:\n{improvements}"
        )
    except (json.JSONDecodeError, ValueError):
        # If JSON parsing fails, use raw text and assign a mid score
        state.score = 5
        state.critique = raw

    return state


# ──────────────────────────────────────────────
# Agent 3 — Refiner
# ──────────────────────────────────────────────

def refiner_agent(state: AgentState) -> AgentState:
    """Produces a refined version by incorporating critic feedback."""
    system = (
        "You are an expert editor and refiner. "
        "Given an original piece of work and detailed critique, produce a substantially "
        "improved version. Address every weakness and implement every suggested improvement. "
        "Preserve and build on the existing strengths."
    )

    user_msg = (
        f"Original task: {state.task}\n\n"
        f"Current output:\n{state.current_output}\n\n"
        f"Critic's feedback:\n{state.critique}\n\n"
        "Produce a significantly improved version now."
    )

    state.current_output = call_claude(system, user_msg, "Refiner")
    return state


# ──────────────────────────────────────────────
# Agent 4 — Judge
# ──────────────────────────────────────────────

def judge_agent(state: AgentState) -> AgentState:
    """Decides whether to continue refining or accept the current output."""
    system = (
        "You are a decisive quality judge. "
        "Based on the current score, iteration count, and improvement trend, "
        "decide whether further refinement will yield meaningful gains. "
        "Return ONLY valid JSON with:\n"
        '  "continue": boolean,\n'
        '  "reason": string\n'
    )

    trend = ""
    if len(state.history) >= 2:
        prev_score = state.history[-2]["score"]
        improvement = state.score - prev_score
        trend = f"Score improved by {improvement} points since the last iteration."

    user_msg = (
        f"Task: {state.task}\n"
        f"Current score: {state.score}/10\n"
        f"Iteration: {state.iteration}/{MAX_ITERATIONS}\n"
        f"Quality threshold: {QUALITY_THRESHOLD}/10\n"
        f"{trend}\n\n"
        "Should we continue refining?"
    )

    raw = call_claude(system, user_msg, "Judge")

    try:
        clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(clean)
        state.should_continue = bool(data.get("continue", True))
        state.stop_reason = data.get("reason", "")
    except (json.JSONDecodeError, ValueError):
        # Default: keep going if below threshold
        state.should_continue = state.score < QUALITY_THRESHOLD
        state.stop_reason = "Judge response parse error; defaulting to score-based decision."

    return state


# ──────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────

def run_loop_engineering(task: str) -> dict:
    """
    Main loop-engineering orchestrator.

    Flow each iteration:
      Generator → Critic → (check threshold) → Refiner → Judge → repeat
    """
    print("\n" + "═" * 60)
    print("  LOOP ENGINEERING — Multi-Agent Refinement System")
    print("═" * 60)
    print(f"  Task : {task[:80]}{'…' if len(task) > 80 else ''}")
    print(f"  Goal : score ≥ {QUALITY_THRESHOLD}/10  |  max {MAX_ITERATIONS} iterations")
    print("═" * 60 + "\n")

    state = AgentState(task=task)

    for iteration in range(1, MAX_ITERATIONS + 1):
        state.iteration = iteration
        print(f"┌─ Iteration {iteration}/{MAX_ITERATIONS} " + "─" * 40)

        # Step 1 — Generate (or re-generate with feedback)
        state = generator_agent(state)
        print(f"│  Generator  → output produced ({len(state.current_output)} chars)")

        # Step 2 — Critique
        state = critic_agent(state)
        print(f"│  Critic     → score {state.score}/10")

        # Log this iteration
        state.history.append({
            "iteration": iteration,
            "score": state.score,
            "output_preview": state.current_output[:200],
            "critique_preview": state.critique[:200],
        })

        # Step 3 — Check hard threshold
        if state.score >= QUALITY_THRESHOLD:
            state.should_continue = False
            state.stop_reason = f"Quality threshold ({QUALITY_THRESHOLD}/10) reached."
            print(f"│  ✓ Threshold reached — stopping loop")
            print(f"└{'─' * 50}\n")
            break

        if iteration == MAX_ITERATIONS:
            state.should_continue = False
            state.stop_reason = "Maximum iterations reached."
            print(f"│  ✗ Max iterations reached — stopping loop")
            print(f"└{'─' * 50}\n")
            break

        # Step 4 — Refine
        state = refiner_agent(state)
        print(f"│  Refiner    → output improved ({len(state.current_output)} chars)")

        # Step 5 — Judge decides whether to continue
        state = judge_agent(state)
        print(f"│  Judge      → continue={state.should_continue} | {state.stop_reason[:60]}")
        print(f"└{'─' * 50}\n")

        if not state.should_continue:
            break

    # ── Final summary ──────────────────────────────────────
    print("═" * 60)
    print("  FINAL RESULT")
    print("═" * 60)
    print(f"  Iterations run : {state.iteration}")
    print(f"  Final score    : {state.score}/10")
    print(f"  Stop reason    : {state.stop_reason}")
    print("─" * 60)
    print("  Score progression:")
    for h in state.history:
        bar = "█" * h["score"] + "░" * (10 - h["score"])
        print(f"    Iter {h['iteration']}: [{bar}] {h['score']}/10")
    print("═" * 60)
    print("\n  FINAL OUTPUT:\n")
    print(state.current_output)

    return {
        "task": task,
        "final_output": state.current_output,
        "final_score": state.score,
        "iterations": state.iteration,
        "stop_reason": state.stop_reason,
        "history": state.history,
    }


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    # Example task — change this to anything you like
    TASK = (
        "Write a concise technical explanation of how transformer attention "
        "mechanisms work, suitable for a software engineer with no ML background. "
        "Include a simple analogy and mention the computational complexity."
    )

    result = run_loop_engineering(TASK)

    # Optionally save the result
    with open("loop_result.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\n  Full result saved to loop_result.json")