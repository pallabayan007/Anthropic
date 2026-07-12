"""
Minimal multi-agent loop engineering example for Claude.

This script shows a pattern where several simple agents (roles) exchange messages
in a loop, iteratively refining a shared state/plan. Replace the `call_claude`
stub with your preferred Claude client call (and set API key/environment vars).

Note: This is an example skeleton for local testing and integration.
"""
import asyncio
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class Message:
    role: str
    content: str


class ClaudeAgent:
    def __init__(self, name: str, system_prompt: str):
        self.name = name
        self.system_prompt = system_prompt

    async def respond(self, conversation: List[Message]) -> Message:
        """Call Claude (or a stub) and return a Message from this agent.

        Replace the body of `call_claude` with real API calls.
        """
        prompt = self._build_prompt(conversation)
        reply_text = await call_claude(prompt)
        return Message(role=self.name, content=reply_text)

    def _build_prompt(self, conversation: List[Message]) -> str:
        parts = [f"System: {self.system_prompt}", "Conversation:"]
        for m in conversation:
            parts.append(f"{m.role}: {m.content}")
        parts.append(f"{self.name}, respond concisely and helpfully:")
        return "\n".join(parts)


async def call_claude(prompt: str) -> str:
    """Stub for contacting Claude. Replace with actual client call.

    Example pseudocode for an async HTTP client:

        async with aiohttp.ClientSession() as s:
            resp = await s.post(URL, json={...}, headers={...})
            data = await resp.json()
            return data['content']

    For now this returns a deterministic echo to allow local runs.
    """
    await asyncio.sleep(0.1)
    # Simple deterministic behavior for demonstration
    return f"(simulated Claude reply) saw prompt length {len(prompt)}"


class LoopEngine:
    def __init__(self, agents: List[ClaudeAgent], max_iterations: int = 5):
        self.agents = agents
        self.max_iterations = max_iterations
        self.conversation: List[Message] = []

    async def run(self) -> List[Message]:
        # initial system messages
        for a in self.agents:
            self.conversation.append(Message(role=a.name, content=f"(system) {a.system_prompt}"))

        for i in range(self.max_iterations):
            for agent in self.agents:
                reply = await agent.respond(self.conversation)
                self.conversation.append(reply)
            # simple convergence check: if last round produced identical messages, break
            if self._converged():
                break
        return self.conversation

    def _converged(self) -> bool:
        # naive: if last N messages by different agents are short and repeating
        if len(self.conversation) < len(self.agents) * 2:
            return False
        last_round = self.conversation[-len(self.agents):]
        prev_round = self.conversation[-len(self.agents)*2:-len(self.agents)]
        return all(l.content == p.content for l, p in zip(last_round, prev_round))


async def main():
    # Define roles/agents
    planner = ClaudeAgent("Planner", "Create a short plan with steps for the given goal.")
    critic = ClaudeAgent("Critic", "Review the plan, point out problems, and suggest fixes.")
    implementer = ClaudeAgent("Implementer", "Turn the plan into concrete actions or code snippets.")

    engine = LoopEngine([planner, critic, implementer], max_iterations=6)

    final_conversation = await engine.run()

    print("Final conversation:")
    for m in final_conversation:
        print(f"[{m.role}] {m.content}\n")


if __name__ == "__main__":
    asyncio.run(main())
