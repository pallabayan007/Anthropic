"""Lightweight LLM output evaluation utilities.

Provides simple heuristic-based evaluations for:
- groundedness: whether the response cites or uses tool/retrieval outputs
- correctness: simple consistency checks (calculator matches, numeric agreement)
- relevance: overlap between user prompt and response
- retrieval_relevance: overlap between retrieval documents and response

These are intentionally simple and deterministic heuristics suitable for unit
testing and as a baseline for integration into the assistant loop.
"""
from typing import List, Dict, Optional
import re


def _token_set(text: str) -> set:
    tokens = re.findall(r"\w+", text.lower())
    return set(tokens)


def evaluate_groundedness(response: str, tool_results: Optional[List[str]] = None, retrievals: Optional[List[str]] = None) -> Dict:
    """Return a score 0..1 and explanation measuring how grounded the response is.

    Heuristics:
    - If any tool result text appears verbatim in the response -> high score.
    - If the response contains citation words ("according to", "source") -> boost.
    - If retrievals have high overlap with response -> boost.
    """
    score = 0.0
    reasons = []

    if tool_results:
        for tr in tool_results:
            if not tr:
                continue
            if tr.strip() in response:
                score = max(score, 0.9)
                reasons.append("response contains verbatim tool result")
                break
        else:
            # try numeric match: if tool result contains a numeric value present in response
            for tr in tool_results:
                mnum = re.search(r"([0-9]+(?:\.[0-9]+)?)", tr)
                if mnum and re.search(re.escape(mnum.group(1)), response):
                    score = max(score, 0.9)
                    reasons.append("response contains numeric value from tool result")
                    break

    citation_words = ["according to", "source", "as reported", "according"]
    if any(w in response.lower() for w in citation_words):
        score = max(score, 0.6)
        reasons.append("response contains citation-like wording")

    if retrievals:
        resp_tokens = _token_set(response)
        max_overlap = 0
        for doc in retrievals:
            overlap = len(resp_tokens & _token_set(doc))
            max_overlap = max(max_overlap, overlap)
        if max_overlap > 10:
            score = max(score, 0.8)
            reasons.append("substantial overlap with retrieved document")

    if score == 0.0:
        reasons.append("no explicit grounding signals found")

    return {"score": round(score, 2), "explanation": "; ".join(reasons)}


def evaluate_correctness(response: str, tool_results: Optional[List[Dict]] = None) -> Dict:
    """Return a correctness score and explanation.

    Heuristics:
    - If a calculator tool result is provided, try to find a numeric expression or result
      in the response and compare equality.
    - Otherwise return an 'unknown' low-confidence score.
    """
    # tool_results expected as list of dicts with keys like {"name":"calculator","content":"{...}"}
    score = 0.0
    reasons = []

    if tool_results:
        for tr in tool_results:
            name = tr.get("name") if isinstance(tr, dict) else None
            content = tr.get("content") if isinstance(tr, dict) else (tr if isinstance(tr, str) else None)
            if not content:
                continue
            # detect calculator results in JSON-like strings
            m = re.search(r"\"result\"\s*:\s*([0-9.+\-eE]+)", content)
            if m:
                try:
                    calc_value = float(m.group(1))
                except Exception:
                    continue
                # find a number in the response and compare
                m2 = re.search(r"([0-9]+(?:\.[0-9]+)?)", response)
                if m2:
                    try:
                        resp_value = float(m2.group(1))
                        if abs(resp_value - calc_value) < 1e-9:
                            score = max(score, 1.0)
                            reasons.append("numeric answer matches calculator result")
                        else:
                            score = max(score, 0.0)
                            reasons.append("numeric answer differs from calculator result")
                    except Exception:
                        reasons.append("failed parsing numeric response")
                else:
                    reasons.append("no numeric answer found in response to compare")

    if not reasons:
        reasons.append("insufficient evidence to assess correctness")
        score = 0.2

    return {"score": round(score, 2), "explanation": "; ".join(reasons)}


def evaluate_relevance(response: str, prompt: str) -> Dict:
    """Score relevance between the prompt and the response using token overlap (Jaccard-like)."""
    p_tokens = _token_set(prompt)
    r_tokens = _token_set(response)
    if not p_tokens:
        return {"score": 0.0, "explanation": "empty prompt"}
    inter = p_tokens & r_tokens
    union = p_tokens | r_tokens
    score = len(inter) / len(union) if union else 0.0
    return {"score": round(score, 2), "explanation": f"{len(inter)} tokens overlap"}


def evaluate_retrieval_relevance(response: str, retrievals: Optional[List[str]] = None) -> Dict:
    """Return the best overlap score between response and any retrieval document."""
    if not retrievals:
        return {"score": 0.0, "explanation": "no retrievals provided"}
    r_tokens = _token_set(response)
    best = 0.0
    best_doc = None
    for doc in retrievals:
        d_tokens = _token_set(doc)
        inter = len(r_tokens & d_tokens)
        union = len(r_tokens | d_tokens) if (r_tokens | d_tokens) else 1
        s = inter / union
        if s > best:
            best = s
            best_doc = doc
    return {"score": round(best, 2), "explanation": f"best match length {len(_token_set(best_doc)) if best_doc else 0}"}


def evaluate_response(response: str, prompt: str, tool_results: Optional[List[Dict]] = None, retrievals: Optional[List[str]] = None) -> Dict:
    """Run all evaluations and return a combined report."""
    g = evaluate_groundedness(response, [tr.get("content") if isinstance(tr, dict) else str(tr) for tr in (tool_results or [])], retrievals)
    c = evaluate_correctness(response, tool_results)
    r = evaluate_relevance(response, prompt)
    rr = evaluate_retrieval_relevance(response, retrievals)
    overall = round((g["score"] + c["score"] + r["score"] + rr["score"]) / 4.0, 2)
    return {"groundedness": g, "correctness": c, "relevance": r, "retrieval_relevance": rr, "overall": overall}
