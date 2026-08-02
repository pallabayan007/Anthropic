import re
import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def compute_semantic_similarity(text1: str, text2: str) -> float:
    """TF-IDF cosine similarity between two texts."""
    vectorizer = TfidfVectorizer(min_df=1)
    try:
        matrix = vectorizer.fit_transform([text1, text2])
        return float(cosine_similarity(matrix[0], matrix[1])[0][0])
    except Exception:
        return 0.0


def compute_lexical_overlap(text1: str, text2: str) -> float:
    """Jaccard similarity over word sets."""
    w1 = set(_tokenize(text1))
    w2 = set(_tokenize(text2))
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / len(w1 | w2)


def compute_length_similarity(text1: str, text2: str) -> float:
    """Similarity based on word-count proximity (1.0 = identical length)."""
    len1 = len(_tokenize(text1))
    len2 = len(_tokenize(text2))
    if len1 == 0 and len2 == 0:
        return 1.0
    denom = max(len1, len2)
    return 1.0 - abs(len1 - len2) / denom


def compute_sentence_count_similarity(text1: str, text2: str) -> float:
    """Similarity based on sentence-count proximity."""
    def sentence_count(t):
        return max(1, len(re.findall(r"[.!?]+", t)))
    s1, s2 = sentence_count(text1), sentence_count(text2)
    return 1.0 - abs(s1 - s2) / max(s1, s2)


def compute_drift_score(
    baseline_text: str,
    new_text: str,
    semantic_weight: float = 0.50,
    lexical_weight: float = 0.30,
    length_weight: float = 0.20,
) -> dict:
    """Return per-metric similarities and a single drift score for one prompt pair."""
    sem_sim = compute_semantic_similarity(baseline_text, new_text)
    lex_sim = compute_lexical_overlap(baseline_text, new_text)
    len_sim = compute_length_similarity(baseline_text, new_text)

    overall_similarity = (
        semantic_weight * sem_sim
        + lexical_weight * lex_sim
        + length_weight * len_sim
    )
    return {
        "semantic_similarity": round(sem_sim, 4),
        "lexical_similarity": round(lex_sim, 4),
        "length_similarity": round(len_sim, 4),
        "overall_similarity": round(overall_similarity, 4),
        "drift_score": round(1.0 - overall_similarity, 4),
    }


def compute_distribution_drift(
    baseline_lengths: list[int], new_lengths: list[int]
) -> dict:
    """Kolmogorov–Smirnov test over response-length distributions."""
    if len(baseline_lengths) < 2 or len(new_lengths) < 2:
        return {"ks_statistic": 0.0, "ks_p_value": 1.0, "distribution_drifted": False}
    stat, p_value = stats.ks_2samp(baseline_lengths, new_lengths)
    return {
        "ks_statistic": round(float(stat), 4),
        "ks_p_value": round(float(p_value), 4),
        "distribution_drifted": p_value < 0.05,
    }


def aggregate_drift(per_prompt: list[dict], threshold: float) -> dict:
    """Summarise per-prompt drift scores into dataset-level metrics."""
    drift_scores = [m["drift_score"] for m in per_prompt]
    drifted = [m for m in per_prompt if m["drift_score"] > threshold]
    mean_drift = float(np.mean(drift_scores)) if drift_scores else 0.0
    max_drift = float(np.max(drift_scores)) if drift_scores else 0.0

    if mean_drift > threshold:
        status = "DRIFTED"
    elif mean_drift > threshold * 0.5:
        status = "WARNING"
    else:
        status = "STABLE"

    return {
        "mean_drift_score": round(mean_drift, 4),
        "max_drift_score": round(max_drift, 4),
        "drifted_prompt_count": len(drifted),
        "total_prompt_count": len(per_prompt),
        "drift_threshold": threshold,
        "overall_status": status,
    }
