from typing import Dict, List


SOURCE_TYPE_WEIGHTS = {
    "Article": 1.15,   # Academic / peer-reviewed gets a boost
    "Report": 1.05,    # Industry reports
    "Web": 1.0,        # Standard web results
}

RECENCY_WEIGHTS = {
    "2024": 1.1,
    "2023": 1.05,
    "2022": 1.0,
    "2021": 0.95,
}


class SourceRanker:
    """
    Scores and ranks sources before synthesis.
    Combines semantic relevance, source type credibility, and recency.
    Low-scoring sources are filtered out before reaching GPT-4.
    """

    def rank(self, documents: List[Dict], topic: str) -> List[Dict]:
        topic_terms = set(topic.lower().split())
        scored = []

        for doc in documents:
            base_score = doc.get("relevance", doc.get("score", 0.5))
            type_weight = SOURCE_TYPE_WEIGHTS.get(doc.get("type", "Web"), 1.0)
            recency_weight = RECENCY_WEIGHTS.get(str(doc.get("year", "2022")), 1.0)

            # Keyword alignment bonus
            content = (doc.get("title", "") + " " + doc.get("content", "")).lower()
            overlap = sum(1 for t in topic_terms if t in content)
            keyword_bonus = min(0.1, overlap * 0.02)

            final_score = min(0.99, base_score * type_weight * recency_weight + keyword_bonus)

            scored.append({
                **doc,
                "score": round(final_score, 2),
                "title": doc.get("title", "Untitled Source")
            })

        return sorted(scored, key=lambda x: x["score"], reverse=True)
