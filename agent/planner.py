import os
from typing import List
from openai import OpenAI


class QueryPlanner:
    """
    Decomposes a broad research topic into targeted sub-queries.
    Uses GPT-4 to think about what angles to research before any searching happens.
    """

    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def decompose(self, topic: str) -> List[str]:
        prompt = f"""You are a research planning assistant. Break this topic into 4 specific, 
targeted search queries that together would give comprehensive coverage.

Topic: {topic}

Return exactly 4 queries, one per line. No numbering, no explanations.
Make each query specific enough to return high-quality results from a search engine."""

        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=200
        )
        raw = response.choices[0].message.content.strip()
        queries = [q.strip() for q in raw.split("\n") if q.strip()]
        return queries[:4]
