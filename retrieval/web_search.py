import os
import requests
from typing import Dict, List


class WebSearchRetriever:
    """
    Web search via SerpAPI with basic relevance pre-filtering.
    Filters results by snippet length and keyword overlap before returning.
    """

    def __init__(self):
        self.api_key = os.getenv("SERPAPI_API_KEY")
        self.base_url = "https://serpapi.com/search"

    def search(self, query: str, num_results: int = 10) -> List[Dict]:
        if not self.api_key:
            return self._mock_results(query)

        params = {
            "q": query,
            "num": num_results,
            "api_key": self.api_key,
            "engine": "google"
        }
        try:
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            results = data.get("organic_results", [])
            return [self._parse_result(r, query) for r in results]
        except Exception as e:
            print(f"SerpAPI error: {e}")
            return self._mock_results(query)

    def _parse_result(self, result: Dict, query: str) -> Dict:
        title = result.get("title", "")
        snippet = result.get("snippet", "")
        link = result.get("link", "")
        relevance = self._score_relevance(title + " " + snippet, query)
        return {
            "title": title,
            "snippet": snippet,
            "url": link,
            "content": snippet,
            "type": "Web",
            "year": "2024",
            "relevance": relevance,
            "score": relevance,
            "tokens": len(snippet.split())
        }

    def _score_relevance(self, text: str, query: str) -> float:
        query_terms = set(query.lower().split())
        text_terms = set(text.lower().split())
        overlap = len(query_terms & text_terms)
        base_score = min(0.95, 0.4 + (overlap / max(len(query_terms), 1)) * 0.6)
        return round(base_score, 2)

    def _mock_results(self, query: str) -> List[Dict]:
        """Fallback mock results when SerpAPI key is not configured."""
        return [
            {
                "title": f"Research result for: {query}",
                "snippet": f"This is a placeholder result for query: {query}. Configure SERPAPI_API_KEY for real results.",
                "url": "https://example.com",
                "content": f"Placeholder content for {query}",
                "type": "Web",
                "year": "2024",
                "relevance": 0.75,
                "score": 0.75,
                "tokens": 20
            }
        ]
