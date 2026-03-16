import io
import requests
from typing import Dict, List


class PDFExtractor:
    """
    Extracts text from PDFs — either uploaded files or URLs found during web search.
    Chunks output for embedding. Handles multi-page academic papers.
    """

    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 100

    def extract_file(self, file_bytes: bytes, source_name: str = "uploaded") -> List[Dict]:
        try:
            import fitz
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            full_text = ""
            for page in doc:
                full_text += page.get_text()
            return self._chunk(full_text, source_name)
        except ImportError:
            raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")

    def extract_from_url(self, url: str) -> List[Dict]:
        try:
            response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            if response.headers.get("content-type", "").startswith("application/pdf"):
                return self.extract_file(response.content, source_name=url)
        except Exception:
            pass
        return []

    def extract_from_web(self, query: str) -> List[Dict]:
        """
        Placeholder: in production, this would search for academic PDFs
        related to the query via Semantic Scholar, arXiv, or similar APIs.
        Returns mock structured data when no API keys are configured.
        """
        return [
            {
                "title": f"Academic paper on: {query}",
                "content": f"This is extracted content from a PDF source related to {query}. "
                           f"Configure academic search APIs for real PDF extraction.",
                "type": "Article",
                "year": "2024",
                "tokens": 847,
                "score": 0.88,
                "relevance": 0.88
            }
        ]

    def _chunk(self, text: str, source: str) -> List[Dict]:
        words = text.split()
        chunks = []
        for i in range(0, len(words), self.CHUNK_SIZE - self.CHUNK_OVERLAP):
            chunk_words = words[i:i + self.CHUNK_SIZE]
            chunk_text = " ".join(chunk_words)
            chunks.append({
                "content": chunk_text,
                "source": source,
                "type": "Article",
                "year": "2024",
                "tokens": len(chunk_words),
                "score": 0.85,
                "relevance": 0.85
            })
        return chunks
