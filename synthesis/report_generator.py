import os
from typing import Dict, List
from openai import OpenAI
from synthesis.prompts import REPORT_PROMPT


class ReportGenerator:
    """
    Synthesizes retrieved context and ranked sources into a structured report.
    Uses GPT-4 with explicit citation instructions to ground every claim.
    """

    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def generate(self, topic: str, context: str, sources: List[Dict]) -> str:
        sources_text = self._format_sources(sources[:10])

        prompt = REPORT_PROMPT.format(
            topic=topic,
            context=context[:6000],
            sources=sources_text
        )

        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1500
        )
        return response.choices[0].message.content.strip()

    def _format_sources(self, sources: List[Dict]) -> str:
        lines = []
        for i, s in enumerate(sources, 1):
            lines.append(
                f"[{i}] {s.get('title', 'Untitled')} — {s.get('type', 'Web')} · {s.get('year', '2024')} · score={s.get('score', 'N/A')}"
            )
        return "\n".join(lines)
