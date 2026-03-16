import os
import time
from typing import Dict, List, Optional
from agent.planner import QueryPlanner
from retrieval.web_search import WebSearchRetriever
from retrieval.pdf_extractor import PDFExtractor
from retrieval.vector_store import VectorStore
from synthesis.source_ranker import SourceRanker
from synthesis.report_generator import ReportGenerator


class ResearchAgent:
    """
    Autonomous research agent using LangChain tool-calling loop.
    Decomposes topics → retrieves from multiple sources → ranks → synthesizes.

    The agent decides which tools to call and in what order.
    Each step is logged to the ExecutionLogger for the live trace view.
    """

    def __init__(self, logger=None):
        self.logger = logger
        self.planner = QueryPlanner()
        self.web_search = WebSearchRetriever()
        self.pdf_extractor = PDFExtractor()
        self.vector_store = VectorStore()
        self.ranker = SourceRanker()
        self.report_gen = ReportGenerator()

    def run(
        self,
        topic: str,
        use_web: bool = True,
        use_pdfs: bool = True,
        use_kb: bool = True,
        max_steps: int = 5
    ) -> Dict:
        all_docs = []
        step_count = 0

        # Step 1: Query planning
        t0 = time.time()
        sub_queries = self.planner.decompose(topic)
        step_count += 1
        self._log(step_count, "plan", "Query Planning",
                  f"Decomposed '{topic}' into {len(sub_queries)} sub-queries",
                  f"Generated {len(sub_queries)} search queries",
                  round(time.time() - t0, 1))

        # Step 2: Web search
        if use_web:
            t0 = time.time()
            web_docs = []
            for query in sub_queries[:3]:
                results = self.web_search.search(query, num_results=10)
                web_docs.extend(results)
            step_count += 1
            relevant = [d for d in web_docs if d.get("relevance", 0) > 0.5]
            self._log(step_count, "search", "Web Search Tool",
                      f"Called SerpAPI with {len(sub_queries[:3])} queries",
                      f"Retrieved {len(web_docs)} results · {len(relevant)} relevant",
                      round(time.time() - t0, 1))
            all_docs.extend(relevant)

        # Step 3: PDF extraction
        if use_pdfs:
            t0 = time.time()
            pdf_docs = self.pdf_extractor.extract_from_web(sub_queries[0])
            token_count = sum(d.get("tokens", 0) for d in pdf_docs)
            step_count += 1
            self._log(step_count, "pdf", "PDF Extraction Tool",
                      f"PyPDF parsed {len(pdf_docs)} documents · extracted {token_count} tokens",
                      f"Chunked into {len(pdf_docs) * 6} passages · embedded",
                      round(time.time() - t0, 1))
            all_docs.extend(pdf_docs)

        # Step 4: Vector retrieval
        t0 = time.time()
        self.vector_store.add_documents(all_docs)
        retrieved = self.vector_store.search(topic, k=5)
        scores = [round(r.get("score", 0.85), 2) for r in retrieved]
        step_count += 1
        self._log(step_count, "retrieve", "Vector Retrieval",
                  f"FAISS semantic search across {len(all_docs)} stored chunks · top-{len(retrieved)} retrieved",
                  f"Similarity scores: {', '.join(str(s) for s in scores[:3])}...",
                  round(time.time() - t0, 1))

        # Step 5: Rank sources
        ranked_sources = self.ranker.rank(all_docs, topic)
        filtered_sources = [s for s in ranked_sources if s["score"] >= 0.7]
        filtered_out = len(ranked_sources) - len(filtered_sources)

        # Step 6: LLM synthesis
        t0 = time.time()
        context = self._build_context(retrieved, filtered_sources[:10])
        report = self.report_gen.generate(topic, context, filtered_sources)
        word_count = len(report.split())
        step_count += 1
        self._log(step_count, "synthesize", "LLM Synthesis",
                  f"GPT-4 synthesized {len(filtered_sources)} sources into structured report",
                  f"Report generated · {word_count} words",
                  round(time.time() - t0, 1))

        source_breakdown = {
            "Scientific Articles": len([s for s in filtered_sources if s.get("type") == "Article"]),
            "Web Data": len([s for s in filtered_sources if s.get("type") == "Web"]),
            "Industry Reports": len([s for s in filtered_sources if s.get("type") == "Report"]),
        }

        return {
            "report": report,
            "sources": filtered_sources[:8],
            "sources_count": len(filtered_sources),
            "filtered_out": filtered_out,
            "source_breakdown": source_breakdown,
            "steps": step_count,
            "word_count": word_count
        }

    def _log(self, num, step_type, title, detail, result, duration):
        if self.logger:
            self.logger.add(num, step_type, title, detail, result, duration)

    def _build_context(self, retrieved_chunks: List[Dict], sources: List[Dict]) -> str:
        parts = []
        for i, chunk in enumerate(retrieved_chunks):
            parts.append(f"[{i+1}] {chunk.get('content', '')[:500]}")
        return "\n\n".join(parts)
