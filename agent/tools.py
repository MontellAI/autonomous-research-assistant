"""
Tool definitions for the LangChain research agent.
Each tool wraps a capability the agent can call during its reasoning loop.
"""

from langchain.tools import Tool
from retrieval.web_search import WebSearchRetriever
from retrieval.pdf_extractor import PDFExtractor
from retrieval.vector_store import VectorStore

_web = WebSearchRetriever()
_pdf = PDFExtractor()
_vs = VectorStore()


def web_search_tool(query: str) -> str:
    results = _web.search(query, num_results=8)
    if not results:
        return "No results found."
    summaries = []
    for r in results[:5]:
        summaries.append(f"- {r.get('title', 'Untitled')}: {r.get('snippet', '')[:200]}")
    return "\n".join(summaries)


def vector_retrieve_tool(query: str) -> str:
    results = _vs.search(query, k=5)
    if not results:
        return "No relevant passages found in knowledge base."
    passages = []
    for r in results:
        passages.append(f"[score={r.get('score', 'N/A')}] {r.get('content', '')[:300]}")
    return "\n\n".join(passages)


# LangChain Tool objects
WEB_SEARCH = Tool(
    name="web_search",
    func=web_search_tool,
    description=(
        "Search the web for current information on a topic. "
        "Input should be a specific search query string. "
        "Returns titles and snippets from top results."
    )
)

VECTOR_RETRIEVE = Tool(
    name="vector_retrieve",
    func=vector_retrieve_tool,
    description=(
        "Retrieve the most semantically relevant passages from the knowledge base. "
        "Input should be a question or topic to search for. "
        "Returns top passages with similarity scores."
    )
)

RESEARCH_TOOLS = [WEB_SEARCH, VECTOR_RETRIEVE]
