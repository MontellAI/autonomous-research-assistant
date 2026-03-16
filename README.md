# Autonomous AI Research Assistant

**Multi-step AI agent that researches, reasons, and writes — without hand-holding**

Give it a topic. It figures out what to search for, pulls sources from the web and PDFs, filters them by relevance, embeds them into a vector store, and synthesizes a structured report with citations. The agent decides the sub-queries, calls the tools, evaluates what it found, and loops until it has enough signal — then writes.

This isn't a wrapper around a single LLM call. It's a tool-using agent with observable reasoning steps, logged execution traces, and a source evaluation layer that filters low-relevance results before they reach the synthesis stage.

---

## What It Does

1. **Decomposes** your research topic into targeted sub-queries
2. **Searches** the web via SerpAPI, filtering down to relevant pages
3. **Extracts** content from PDFs and articles using PyPDF
4. **Embeds** all retrieved content into FAISS for semantic retrieval
5. **Retrieves** top-k most relevant passages per sub-query
6. **Synthesizes** a structured report via GPT-4 with inline citations
7. **Logs** every reasoning step, tool call, and timing in real time

---

## Architecture

![System Architecture](assets/Architecture.jpeg)

**Agent loop:** Research Agent → Web Browsing (SerpAPI) + PDF Extraction (PyPDF) → Vector DB (FAISS/Pinecone) → LLM Engine (GPT-4) → Comprehensive Report

The knowledge base covers scientific articles, news sources, industry reports, and educational content. The agent decides which tools to call and in what order — it's not a hardcoded pipeline.

---

## Autonomous Research Pipeline

![Agent Pipeline](assets/Agent_Pipeline.jpeg)

Three phases: **Retrieve → Reason → Report**

- **Retrieve**: SerpAPI web search + PyPDF document parsing, chunked and embedded
- **Reason**: FAISS semantic retrieval surfaces the most relevant passages per sub-query
- **Report**: GPT-4 synthesizes findings into structured output with source attribution

---

## Agent Activity Log

![Agent Activity Log](assets/Agent_Activity_Log.jpeg)

Every run produces a live execution trace showing:
- Query planning step with decomposed sub-queries
- Web search tool calls with result counts and relevance filtering
- PDF extraction with token counts and chunk statistics
- Vector retrieval similarity scores
- LLM synthesis timing and output token count

5 agent steps, 20 sources used, 7.8s total execution time for the AI Ethics demo run.

---

## Research Dashboard

![Research Dashboard](assets/Research_Dashboard.jpeg)

Streamlit frontend with sidebar navigation (Dashboard, New Research Task, Recent Searches, Knowledge Base, Reports). Overview panel shows source breakdown by type and key findings extracted from the synthesized report.

---

## Source Analysis View

![Source Analysis View](assets/Source_Analysis_View.jpeg)

The agent scores and ranks every source before synthesis. Top sources get relevance scores (0.84–0.94 in the demo), low-relevance sources are filtered out. Source breakdown by type: Scientific Articles, Web Data, Industry Reports. Only sources that clear the threshold make it into the report.

---

## Report Output

![Report Output](assets/Report_Output.jpeg)

Generated reports include executive summary, key findings with inline citations, and a ranked source list. Reports are exportable as PDF or Markdown. The demo report on AI Ethics synthesized 20 sources into 1,240 words in 7.8 seconds.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Agent Framework | LangChain Agents |
| LLM | GPT-4 via OpenAI API |
| Web Search | SerpAPI |
| Document Parsing | PyPDF |
| Vector Store | FAISS / Pinecone |
| Embeddings | OpenAI text-embedding-ada-002 |
| Frontend | Streamlit |
| Language | Python 3.10+ |

---

## Setup

```bash
git clone https://github.com/yourusername/autonomous-research-assistant
cd autonomous-research-assistant
pip install -r requirements.txt
```

Create a `.env` file:
```
OPENAI_API_KEY=your_key_here
SERPAPI_API_KEY=your_key_here
PINECONE_API_KEY=your_key_here       # optional
PINECONE_ENV=your_env_here           # optional
```

Run:
```bash
streamlit run app.py
```

---

## Project Structure

```
autonomous-research-assistant/
├── app.py                      # Streamlit entry point
├── agent/
│   ├── research_agent.py       # LangChain agent orchestration
│   ├── tools.py                # Tool definitions (search, PDF, retrieval)
│   └── planner.py              # Query decomposition logic
├── retrieval/
│   ├── web_search.py           # SerpAPI integration + filtering
│   ├── pdf_extractor.py        # PyPDF extraction + chunking
│   └── vector_store.py         # FAISS embedding + retrieval
├── synthesis/
│   ├── report_generator.py     # GPT-4 report synthesis
│   ├── source_ranker.py        # Relevance scoring + filtering
│   └── prompts.py              # Prompt templates
├── utils/
│   └── logger.py               # Execution trace logging
├── assets/                     # Project screenshots
├── requirements.txt
└── .env.example
```

---

## Why I Built This

Most "research assistant" demos are single-shot: one prompt, one LLM response. That's not how useful research works. Real synthesis requires multiple searches, source evaluation, and iterative retrieval before you can write anything worth reading.

This project forced me to think about agent design seriously: how to decompose a topic into useful sub-queries, how to evaluate source relevance without calling the LLM for every document, and how to structure the synthesis prompt so the output is grounded and cited rather than confidently hallucinated.

The execution trace logging was a deliberate design choice — agentic systems are hard to debug without visibility into what the agent actually did.

---

## Skills Demonstrated

`Python` · `LangChain Agents` · `OpenAI API` · `SerpAPI` · `FAISS` · `PyPDF` · `Streamlit` · `Prompt Engineering` · `AI Agent Workflows`
