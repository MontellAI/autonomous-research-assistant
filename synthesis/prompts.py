REPORT_PROMPT = """
You are a rigorous research analyst. Generate a structured research report on the topic below.
Every factual claim must be cited using bracket notation [1], [2], etc. referencing the sources provided.
Do not invent facts. If the context doesn't support a claim, don't make it.

TOPIC: {topic}

RETRIEVED CONTEXT:
{context}

SOURCES:
{sources}

Generate a report with this structure:

## {topic}

**Executive Summary**
2-3 sentences covering the main findings.

**Key Findings**
3-4 specific, evidence-backed findings with inline citations.

**Analysis**
2-3 paragraphs of synthesis. Identify patterns, tensions, or open questions across sources.

**Sources Used**
List the sources cited.

Be direct. Avoid filler phrases. If something is uncertain, say so.
"""
