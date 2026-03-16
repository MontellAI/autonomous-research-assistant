import streamlit as st
import time
from agent.research_agent import ResearchAgent
from utils.logger import ExecutionLogger

st.set_page_config(
    page_title="Autonomous Research Assistant",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Autonomous AI Research Assistant")
st.caption("Multi-step agent that searches, retrieves, ranks sources, and synthesizes research reports.")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("", [
        "Dashboard",
        "New Research Task",
        "Recent Searches",
        "Knowledge Base",
        "Reports"
    ])
    st.divider()
    st.caption("Agent Status")
    st.success("● Ready")

if page == "Dashboard" or page == "New Research Task":
    st.subheader("New Research Task")

    col1, col2 = st.columns([3, 1])
    with col1:
        topic = st.text_input(
            "Research Topic",
            placeholder="e.g. AI ethics bias fairness regulation 2024"
        )
    with col2:
        depth = st.selectbox("Depth", ["Quick (3 steps)", "Standard (5 steps)", "Deep (8 steps)"])

    col1, col2, col3 = st.columns(3)
    with col1:
        include_web = st.checkbox("Web Search", value=True)
    with col2:
        include_pdfs = st.checkbox("PDF Sources", value=True)
    with col3:
        include_kb = st.checkbox("Knowledge Base", value=True)

    if st.button("Run Research Agent", type="primary", disabled=not topic):
        logger = ExecutionLogger()
        agent = ResearchAgent(logger=logger)

        # Live execution trace
        st.subheader("Agent Activity Log")
        log_container = st.empty()
        stats_col1, stats_col2, stats_col3 = st.columns(3)

        with st.spinner("Agent running..."):
            start = time.time()
            result = agent.run(
                topic=topic,
                use_web=include_web,
                use_pdfs=include_pdfs,
                use_kb=include_kb
            )
            elapsed = round(time.time() - start, 1)

        stats_col1.metric("Agent Steps", result["steps"])
        stats_col2.metric("Sources Used", result["sources_count"])
        stats_col3.metric("Total Time", f"{elapsed}s")

        # Execution trace
        with st.expander("Full Execution Trace", expanded=True):
            for step in logger.steps:
                icon = {"plan": "🗺️", "search": "🔍", "pdf": "📄", "retrieve": "🎯", "synthesize": "🧠"}.get(step["type"], "•")
                st.markdown(f"**{icon} Step {step['num']}: {step['title']}** `{step['duration']}s`")
                st.caption(step["detail"])
                st.success(step["result"])
                st.divider()

        # Source analysis
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Top Sources")
            for source in result["sources"][:5]:
                score_color = "🟢" if source["score"] >= 0.85 else "🟡" if source["score"] >= 0.7 else "🔴"
                st.markdown(f"{score_color} **{source['title']}** — `{source['score']}`")
                st.caption(f"{source['type']} · {source['year']}")

        with col2:
            st.subheader("Source Breakdown")
            breakdown = result.get("source_breakdown", {})
            for source_type, count in breakdown.items():
                st.metric(source_type, count)

        # Report
        st.subheader("Generated Report")
        st.markdown(result["report"])

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Export as Markdown",
                data=result["report"],
                file_name=f"research_{topic[:20].replace(' ', '_')}.md",
                mime="text/markdown"
            )
        with col2:
            if st.button("Save to Reports"):
                st.success("Saved to Reports.")
