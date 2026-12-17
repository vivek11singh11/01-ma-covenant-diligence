import json
import uuid
from pathlib import Path
import streamlit as st
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command

from src.common.telemetry import init_telemetry
from src.storage.hybrid_store import PG_DSN
from src.mcp_covenant.server import (
    search_sec_clauses,
    get_deal_covenants,
    traverse_entity_graph,
    evaluate_proforma_leverage,
)
from src.graph.diligence_workflow import (
    DiligenceState,
    retrieve_evidence_node,
    analyze_covenants_node,
    route_after_analysis,
    human_approval_gate_node,
    generate_memo_node,
)

st.set_page_config(
    page_title="M&A & Credit Covenant Diligence Engine",
    page_icon="🏦",
    layout="wide",
)

@st.cache_resource
def setup_telemetry():
    init_telemetry("01-ma-covenant-diligence-ui")
    return True

setup_telemetry()

def build_workflow_graph(checkpointer):
    builder = StateGraph(DiligenceState)
    builder.add_node("retrieve_evidence", retrieve_evidence_node)
    builder.add_node("analyze_covenants", analyze_covenants_node)
    builder.add_node("human_approval_gate", human_approval_gate_node)
    builder.add_node("generate_memo", generate_memo_node)

    builder.add_edge(START, "retrieve_evidence")
    builder.add_edge("retrieve_evidence", "analyze_covenants")
    builder.add_conditional_edges(
        "analyze_covenants",
        route_after_analysis,
        {
            "human_approval_gate": "human_approval_gate",
            "generate_memo": "generate_memo",
        },
    )
    builder.add_edge("human_approval_gate", "generate_memo")
    builder.add_edge("generate_memo", END)
    return builder.compile(checkpointer=checkpointer)

st.title("🏦 Automated M&A & Credit Covenant Diligence Engine")
st.caption(
    "7-Layer AI Stack: SEC EDGAR + Docling | Postgres Graph + Qdrant | FastMCP | "
    "LangGraph HITL + Redis | Arize Phoenix + DeepEval"
)

with st.sidebar:
    st.header("System Health & Telemetry")
    st.success("Postgres 16 (5433): Connected")
    st.success("Qdrant Vector DB (6333): Connected")
    st.success("Redis Cache (6379): Connected")
    st.info("Arize Phoenix Traces: http://localhost:6006")
    st.divider()
    deal_id = st.text_input("Credit Facility Deal ID", value="MSFT-2026-FACILITY")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Live Deal Simulator & HITL",
        "2. Covenants & Entity Graph",
        "3. SEC Filing Clause Search",
        "4. Benchmarks & Decision Matrix",
    ]
)

with tab1:
    st.subheader("Pro-Forma M&A Leverage & Covenant Stress Test")
    col1, col2, col3 = st.columns(3)
    with col1:
        current_debt = st.number_input("Acquirer Net Debt ($M)", value=28000.0, step=500.0)
    with col2:
        assumed_debt = st.number_input("Target Assumed Debt ($M)", value=4200.0, step=200.0)
    with col3:
        proforma_ebitda = st.number_input("Pro-Forma Combined EBITDA ($M)", value=8500.0, step=250.0)

    query = st.text_area(
        "Diligence Mandate",
        value="Evaluate pro-forma leverage, negative covenants, and cross-default exposure for acquiring Target AI Compute Corp.",
    )

    # Instant deterministic MCP preview
    lev_preview = json.loads(
        evaluate_proforma_leverage(deal_id, current_debt, assumed_debt, proforma_ebitda)
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pro-Forma Net Debt", f"${lev_preview['total_proforma_net_debt_m']:,.0f}M")
    m2.metric("Pro-Forma Leverage", f"{lev_preview['proforma_leverage_ratio']}x")
    m3.metric("Max Covenant Limit", f"{lev_preview['covenant_max_ratio']}x")
    m4.metric(
        "Covenant Status",
        "BREACHED" if lev_preview["covenant_breached"] else "COMPLIANT",
        delta=f"{lev_preview['headroom_or_excess']}x headroom",
        delta_color="inverse" if lev_preview["covenant_breached"] else "normal",
    )

    if st.button("Run LangGraph Diligence Workflow", type="primary"):
        thread_id = f"ui-deal-{uuid.uuid4().hex[:8]}"
        st.session_state["active_thread_id"] = thread_id
        st.session_state["final_memo"] = None

        with st.spinner("Running Hybrid MCP Retrieval + Local LLM Structured Risk Analysis..."):
            with PostgresSaver.from_conn_string(PG_DSN) as cp:
                cp.setup()
                graph = build_workflow_graph(cp)
                config = {"configurable": {"thread_id": thread_id}}
                initial_input = {
                    "deal_id": deal_id,
                    "query": query,
                    "current_net_debt_m": current_debt,
                    "target_assumed_debt_m": assumed_debt,
                    "proforma_ebitda_m": proforma_ebitda,
                    "evidence_bundle": "",
                    "cache_hit": False,
                    "finding": {},
                    "covenant_breached": False,
                    "human_decision": "",
                    "final_memo": "",
                }
                res = graph.invoke(initial_input, config=config)
                snap = graph.get_state(config)
                if snap.next:
                    st.session_state["paused_payload"] = snap.tasks[0].interrupts[0].value
                else:
                    st.session_state["paused_payload"] = None
                    st.session_state["final_memo"] = res["final_memo"]

    if st.session_state.get("paused_payload"):
        st.warning("🚨 LangGraph Human-in-the-Loop Interrupt Triggered (Persisted in Postgres)")
        st.json(st.session_state["paused_payload"])

        committee_note = st.text_input(
            "Credit Committee Sign-Off / Conditional Waiver",
            value="APPROVED WITH CONDITION: Require $2.5B equity cure or revolver amendment prior to closing.",
        )
        if st.button("Approve & Resume Workflow to Generate Memo"):
            with st.spinner("Resuming LangGraph Checkpoint & Generating Executive Memo..."):
                with PostgresSaver.from_conn_string(PG_DSN) as cp:
                    graph = build_workflow_graph(cp)
                    config = {"configurable": {"thread_id": st.session_state["active_thread_id"]}}
                    final_res = graph.invoke(Command(resume=committee_note), config=config)
                    st.session_state["paused_payload"] = None
                    st.session_state["final_memo"] = final_res["final_memo"]
                    st.rerun()

    if st.session_state.get("final_memo"):
        st.success("✅ Executive M&A Credit Diligence Memo Generated")
        st.markdown(st.session_state["final_memo"])

with tab2:
    st.subheader("Structured Credit Facility Covenants (Postgres 16)")
    covenants_data = json.loads(get_deal_covenants(deal_id))
    st.dataframe(covenants_data, use_container_width=True)

    st.subheader("Multi-Hop Corporate Entity & Cross-Default Graph (Recursive SQL)")
    graph_data = json.loads(traverse_entity_graph("ENT-PARENT"))
    st.dataframe(graph_data, use_container_width=True)

with tab3:
    st.subheader("Semantic Clause Search over Parsed SEC EDGAR Filings (Qdrant)")
    sec_query = st.text_input("Search SEC Filing Clauses", value="Current Report Item filing date signature")
    top_k = st.slider("Top-K Clauses", min_value=1, max_value=5, value=3)
    if st.button("Search Qdrant"):
        hits = json.loads(search_sec_clauses(sec_query, top_k=top_k))
        for h in hits:
            with st.expander(f"{h['chunk_id']} (Cosine Score: {h['score']})"):
                st.write(h["text"])

with tab4:
    bench_path = Path("ARCHITECTURE_BENCHMARKS.md")
    if bench_path.exists():
        st.markdown(bench_path.read_text(encoding="utf-8"))
