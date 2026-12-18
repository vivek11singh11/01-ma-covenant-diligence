import json
import uuid
from pathlib import Path
import pandas as pd
import plotly.express as px
import psycopg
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
    page_title="Institutional Credit & M&A Diligence Command Center",
    page_icon="🏛️",
    layout="wide",
)

@st.cache_resource
def setup_telemetry():
    init_telemetry("01-ma-covenant-diligence-portfolio")
    return True

setup_telemetry()

@st.cache_data(ttl=30)
def load_portfolio_df() -> pd.DataFrame:
    with psycopg.connect(PG_DSN) as conn:
        query = """
        SELECT
            deal_id, borrower, industry, credit_rating, facility_type,
            facility_size_m::float, current_net_debt_m::float,
            target_assumed_debt_m::float, ebitda_m::float,
            max_leverage_ratio::float, proforma_leverage_ratio::float,
            headroom::float, status, cure_period_days, source_chunk_id
        FROM credit_portfolio
        ORDER BY headroom ASC;
        """
        return pd.read_sql(query, conn)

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

df = load_portfolio_df()

st.title("🏛️ Institutional Credit Portfolio & M&A Covenant Command Center")
st.caption(
    "100 Active Corporate Credit Facilities Across 7 Industries | Postgres Graph + Qdrant + FastMCP + LangGraph HITL + Arize Phoenix"
)

total_exposure_b = df["facility_size_m"].sum() / 1000.0
ma_assumed_b = df["target_assumed_debt_m"].sum() / 1000.0
breached_df = df[df["status"] == "BREACHED"]
watchlist_df = df[df["status"] == "WATCHLIST"]
avg_headroom = df["headroom"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active Credit Facilities", f"{len(df)} Contracts", "7 Industries")
k2.metric("Total Committed Exposure", f"${total_exposure_b:,.1f}B", f"${ma_assumed_b:,.1f}B M&A Assumed Debt")
k3.metric("Active Covenant Breaches", f"{len(breached_df)} Deals", "Requires HITL Waiver", delta_color="inverse")
k4.metric("Watchlist (Tight Headroom)", f"{len(watchlist_df)} Deals", "0.00x - 0.25x Buffer", delta_color="off")
k5.metric("Portfolio Avg Headroom", f"{avg_headroom:+.2f}x", "Net Debt / EBITDA")

st.divider()

with st.sidebar:
    st.header("Portfolio Filters")
    selected_industries = st.multiselect(
        "Filter by Industry",
        options=sorted(df["industry"].unique()),
        default=sorted(df["industry"].unique()),
    )
    selected_statuses = st.multiselect(
        "Compliance Status",
        options=["BREACHED", "WATCHLIST", "COMPLIANT"],
        default=["BREACHED", "WATCHLIST", "COMPLIANT"],
    )
    search_term = st.text_input("Search Borrower or Deal ID", placeholder="e.g., Nebula or DEAL-001")

    filtered_df = df[
        (df["industry"].isin(selected_industries)) & (df["status"].isin(selected_statuses))
    ]
    if search_term:
        mask = filtered_df["borrower"].str.contains(search_term, case=False) | filtered_df["deal_id"].str.contains(search_term, case=False)
        filtered_df = filtered_df[mask]

    st.divider()
    st.header("Deal Drill-Down Selector")
    deal_options = [
        f"{row['deal_id']} | {row['borrower']} ({row['status']})"
        for _, row in filtered_df.iterrows()
    ]
    selected_label = st.selectbox(
        "Select Contract for AI Diligence:",
        options=deal_options if deal_options else [f"{df.iloc[0]['deal_id']} | {df.iloc[0]['borrower']}"],
    )
    selected_deal_id = selected_label.split(" | ")[0]
    active_deal = df[df["deal_id"] == selected_deal_id].iloc[0]

    st.divider()
    st.success("Postgres 16 (5433) | Qdrant (6333) | Redis (6379)")
    st.info("Arize Phoenix Traces: http://localhost:6006")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 1. Portfolio Risk Overview & Screener (100 Deals)",
        "⚖️ 2. Deal Diligence & Human-in-the-Loop Gate",
        "🕸️ 3. Entity Cross-Default Graph & SEC Clauses",
        "📈 4. Architecture Benchmarks & Decision Matrix",
    ]
)

with tab1:
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Committed Exposure ($M) by Industry & Status")
        ind_summary = filtered_df.groupby(["industry", "status"], as_index=False)["facility_size_m"].sum()
        fig_bar = px.bar(
            ind_summary,
            x="facility_size_m",
            y="industry",
            color="status",
            orientation="h",
            color_discrete_map={"BREACHED": "#DC2626", "WATCHLIST": "#F59E0B", "COMPLIANT": "#10B981"},
            labels={"facility_size_m": "Total Facility Size ($M)", "industry": ""},
        )
        fig_bar.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        st.subheader("Pro-Forma Leverage vs. Covenant Ceiling (All Filtered Deals)")
        fig_scatter = px.scatter(
            filtered_df,
            x="max_leverage_ratio",
            y="proforma_leverage_ratio",
            size="facility_size_m",
            color="status",
            hover_name="borrower",
            hover_data=["deal_id", "industry", "headroom"],
            color_discrete_map={"BREACHED": "#DC2626", "WATCHLIST": "#F59E0B", "COMPLIANT": "#10B981"},
            labels={"max_leverage_ratio": "Covenant Max Limit (x)", "proforma_leverage_ratio": "Pro-Forma Leverage (x)"},
        )
        fig_scatter.add_shape(type="line", x0=3.2, y0=3.2, x1=4.8, y1=4.8, line=dict(color="gray", dash="dash"))
        fig_scatter.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader(f"Credit Portfolio Ledger ({len(filtered_df)} of {len(df)} Contracts Shown)")
    display_cols = [
        "deal_id", "borrower", "industry", "credit_rating", "facility_type",
        "facility_size_m", "proforma_leverage_ratio", "max_leverage_ratio",
        "headroom", "status", "cure_period_days"
    ]
    st.dataframe(filtered_df[display_cols], use_container_width=True, height=360)

with tab2:
    st.subheader(f"Deep-Dive Diligence & Credit Committee Gate: {active_deal['borrower']} ({selected_deal_id})")
    st.info(
        f"**Industry:** {active_deal['industry']} | **Rating:** {active_deal['credit_rating']} | "
        f"**Facility:** ${active_deal['facility_size_m']:,.0f}M {active_deal['facility_type']} | "
        f"**Status:** {active_deal['status']}"
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        current_debt = st.number_input("Acquirer Net Debt ($M)", value=float(active_deal["current_net_debt_m"]), step=100.0, key=f"cd_{selected_deal_id}")
    with col2:
        assumed_debt = st.number_input("Target Assumed M&A Debt ($M)", value=float(active_deal["target_assumed_debt_m"]), step=50.0, key=f"ad_{selected_deal_id}")
    with col3:
        proforma_ebitda = st.number_input("Pro-Forma Combined EBITDA ($M)", value=float(active_deal["ebitda_m"]), step=50.0, key=f"eb_{selected_deal_id}")

    query = st.text_area(
        "Diligence Mandate",
        value=f"Evaluate pro-forma leverage compliance, cure periods, and M&A cross-default exposure for {active_deal['borrower']} ({selected_deal_id}).",
        key=f"q_{selected_deal_id}",
    )

    lev_preview = json.loads(evaluate_proforma_leverage(selected_deal_id, current_debt, assumed_debt, proforma_ebitda))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pro-Forma Net Debt", f"${lev_preview['total_proforma_net_debt_m']:,.1f}M")
    m2.metric("Pro-Forma Leverage", f"{lev_preview['proforma_leverage_ratio']}x")
    m3.metric("Max Covenant Limit", f"{lev_preview['covenant_max_ratio']}x")
    m4.metric(
        "Covenant Status",
        "BREACHED" if lev_preview["covenant_breached"] else "COMPLIANT",
        delta=f"{lev_preview['headroom_or_excess']:+.3f}x headroom",
        delta_color="inverse" if lev_preview["covenant_breached"] else "normal",
    )

    if st.button("Run LangGraph Diligence Workflow", type="primary"):
        thread_id = f"ui-{selected_deal_id}-{uuid.uuid4().hex[:6]}"
        st.session_state["active_thread_id"] = thread_id
        st.session_state["final_memo"] = None

        with st.spinner(f"Running Hybrid MCP Retrieval + Local LLM Risk Analysis for {selected_deal_id}..."):
            with PostgresSaver.from_conn_string(PG_DSN) as cp:
                cp.setup()
                graph = build_workflow_graph(cp)
                config = {"configurable": {"thread_id": thread_id}}
                initial_input = {
                    "deal_id": selected_deal_id,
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
            value=f"APPROVED WITH CONDITION: Require equity cure or facility amendment within {active_deal['cure_period_days']} days.",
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

with tab3:
    st.subheader(f"Corporate Entity & Cross-Default Graph: {active_deal['borrower']} ({selected_deal_id})")
    st.dataframe(json.loads(traverse_entity_graph(selected_deal_id)), use_container_width=True)

    st.subheader("Covenant Terms & SEC Filing Citation (Postgres + Qdrant)")
    st.dataframe(json.loads(get_deal_covenants(selected_deal_id)), use_container_width=True)

    sec_query = st.text_input("Semantic Search Over Parsed SEC Filings", value="Current Report Item filing date signature")
    if st.button("Search SEC Clauses in Qdrant"):
        for h in json.loads(search_sec_clauses(sec_query, top_k=3)):
            with st.expander(f"{h['chunk_id']} (Cosine Score: {h['score']})"):
                st.write(h["text"])

with tab4:
    bench_path = Path("ARCHITECTURE_BENCHMARKS.md")
    if bench_path.exists():
        st.markdown(bench_path.read_text(encoding="utf-8"))
