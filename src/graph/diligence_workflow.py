import hashlib
import json
import os
from typing import TypedDict
import redis
from litellm import completion
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import interrupt, Command

from src.common.telemetry import init_telemetry
from src.storage.hybrid_store import PG_DSN
from src.mcp_covenant.server import (
    search_sec_clauses,
    get_deal_covenants,
    traverse_entity_graph,
    evaluate_proforma_leverage,
)

REDIS_URL = "redis://localhost:6379/0"
FAST_CPU_MODEL = "ollama/qwen2.5:3b"

class DiligenceFinding(BaseModel):
    risk_severity: str = Field(description="LOW, MEDIUM, or HIGH")
    breach_summary: str = Field(description="Concise summary of any covenant breach or cross-default risk")
    affected_entities: list[str] = Field(description="Entities impacted along the corporate graph")
    recommended_remediation: str = Field(description="Actionable amendment, waiver, or debt paydown option")

class DiligenceState(TypedDict):
    deal_id: str
    query: str
    current_net_debt_m: float
    target_assumed_debt_m: float
    proforma_ebitda_m: float
    evidence_bundle: str
    cache_hit: bool
    finding: dict
    covenant_breached: bool
    human_decision: str
    final_memo: str

def retrieve_evidence_node(state: DiligenceState) -> dict:
    """Fetches hybrid evidence (Qdrant clauses + Postgres covenants + Graph + Leverage math) with Redis caching."""
    r = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    cache_key = "diligence:" + hashlib.sha256(
        f"{state['deal_id']}:{state['query']}:{state['current_net_debt_m']}:{state['target_assumed_debt_m']}:{state['proforma_ebitda_m']}".encode()
    ).hexdigest()[:16]

    cached = r.get(cache_key)
    if cached:
        print(f"[Redis Cache HIT] {cache_key}")
        bundle_dict = json.loads(cached)
        return {
            "evidence_bundle": json.dumps(bundle_dict, indent=2),
            "covenant_breached": bundle_dict["leverage_check"]["covenant_breached"],
            "cache_hit": True,
        }

    print(f"[Redis Cache MISS] Querying Hybrid MCP Tools -> {cache_key}")
    clauses = json.loads(search_sec_clauses(state["query"], top_k=2))
    covenants = json.loads(get_deal_covenants(state["deal_id"]))
    graph_edges = json.loads(traverse_entity_graph("ENT-PARENT"))
    leverage = json.loads(
        evaluate_proforma_leverage(
            state["deal_id"],
            state["current_net_debt_m"],
            state["target_assumed_debt_m"],
            state["proforma_ebitda_m"],
        )
    )

    bundle_dict = {
        "sec_clauses": clauses,
        "covenant_terms": covenants,
        "entity_graph": graph_edges,
        "leverage_check": leverage,
    }
    r.setex(cache_key, 300, json.dumps(bundle_dict))
    return {
        "evidence_bundle": json.dumps(bundle_dict, indent=2),
        "covenant_breached": leverage.get("covenant_breached", False),
        "cache_hit": False,
    }

def analyze_covenants_node(state: DiligenceState) -> dict:
    """Runs structured LLM reasoning over the grounded MCP evidence."""
    bundle = json.loads(state["evidence_bundle"])
    compact_evidence = {
        "clause_ids": [c["chunk_id"] for c in bundle.get("sec_clauses", [])],
        "covenant_terms": bundle.get("covenant_terms", []),
        "entity_graph": bundle.get("entity_graph", []),
        "leverage_check": bundle.get("leverage_check", {}),
    }
    prompt = (
        "You are a Senior M&A Credit Counsel. Analyze the grounded covenant thresholds, "
        "corporate entity graph, and pro-forma leverage calculation below.\n\n"
        f"QUESTION: {state['query']}\n\n"
        f"GROUNDED DATA:\n{json.dumps(compact_evidence, indent=2)}"
    )
    resp = completion(
        model=FAST_CPU_MODEL,
        messages=[
            {"role": "system", "content": "Extract structured M&A credit risk strictly matching the JSON schema."},
            {"role": "user", "content": prompt},
        ],
        response_format=DiligenceFinding,
        temperature=0.0,
        api_base=os.getenv("OLLAMA_API_BASE"),
    )
    structured_res = DiligenceFinding.model_validate_json(resp.choices[0].message.content)
    return {"finding": structured_res.model_dump()}

def route_after_analysis(state: DiligenceState) -> str:
    """Routes high-risk or breached deals to the Human-in-the-Loop Credit Committee gate."""
    severity = state["finding"].get("risk_severity", "HIGH").upper()
    if state["covenant_breached"] or severity == "HIGH":
        return "human_approval_gate"
    return "generate_memo"

def human_approval_gate_node(state: DiligenceState) -> dict:
    """Pauses LangGraph execution via Postgres-persisted interrupt() for human credit sign-off."""
    review_payload = {
        "alert": "COVENANT BREACH / HIGH M&A RISK DETECTED - HUMAN SIGN-OFF REQUIRED",
        "deal_id": state["deal_id"],
        "risk_severity": state["finding"]["risk_severity"],
        "breach_summary": state["finding"]["breach_summary"],
        "recommended_remediation": state["finding"]["recommended_remediation"],
    }
    human_response = interrupt(review_payload)
    return {"human_decision": str(human_response)}

def generate_memo_node(state: DiligenceState) -> dict:
    """Synthesizes a concise, grounded M&A Credit Diligence Memo."""
    decision = state.get("human_decision") or "AUTO-APPROVED (No covenant breach detected)"
    bundle = json.loads(state["evidence_bundle"])
    prompt = (
        "Write a concise 200-word executive M&A Credit Diligence Memo in Markdown with bullet points "
        "citing exact leverage ratios, covenant thresholds, entity graph exposures, and the Credit Committee decision.\n\n"
        f"FINDING:\n{json.dumps(state['finding'], indent=2)}\n\n"
        f"LEVERAGE CHECK:\n{json.dumps(bundle.get('leverage_check', {}), indent=2)}\n\n"
        f"CREDIT COMMITTEE DECISION: {decision}"
    )
    resp = completion(
        model=FAST_CPU_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        api_base=os.getenv("OLLAMA_API_BASE"),
    )
    return {"final_memo": resp.choices[0].message.content}

def run_diligence_demo(thread_id: str = "deal-msft-ai-acq-002") -> dict:
    init_telemetry("01-ma-covenant-diligence")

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

    with PostgresSaver.from_conn_string(PG_DSN) as checkpointer:
        checkpointer.setup()
        graph = builder.compile(checkpointer=checkpointer)

        config = {"configurable": {"thread_id": thread_id}}
        initial_input = {
            "deal_id": "MSFT-2026-FACILITY",
            "query": "Evaluate pro-forma leverage, negative covenants, and cross-default exposure for acquiring Target AI Compute Corp.",
            "current_net_debt_m": 28000.0,
            "target_assumed_debt_m": 4200.0,
            "proforma_ebitda_m": 8500.0,
            "evidence_bundle": "",
            "cache_hit": False,
            "finding": {},
            "covenant_breached": False,
            "human_decision": "",
            "final_memo": "",
        }

        print("\n=== PHASE 1: Running Diligence Graph until Human-in-the-Loop Interrupt ===")
        step1 = graph.invoke(initial_input, config=config)
        snapshot = graph.get_state(config)
        if snapshot.next:
            print(f"[PAUSED AT NODE]: {snapshot.next}")
            print(f"[INTERRUPT PAYLOAD]: {json.dumps(snapshot.tasks[0].interrupts[0].value, indent=2)}")

            print("\n=== PHASE 2: Resuming with Credit Committee Conditional Waiver ===")
            final_state = graph.invoke(
                Command(resume="APPROVED WITH CONDITION: Require $2.5B equity cure or revolver amendment prior to closing."),
                config=config,
            )
            return final_state

        return step1

if __name__ == "__main__":
    result = run_diligence_demo()
    print("\n=== FINAL EXECUTIVE DILIGENCE MEMO ===")
    print(result["final_memo"])
