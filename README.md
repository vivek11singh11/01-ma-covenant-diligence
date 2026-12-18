# Project #1: Automated M&A & Credit Covenant Diligence Engine

End-to-end 7-layer AI engineering system that ingests real **SEC EDGAR** filings via **Docling**, indexes clauses and corporate ownership graphs across **Qdrant + Postgres 16**, exposes deterministic financial math and recursive graph traversal through an audited **FastMCP** server, orchestrates a stateful **LangGraph** workflow with **Redis** caching and **Human-in-the-Loop (HITL)** Credit Committee sign-off, and audits outputs via **Arize Phoenix** and **DeepEval**.

---

## System Architecture

```mermaid
flowchart TD
    SEC[SEC EDGAR API\n8-K / 10-K Filings] --> DOC[Docling Layout Parser\nMarkdown + Tables + Chunks]
    DOC --> QDRANT[(Qdrant Vector DB\n768-dim Clause Embeddings)]
    DOC --> PG[(Postgres 16\nRelational Covenants + Graph Edges)]

    subgraph MCP [Audited Domain MCP Server - FastMCP]
        T1[search_sec_clauses]
        T2[get_deal_covenants]
        T3[traverse_entity_graph - Recursive SQL]
        T4[evaluate_proforma_leverage]
    end

    QDRANT --> T1
    PG --> T2 & T3 & T4

    subgraph LG [LangGraph Stateful Orchestrator + Postgres Checkpointer]
        N1[1. retrieve_evidence\n+ Redis Cache] --> N2[2. analyze_covenants\nPydantic Structured Risk]
        N2 --> R{Covenant Breached\nor HIGH Risk?}
        R -- Yes --> N3[3. human_approval_gate\nLangGraph interrupt]
        R -- No --> N4[4. generate_memo]
        N3 -- Credit Committee Resume --> N4
    end

    MCP <--> N1
    N1 & N2 & N4 -. OpenTelemetry Traces .-> PHX[Arize Phoenix UI\nlocalhost:6006]
    N4 --> EVAL[DeepEval Faithfulness\n& Numeric Grounding Audit]
```

---

## Quickstart & Reproducible Demo

### Prerequisites
- Docker containers running (`aistack-postgres` on `5433`, `aistack-qdrant` on `6333`, `aistack-redis` on `6379`, `aistack-phoenix` on `6006`)
- Ollama running locally with `qwen2.5:3b`, `qwen3:8b`, and `nomic-embed-text`

### Run One-Command Demo
On Windows PowerShell:
```powershell
.\demo.ps1
```
Or via Make:
```bash
make demo
```

---

## Executive Command Center UI (100-Contract Multi-Industry Portfolio)

Launch the interactive Streamlit & Plotly dashboard locally:
```powershell
.\ui.ps1
```
*(Opens at `http://localhost:8501`)*

### 1. Portfolio Risk Overview & 100-Contract Screener
![Portfolio Risk Overview](docs/screenshots/portfolio_overview.png)

### 2. Live LangGraph Human-in-the-Loop Credit Committee Gate
![Human-in-the-Loop Gate](docs/screenshots/hitl_diligence_gate.png)
