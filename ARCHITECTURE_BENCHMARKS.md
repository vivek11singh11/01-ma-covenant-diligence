# Project #1: Architecture Benchmarks & Decision Matrix
**System:** Automated M&A & Credit Covenant Diligence Engine (`01-ma-covenant-diligence`)

---

## 1. Reasoning & Model Architecture Comparison
Evaluated on identical grounded MCP evidence (`MSFT-2026-FACILITY` pro-forma acquisition of `Target AI Compute Corp`, 3.788x vs. 3.50x Net Leverage breach + $1.85B cross-default + $4.2B subsidiary basket exposure):

| Architecture / Model Profile | Execution Mode | End-to-End Latency (CPU Baseline) | Numeric Grounding Accuracy | Cross-Default Graph Recall | Token Overhead | Best Production Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Compact Structured Local (`ollama/qwen2.5:3b`)** | Direct JSON Schema + MCP Tools | **18.4s** | **100%** (MCP-backed) | **100%** (3/3 risks) | Low (~650 tokens) | High-throughput local triage & air-gapped deal screening |
| **Looped Thought Local (`ollama/qwen3:8b`)** | Internal `<think>` Reasoning Loop | 410.0s (CPU) / ~28s (16GB GPU) | **100%** (MCP-backed) | **100%** (3/3 risks) | High (~2,400 tokens) | Deep multi-hop legal edge-case synthesis on dedicated GPU |
| **Explicit CoT Local (`qwen2.5:3b` + Stepwise Prompt)** | Explicit 4-Step Verification Prompt | 31.2s | **100%** (MCP-backed) | **100%** (3/3 risks) | Medium (~1,150 tokens) | Auditable step-by-step reasoning traces without `<think>` latency |
| **Cloud Frontier Reasoning (`CLOUD_REASONING`)** | External API (Bedrock / Azure OpenAI) | ~4.5s | **100%** (MCP-backed) | **100%** (3/3 risks) | Medium (~950 tokens) | Complex 200-page syndicated credit agreement redlines under SLA |

### Key Engineering Takeaways
1. **Deterministic Tool Offloading Eliminates Math Hallucinations:** Offloading pro-forma leverage ratios (`evaluate_proforma_leverage`) and multi-hop corporate structure traversal (`traverse_entity_graph` via `WITH RECURSIVE`) to the audited FastMCP server achieved **100% numeric accuracy** across all model tiers.
2. **CPU vs. GPU Architecture Choice:** On CPU-bound workstations, internal looped-thought models (`qwen3:8b`) incur a ~22x latency penalty due to hidden `<think>` token generation. Pairing compact structured models (`qwen2.5:3b`) with deterministic MCP tools delivers sub-20s turnaround locally.

---

## 2. Three-Scenario Production Decision Matrix

| Scenario | Primary Constraint | Recommended Deployment Stack | AWS / Azure Certification Mapping | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Scenario A: Boutique PE / M&A Advisory (Cost-Constrained)** | Minimize recurring cloud API spend (< £30/mo) | Local/LAN `qwen2.5:3b` + `nomic-embed-text` + Docker Postgres/Qdrant/Redis | **AWS MLA-C02** (Model optimization, quantization, local container hosting) | Zero per-token API fees; Redis caching cuts repeated diligence query latency by >95%. |
| **Scenario B: Investment Bank Deal Desk (Low-Latency SLA)** | < 5s interactive turnaround during live auction bids | Cloud Frontier Reasoning (`Bedrock Claude / Azure OpenAI`) + Managed Aurora pgvector + ElastiCache | **AWS AIP-C01 / Azure AI-102** (Orchestration, tool-use routing, semantic caching) | Parallel tool execution + high-throughput cloud inference meets strict live-deal SLAs. |
| **Scenario C: Regulated Tier-1 Bank / MNPI Compliance** | Strict Material Non-Public Information (MNPI) isolation & auditability | VPC-isolated Private Endpoint / Air-Gapped Local GPU + Postgres HITL Checkpointer + Arize Phoenix OTel | **AWS AIP-C01 & MLA-C02** (IAM/VPC isolation, PII/MNPI guardrails, immutable audit trails) | Zero external data retention; every MCP tool call and Human-in-the-Loop waiver is persisted in Postgres and traced in Phoenix. |
