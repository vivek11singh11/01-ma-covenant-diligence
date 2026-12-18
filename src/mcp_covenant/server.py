import json
import psycopg
from src.mcp_base.server import create_audited_mcp
from src.storage.hybrid_store import PG_DSN, search_clauses

mcp = create_audited_mcp("covenant-diligence")

@mcp.tool()
def search_sec_clauses(query: str, top_k: int = 3) -> str:
    """Semantically searches parsed SEC EDGAR filing clauses in Qdrant."""
    hits = search_clauses(query=query, top_k=top_k)
    return json.dumps(hits, indent=2)

@mcp.tool()
def get_deal_covenants(deal_id: str = "DEAL-001-CLO") -> str:
    """Retrieves structured financial maintenance covenants for any deal in Postgres."""
    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT covenant_category, metric_name, threshold_value, comparator,
                       cure_period_days, source_chunk_id, raw_excerpt
                FROM covenant_terms
                WHERE deal_id = %s
                ORDER BY id;
                """,
                (deal_id,),
            )
            rows = cur.fetchall()

    results = [
        {
            "category": r[0],
            "metric": r[1],
            "threshold": float(r[2]) if r[2] is not None else None,
            "comparator": r[3],
            "cure_period_days": r[4],
            "source_chunk_id": r[5],
            "excerpt": r[6],
        }
        for r in rows
    ]
    return json.dumps(results, indent=2)

@mcp.tool()
def traverse_entity_graph(deal_id: str = "DEAL-001-CLO") -> str:
    """Traverses multi-hop corporate subsidiary, M&A target, and cross-default graph edges for a deal."""
    # Map DEAL-001-CLO -> NODE-P-001
    parts = deal_id.split("-")
    num_tag = parts[1] if len(parts) > 1 and parts[1].isdigit() else "001"
    root_entity_id = f"NODE-P-{num_tag}"

    query = """
    WITH RECURSIVE org_graph AS (
        SELECT
            e.source_id,
            n1.entity_name AS source_name,
            e.relation_type,
            e.target_id,
            n2.entity_name AS target_name,
            n2.is_restricted_subsidiary,
            e.exposure_usd_millions,
            1 AS hop
        FROM entity_edges e
        JOIN entity_nodes n1 ON e.source_id = n1.node_id
        JOIN entity_nodes n2 ON e.target_id = n2.node_id
        WHERE e.source_id = %s

        UNION ALL

        SELECT
            e.source_id,
            n1.entity_name,
            e.relation_type,
            e.target_id,
            n2.entity_name,
            n2.is_restricted_subsidiary,
            e.exposure_usd_millions,
            g.hop + 1
        FROM entity_edges e
        JOIN org_graph g ON e.source_id = g.target_id
        JOIN entity_nodes n1 ON e.source_id = n1.node_id
        JOIN entity_nodes n2 ON e.target_id = n2.node_id
        WHERE 5 > g.hop
    )
    SELECT * FROM org_graph ORDER BY hop, source_id;
    """
    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (root_entity_id,))
            rows = cur.fetchall()

    edges = [
        {
            "hop": r[7],
            "from": f"{r[1]} ({r[0]})",
            "relation": r[2],
            "to": f"{r[4]} ({r[3]})",
            "is_restricted_sub": r[5],
            "exposure_usd_millions": float(r[6]),
        }
        for r in rows
    ]
    return json.dumps(edges, indent=2)

@mcp.tool()
def evaluate_proforma_leverage(
    deal_id: str,
    current_net_debt_m: float,
    target_assumed_debt_m: float,
    proforma_ebitda_m: float,
) -> str:
    """Deterministically calculates pro-forma Net Leverage Ratio against the credit facility covenant."""
    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT threshold_value, comparator, cure_period_days
                FROM covenant_terms
                WHERE deal_id = %s
                LIMIT 1;
                """,
                (deal_id,),
            )
            row = cur.fetchone()

    max_ratio = float(row[0]) if row else 3.50
    cure_days = int(row[2]) if row else 30
    total_debt = current_net_debt_m + target_assumed_debt_m
    proforma_ratio = round(total_debt / proforma_ebitda_m, 3)
    breached = proforma_ratio > max_ratio

    return json.dumps(
        {
            "deal_id": deal_id,
            "total_proforma_net_debt_m": total_debt,
            "proforma_ebitda_m": proforma_ebitda_m,
            "proforma_leverage_ratio": proforma_ratio,
            "covenant_max_ratio": max_ratio,
            "covenant_breached": breached,
            "headroom_or_excess": round(max_ratio - proforma_ratio, 3),
            "cure_period_days": cure_days,
        },
        indent=2,
    )

if __name__ == "__main__":
    mcp.run()
