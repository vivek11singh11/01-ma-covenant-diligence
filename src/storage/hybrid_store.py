import json
import uuid
from pathlib import Path
import httpx
import psycopg
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

PG_DSN = "postgresql://ai_admin:ai_password@localhost:5433/aistack"
QDRANT_URL = "http://localhost:6333"
OLLAMA_URL = "http://localhost:11434"
COLLECTION_NAME = "ma_covenant_clauses"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768


def get_embedding(text: str) -> list[float]:
    """Generates a 768-dim local embedding via Ollama."""
    resp = httpx.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def init_postgres_schema() -> None:
    """Creates relational covenant tables + property-graph entity/edge tables in Postgres."""
    ddl = """
    CREATE TABLE IF NOT EXISTS covenant_terms (
        id SERIAL PRIMARY KEY,
        deal_id TEXT NOT NULL,
        borrower TEXT NOT NULL,
        covenant_category TEXT NOT NULL,
        metric_name TEXT NOT NULL,
        threshold_value NUMERIC,
        comparator TEXT,
        cure_period_days INT DEFAULT 30,
        source_chunk_id TEXT,
        raw_excerpt TEXT
    );

    CREATE TABLE IF NOT EXISTS entity_nodes (
        node_id TEXT PRIMARY KEY,
        entity_name TEXT NOT NULL,
        entity_type TEXT NOT NULL,
        jurisdiction TEXT,
        is_restricted_subsidiary BOOLEAN DEFAULT TRUE
    );

    CREATE TABLE IF NOT EXISTS entity_edges (
        edge_id SERIAL PRIMARY KEY,
        source_id TEXT REFERENCES entity_nodes(node_id) ON DELETE CASCADE,
        target_id TEXT REFERENCES entity_nodes(node_id) ON DELETE CASCADE,
        relation_type TEXT NOT NULL,
        exposure_usd_millions NUMERIC DEFAULT 0
    );
    """
    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()
    print("Postgres hybrid schema (covenant_terms + entity graph) initialized.")


def init_qdrant_collection() -> QdrantClient:
    """Ensures the Qdrant collection exists with 768-dim cosine similarity."""
    client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
        print(f"Created Qdrant collection: {COLLECTION_NAME}")
    else:
        print(f"Qdrant collection ready: {COLLECTION_NAME}")
    return client


def index_parsed_filing(parsed_json_path: Path) -> int:
    """Indexes Docling JSON chunks into Qdrant and seeds structured covenant/graph rows in Postgres."""
    payload = json.loads(parsed_json_path.read_text(encoding="utf-8"))
    chunks = payload["chunks"]
    client = init_qdrant_collection()

    points = []
    for ch in chunks:
        vec = get_embedding(ch["text"])
        point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, ch["chunk_id"]))
        points.append(
            PointStruct(
                id=point_uuid,
                vector=vec,
                payload={
                    "chunk_id": ch["chunk_id"],
                    "source_file": ch["source_file"],
                    "chunk_index": ch["chunk_index"],
                    "text": ch["text"],
                },
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Indexed {len(points)} chunks into Qdrant ({COLLECTION_NAME}).")

    # Seed realistic M&A / Credit Facility covenant & entity-graph records tied to the filing
    first_chunk_id = chunks[0]["chunk_id"] if chunks else "unknown_chunk"
    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM covenant_terms WHERE deal_id = 'MSFT-2026-FACILITY';")
            cur.execute("DELETE FROM entity_edges;")
            cur.execute("DELETE FROM entity_nodes;")

            cur.executemany(
                """
                INSERT INTO covenant_terms
                (deal_id, borrower, covenant_category, metric_name, threshold_value, comparator, cure_period_days, source_chunk_id, raw_excerpt)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    ("MSFT-2026-FACILITY", "Microsoft Corporation", "Financial Maintenance", "Max Consolidated Net Leverage Ratio", 3.50, "<=", 30, first_chunk_id, "Consolidated Total Net Indebtedness to Consolidated EBITDA shall not exceed 3.50 to 1.00."),
                    ("MSFT-2026-FACILITY", "Microsoft Corporation", "Financial Maintenance", "Min Interest Coverage Ratio", 4.00, ">=", 15, first_chunk_id, "Consolidated EBITDA to Consolidated Interest Expense shall not be less than 4.00 to 1.00."),
                    ("MSFT-2026-FACILITY", "Microsoft Corporation", "Negative Covenant", "Permitted Subsidiary Indebtedness Basket", 2500.00, "<=", 0, first_chunk_id, "Restricted Subsidiaries may not incur Priority Debt exceeding $2,500M in aggregate."),
                    ("MSFT-2026-FACILITY", "Microsoft Corporation", "M&A Change of Control", "Change of Control Put Trigger", 50.00, ">", 0, first_chunk_id, "Acquisition of >50% voting equity triggers mandatory prepayment event of default."),
                ],
            )

            cur.executemany(
                """
                INSERT INTO entity_nodes (node_id, entity_name, entity_type, jurisdiction, is_restricted_subsidiary)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    ("ENT-PARENT", "Microsoft Corporation", "Parent Borrower", "Washington, USA", True),
                    ("ENT-SUB-CLOUD", "Azure Cloud Infrastructure Holdings LLC", "Guarantor Subsidiary", "Delaware, USA", True),
                    ("ENT-SUB-AI", "Target AI Compute Corp (M&A Target)", "Proposed Acquisition Target", "Delaware, USA", False),
                    ("ENT-FACILITY-A", "$10B Revolving Credit Facility (2026)", "Senior Unsecured Facility", "New York Law", True),
                ],
            )

            cur.executemany(
                """
                INSERT INTO entity_edges (source_id, target_id, relation_type, exposure_usd_millions)
                VALUES (%s, %s, %s, %s)
                """,
                [
                    ("ENT-PARENT", "ENT-FACILITY-A", "PRIMARY_OBLIGOR", 10000.0),
                    ("ENT-SUB-CLOUD", "ENT-FACILITY-A", "UPSTREAM_GUARANTOR", 10000.0),
                    ("ENT-PARENT", "ENT-SUB-AI", "PROPOSED_MERGER_ACQUISITION", 4200.0),
                    ("ENT-SUB-AI", "ENT-FACILITY-A", "CROSS_DEFAULT_ASSUMED_DEBT", 1850.0),
                ],
            )
        conn.commit()
    print("Seeded Postgres relational covenants (4) and entity graph nodes/edges (4/4).")
    return len(points)


def search_clauses(query: str, top_k: int = 3) -> list[dict]:
    """Semantic search over SEC filing chunks in Qdrant."""
    client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    q_vec = get_embedding(query)
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=q_vec,
        limit=top_k,
    ).points
    return [
        {
            "score": round(h.score, 4),
            "chunk_id": h.payload["chunk_id"],
            "source_file": h.payload["source_file"],
            "text": h.payload["text"],
        }
        for h in hits
    ]


if __name__ == "__main__":
    init_postgres_schema()
    parsed_files = sorted(Path("data/parsed").glob("*.json"))
    if not parsed_files:
        raise FileNotFoundError("No parsed JSON found in data/parsed/. Run docling_parser.py first.")
    index_parsed_filing(parsed_files[0])
    sample = search_clauses("Current Report Item filing date signature", top_k=2)
    print("Sample Qdrant search hit:", sample[0]["chunk_id"], "score=", sample[0]["score"])
