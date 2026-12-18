import random
import psycopg
from src.storage.hybrid_store import PG_DSN, init_postgres_schema

INDUSTRIES = [
    ("Cloud & AI Infrastructure", ["Azure Cloud Holdings", "Nebula Compute Corp", "Stratos Data Centers", "Hyperion GPU Systems", "CoreWeave Infrastructure", "Vanguard Cloud Ops", "Aether AI Hosting", "Kestrel Silicon Cloud", "Nimbus Edge Networks", "Vertex Compute Group", "Titan Server REIT", "Orion AI Fabrics", "Pulse Colocation Inc", "Atlas Sovereign Cloud", "Zenith BareMetal"]),
    ("Healthcare & Life Sciences", ["Aegis BioPharma", "Meridian Medical Devices", "Vitas Clinical Labs", "Helios Oncology Therapeutics", "CuraHealth Hospital Group", "Novus Diagnostics", "Solstice Surgical Systems", "BioVantage Genomics", "Apex Specialty Pharmacy", "MedCore Ambulatory", "OmniCare Health Networks", "Ascend Biotech Holdings", "Lumina MedTech", "Trinity Rehab Centers", "harbor Life Sciences"]),
    ("Advanced Manufacturing", ["Precision Aerospace Dynamics", "Apex Industrial Robotics", "Vulcan Heavy Metallurgy", "Kinetics Automation Corp", "Sterling Defense Systems", "Titan Turbine Works", "Monarch Semiconductor Tooling", "Forge Additive Mfg", "Vector Fluid Controls", "Ironclad Rail & Transit", "Nexus Battery Gigafactory", "Delta Precision Optics", "Summit Packaging Group", "Cobalt Specialty Alloys"]),
    ("Energy & Grid Transition", ["Helios Solar & Storage", "Boreal Offshore Wind", "GridScale Transmission LLC", "TerraVolt Hydrogen Systems", "Midstream Energy Partners", "Apex LNG Terminals", "Canyon Geothermal Corp", "Vanguard Smart Meters", "Horizon Biofuels Inc", "NorthStar Power Generation", "Keystone Pipeline Holdings", "Solaria Utility Infrastructure", "Edison Microgrids", "Pacifica Renewables"]),
    ("FinTech & Payments", ["PayStream Global Clearing", "LedgerCore Banking Tech", "Nexus Merchant Acquiring", "Veritas Cross-Border FX", "Aurelia Wealth Platforms", "Shield Fraud Analytics", "Pulse Card Issuing", "Strata Treasury Systems", "OmniPay B2B Networks", "CapitalFlow Trade Finance", "Quantix Risk Engines", "BridgePoint Custody", "FinEdge Core Systems", "ClearSettle Liquidity"]),
    ("Enterprise Software", ["Synthetix ERP Cloud", "Sentinel Cyber Defense", "DataForge Lakehouse", "WorkFlow AI Copilots", "OmniCRM Enterprise", "VaultSec Identity Systems", "MetricPulse Observability", "DocuFlow LegalTech", "ChainSight Supply SaaS", "FinPlan FP&A Cloud", "TalentGrid HR Systems", "DevOps Scale Platforms", "CollabSphere SaaS", "InsightBI Analytics"]),
    ("Global Logistics & Supply", ["Atlas Maritime Freight", "Velocity Cold Chain", "Meridian Intermodal Rail", "Apex Air Cargo Holdings", "HarborPort Terminal Ops", "TransGlobal 3PL Logistics", "SwiftFleet EV Delivery", "Nexus Customs Brokerage", "Continental Freight Lines", "Polaris Warehousing REIT", "Vanguard Bulk Carriers", "Pacific Container Lines", "EuroRail Express", "Summit Fulfillment Ops"]),
]

def seed_100_contracts() -> int:
    init_postgres_schema()
    random.seed(42)

    ddl_upgrade = """
    CREATE TABLE IF NOT EXISTS credit_portfolio (
        deal_id TEXT PRIMARY KEY,
        borrower TEXT NOT NULL,
        industry TEXT NOT NULL,
        credit_rating TEXT NOT NULL,
        facility_type TEXT NOT NULL,
        facility_size_m NUMERIC NOT NULL,
        current_net_debt_m NUMERIC NOT NULL,
        target_assumed_debt_m NUMERIC NOT NULL,
        ebitda_m NUMERIC NOT NULL,
        max_leverage_ratio NUMERIC NOT NULL,
        proforma_leverage_ratio NUMERIC NOT NULL,
        headroom NUMERIC NOT NULL,
        status TEXT NOT NULL,
        cure_period_days INT NOT NULL,
        source_chunk_id TEXT NOT NULL
    );
    """

    contracts = []
    covenant_rows = []
    node_rows = []
    edge_rows = []

    deal_counter = 1
    for industry, companies in INDUSTRIES:
        for comp in companies:
            if deal_counter > 100:
                break
            deal_id = f"DEAL-{deal_counter:03d}-{industry[:3].upper()}"
            rating = random.choice(["BBB+", "BBB", "BBB-", "BB+", "BB", "BB-", "B+"])
            fac_type = random.choice(["Term Loan B", "Revolving Credit Facility", "Senior Secured Notes", "Acquisition Bridge Loan"])
            fac_size = round(random.uniform(450, 8500), 0)
            ebitda = round(random.uniform(180, 3200), 1)

            # Create realistic mix: ~62% Compliant, ~20% Watchlist, ~18% Breached
            bucket = deal_counter % 10
            max_lev = random.choice([3.50, 3.75, 4.00, 4.25, 4.50])
            if bucket in (1, 2):
                # Breached via M&A assumed debt
                target_ratio = round(max_lev + random.uniform(0.15, 0.85), 3)
            elif bucket in (3, 4):
                # Watchlist (tight headroom within 0.25x)
                target_ratio = round(max_lev - random.uniform(0.05, 0.24), 3)
            else:
                # Healthy compliant headroom
                target_ratio = round(max_lev - random.uniform(0.45, 1.65), 3)

            total_proforma_debt = round(target_ratio * ebitda, 1)
            assumed_debt = round(total_proforma_debt * random.uniform(0.12, 0.30), 1)
            current_debt = round(total_proforma_debt - assumed_debt, 1)
            headroom = round(max_lev - target_ratio, 3)

            if 0 > headroom:
                status = "BREACHED"
            elif 0.25 >= headroom:
                status = "WATCHLIST"
            else:
                status = "COMPLIANT"

            cure_days = random.choice([15, 30, 30, 45])
            chunk_ref = f"MICROSOFT_CORP_8-K_2026-12-09_d189247d8k_chunk_{deal_counter % 10}"

            contracts.append(
                (
                    deal_id, comp, industry, rating, fac_type, fac_size,
                    current_debt, assumed_debt, ebitda, max_lev, target_ratio,
                    headroom, status, cure_days, chunk_ref
                )
            )
            covenant_rows.append(
                (
                    deal_id, comp, "Financial Maintenance", "Max Consolidated Net Leverage Ratio",
                    max_lev, "MAX_RATIO", cure_days, chunk_ref,
                    f"{comp} Consolidated Net Indebtedness to EBITDA shall not exceed {max_lev:.2f}x."
                )
            )

            parent_id = f"NODE-P-{deal_counter:03d}"
            target_id = f"NODE-T-{deal_counter:03d}"
            fac_node_id = f"NODE-F-{deal_counter:03d}"
            node_rows.extend([
                (parent_id, comp, "Parent Borrower", "Delaware, USA", True),
                (target_id, f"{comp.split()[0]} Acquisition Target LLC", "M&A Target Subsidiary", "Delaware, USA", False),
                (fac_node_id, f"${fac_size:,.0f}M {fac_type}", "Senior Credit Facility", "New York Law", True),
            ])
            edge_rows.extend([
                (parent_id, fac_node_id, "PRIMARY_OBLIGOR", fac_size),
                (parent_id, target_id, "PROPOSED_MERGER_ACQUISITION", assumed_debt),
                (target_id, fac_node_id, "CROSS_DEFAULT_ASSUMED_DEBT", round(assumed_debt * 0.65, 1)),
            ])
            deal_counter += 1

    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl_upgrade)
            cur.execute("DELETE FROM credit_portfolio;")
            cur.execute("DELETE FROM covenant_terms;")
            cur.execute("DELETE FROM entity_edges;")
            cur.execute("DELETE FROM entity_nodes;")

            cur.executemany(
                """
                INSERT INTO credit_portfolio (
                    deal_id, borrower, industry, credit_rating, facility_type, facility_size_m,
                    current_net_debt_m, target_assumed_debt_m, ebitda_m, max_leverage_ratio,
                    proforma_leverage_ratio, headroom, status, cure_period_days, source_chunk_id
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                contracts,
            )
            cur.executemany(
                """
                INSERT INTO covenant_terms (
                    deal_id, borrower, covenant_category, metric_name, threshold_value,
                    comparator, cure_period_days, source_chunk_id, raw_excerpt
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                covenant_rows,
            )
            cur.executemany(
                """
                INSERT INTO entity_nodes (node_id, entity_name, entity_type, jurisdiction, is_restricted_subsidiary)
                VALUES (%s,%s,%s,%s,%s)
                """,
                node_rows,
            )
            cur.executemany(
                """
                INSERT INTO entity_edges (source_id, target_id, relation_type, exposure_usd_millions)
                VALUES (%s,%s,%s,%s)
                """,
                edge_rows,
            )
        conn.commit()

    print(f"Seeded {len(contracts)} multi-industry credit contracts, covenants, and entity graph nodes into Postgres!")
    return len(contracts)

if __name__ == "__main__":
    seed_100_contracts()
