import time
from pathlib import Path
import httpx

SEC_HEADERS = {
    "User-Agent": "AIStackPortfolioDiligence research@aistack-portfolio.local",
    "Accept-Encoding": "gzip, deflate",
}

RAW_DIR = Path("data/raw_filings")


def fetch_latest_filing(cik: str, form_type: str = "8-K", max_docs: int = 1) -> list[Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    padded_cik = cik.zfill(10)

    submissions_url = "https://" + "/".join(["data.sec.gov", "submissions", f"CIK{padded_cik}.json"])
    print(f"Querying SEC index: {submissions_url}")

    saved_files: list[Path] = []
    with httpx.Client(headers=SEC_HEADERS, timeout=30.0, follow_redirects=True) as client:
        resp = client.get(submissions_url)
        resp.raise_for_status()
        data = resp.json()

        company_name = data.get("name", padded_cik).replace(" ", "_").replace("/", "_")
        recent = data["filings"]["recent"]

        count = 0
        for idx, form in enumerate(recent["form"]):
            if form == form_type:
                accession = recent["accessionNumber"][idx].replace("-", "")
                primary_doc = recent["primaryDocument"][idx]
                filing_date = recent["filingDate"][idx]

                doc_url = "https://" + "/".join(
                    ["www.sec.gov", "Archives", "edgar", "data", str(int(cik)), accession, primary_doc]
                )
                print(f"Downloading {company_name} {form} ({filing_date}) -> {doc_url}")

                time.sleep(0.2)
                doc_resp = client.get(doc_url)
                doc_resp.raise_for_status()

                out_name = f"{company_name}_{form}_{filing_date}_{primary_doc}"
                out_path = RAW_DIR / out_name
                out_path.write_bytes(doc_resp.content)
                saved_files.append(out_path)

                count += 1
                if count >= max_docs:
                    break

    return saved_files


if __name__ == "__main__":
    files = fetch_latest_filing(cik="0000789019", form_type="8-K", max_docs=1)
    for f in files:
        print(f"Saved: {f} ({f.stat().st_size:,} bytes)")
