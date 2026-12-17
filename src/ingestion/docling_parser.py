import json
from pathlib import Path
from docling.document_converter import DocumentConverter

PARSED_DIR = Path("data/parsed")


def parse_filing_with_docling(file_path: Path, chunk_size: int = 1500, overlap: int = 200) -> Path:
    """
    Parses a raw SEC filing (HTML or PDF) with Docling into structured Markdown + overlapping
    clause chunks with metadata, saving the result as JSON in data/parsed/.
    """
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Parsing with Docling: {file_path.name} ...")

    converter = DocumentConverter()
    result = converter.convert(str(file_path))
    full_markdown = result.document.export_to_markdown()

    table_count = len(getattr(result.document, "tables", []))

    chunks = []
    start = 0
    chunk_idx = 0
    text_len = len(full_markdown)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_text = full_markdown[start:end].strip()
        if chunk_text:
            chunks.append(
                {
                    "chunk_id": f"{file_path.stem}_chunk_{chunk_idx}",
                    "source_file": file_path.name,
                    "chunk_index": chunk_idx,
                    "text": chunk_text,
                }
            )
            chunk_idx += 1
        start += chunk_size - overlap

    payload = {
        "source_file": file_path.name,
        "total_chars": text_len,
        "tables_detected": table_count,
        "total_chunks": len(chunks),
        "full_markdown": full_markdown,
        "chunks": chunks,
    }

    out_path = PARSED_DIR / f"{file_path.stem}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Parsed {len(chunks)} chunks ({table_count} tables) -> {out_path}")
    return out_path


if __name__ == "__main__":
    raw_files = sorted(Path("data/raw_filings").glob("*.*"))
    if not raw_files:
        raise FileNotFoundError("No files found in data/raw_filings. Run edgar_fetcher.py first.")
    parse_filing_with_docling(raw_files[0])
