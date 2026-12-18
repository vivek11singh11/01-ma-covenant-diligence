.PHONY: demo ingest eval

ingest:
uv run python -m src.ingestion.edgar_fetcher
uv run python -m src.ingestion.docling_parser
uv run python -m src.storage.hybrid_store

eval:
uv run python -m src.evals.faithfulness_audit

demo:
uv run python -m src.storage.hybrid_store
uv run python -m src.evals.faithfulness_audit

ui:
	PYTHONPATH=. uv run streamlit run src/ma_covenant_diligence/ui.py

