Write-Host "=== Step 1: Indexing SEC Filing into Hybrid Postgres + Qdrant ===" -ForegroundColor Cyan
uv run python -m src.storage.hybrid_store

Write-Host "`n=== Step 2: Running LangGraph M&A Diligence + Human-in-the-Loop + DeepEval Audit ===" -ForegroundColor Cyan
uv run python -m src.evals.faithfulness_audit

Write-Host "`nDemo complete! View full OpenTelemetry traces at http://localhost:6006" -ForegroundColor Green
