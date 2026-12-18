Write-Host "Launching Institutional Credit Portfolio & M&A Diligence Command Center..." -ForegroundColor Cyan
$env:PYTHONPATH = "."
uv run streamlit run src\ma_covenant_diligence\ui.py
