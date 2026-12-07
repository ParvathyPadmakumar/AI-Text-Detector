$ErrorActionPreference = "Stop"
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -e .
& .\.venv\Scripts\python.exe -m spacy download en_core_web_sm
Write-Host "Environment ready. Activate with .\.venv\Scripts\Activate.ps1"
