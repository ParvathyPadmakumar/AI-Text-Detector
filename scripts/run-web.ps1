$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\web")
npm install
npm run dev
