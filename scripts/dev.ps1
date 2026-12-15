# Launch JARVIS AI 3.0 in Electron + Vite development mode (Electron manages FastAPI startup)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $Root "frontend")
npm run electron:dev
