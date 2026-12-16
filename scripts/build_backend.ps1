$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Push-Location $RootDir

try {
    $PyInstaller = Join-Path $RootDir ".venv\Scripts\pyinstaller.exe"
    if (-not (Test-Path $PyInstaller)) {
        throw "PyInstaller not found at $PyInstaller. Install it in .venv first."
    }

    $StageDist = Join-Path $RootDir "frontend\resources-backend-stage"
    $TargetDir = Join-Path $RootDir "frontend\resources-backend"
    $WorkDir = Join-Path $RootDir "build\pyinstaller"
    $SpecDir = Join-Path $RootDir "build"

    if (Test-Path $StageDist) { Remove-Item -Recurse -Force $StageDist }
    if (Test-Path $TargetDir) { Remove-Item -Recurse -Force $TargetDir }
    if (-not (Test-Path $SpecDir)) { New-Item -ItemType Directory -Path $SpecDir | Out-Null }

    $ArgsList = @(
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name", "jarvis-backend",
        "--specpath", $SpecDir,
        "--workpath", $WorkDir,
        "--distpath", $StageDist,
        "--paths", (Join-Path $RootDir "backend"),
        "--collect-submodules", "ai_engine",
        "--collect-submodules", "api",
        "--collect-submodules", "automation",
        "--collect-submodules", "core",
        "--collect-submodules", "memory",
        "--collect-submodules", "productivity",
        "--collect-submodules", "security",
        "--collect-submodules", "vision",
        "--collect-submodules", "voice",
        "--hidden-import", "main",
        "--hidden-import", "config",
        "--hidden-import", "container",
        "--hidden-import", "runtime_checks",
        "--hidden-import", "uvicorn.logging",
        "--hidden-import", "uvicorn.loops.auto",
        "--hidden-import", "uvicorn.protocols.http.auto",
        "--hidden-import", "uvicorn.protocols.http.h11_impl",
        "--hidden-import", "uvicorn.protocols.websockets.auto",
        "--hidden-import", "uvicorn.protocols.websockets.websockets_impl",
        "--hidden-import", "uvicorn.lifespan.on",
        "--hidden-import", "aiosqlite",
        "--hidden-import", "sqlalchemy.dialects.sqlite",
        "--hidden-import", "win32com.client",
        "--hidden-import", "pythoncom",
        "--hidden-import", "pywintypes",
        "--collect-all", "vosk",
        "--collect-all", "onnxruntime",
        "--collect-all", "certifi",
        "--collect-data", "winotify",
        "--collect-binaries", "sounddevice",
        "--exclude-module", "pytest",
        "--exclude-module", "ruff",
        (Join-Path $RootDir "backend\server_entry.py")
    )

    Write-Host "Building packaged Python backend via PyInstaller..."
    & $PyInstaller @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }

    $BuiltFolder = Join-Path $StageDist "jarvis-backend"
    if (-not (Test-Path (Join-Path $BuiltFolder "jarvis-backend.exe"))) {
        throw "Expected executable not produced at $BuiltFolder\jarvis-backend.exe"
    }

    Move-Item -Path $BuiltFolder -Destination $TargetDir
    Remove-Item -Recurse -Force $StageDist -ErrorAction SilentlyContinue
    Write-Host "Packaged backend ready at: $TargetDir\jarvis-backend.exe"
}
finally {
    Pop-Location
}
