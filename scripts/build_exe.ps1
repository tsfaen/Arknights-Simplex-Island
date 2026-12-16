<#
.SYNOPSIS
    Builds the standalone SimplexIsland.exe GUI executable using PyInstaller.
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    $PyExe = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    if (-not (Test-Path $PyExe)) {
        $PyExe = "python"
    }

    & $PyExe -m PyInstaller `
        --noconfirm `
        --clean `
        --onefile `
        --windowed `
        --name "SimplexIsland" `
        --icon "assets/closure.ico" `
        --collect-all ortools `
        --add-data "config/base_config.json;config" `
        --add-data "data/operators_base_skills.json;data" `
        --add-data "assets/closure.ico;assets" `
        --add-data "assets/closure.png;assets" `
        gui_app.py

    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }

    Copy-Item -Force "dist\SimplexIsland.exe" "SimplexIsland.exe"
    Write-Host "Successfully built: $(Join-Path $ProjectRoot 'SimplexIsland.exe')"
}
finally {
    Pop-Location
}
