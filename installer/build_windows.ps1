$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$spec = Join-Path $projectRoot "LifeBalanceAI.spec"
$iss = Join-Path $PSScriptRoot "LifeBalanceAI.iss"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Proje sanal ortamı bulunamadı: $python"
}

Push-Location $projectRoot
try {
    & $python "installer\create_icon.py"
    if ($LASTEXITCODE -ne 0) { throw "ICO üretimi başarısız." }

    & $python -m PyInstaller --noconfirm --clean $spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build başarısız." }

    $isccCandidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe")
    )
    $iscc = $isccCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    if (-not $iscc) {
        $command = Get-Command ISCC.exe -ErrorAction SilentlyContinue
        if ($command) { $iscc = $command.Source }
    }
    if (-not $iscc) {
        throw "Inno Setup 6 bulunamadı. Resmi kurulum: winget install --id JRSoftware.InnoSetup --exact"
    }

    & $iscc $iss
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup build başarısız." }
}
finally {
    Pop-Location
}

Write-Host "EXE: $projectRoot\dist\LifeBalance AI\LifeBalance AI.exe"
Write-Host "Setup: $projectRoot\release\LifeBalanceAI_Setup_v1.0.0.exe"
