param(
    [switch]$WithExportTools
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$python312 = $null
try {
    $pyList = py -0p 2>$null
    foreach ($line in $pyList) {
        if ($line -match '3\.12' -and $line -match '([A-Z]:\\.*python\.exe)') {
            $python312 = $Matches[1]
            break
        }
    }
} catch {
}

if (-not $python312) {
    throw "Python 3.12 not found. Please install Python 3.12 first."
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $python312 -m venv .venv
}

$venvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

& $venvPython -m pip install --upgrade pip wheel "setuptools<82"
& $venvPython -m pip install -r requirements-core.txt

if ($WithExportTools) {
    & $venvPython -m pip install --only-binary=:all: ethos-u-vela==5.0.0
    & $venvPython -m pip install tensorflow==2.21.0
}

Write-Host ""
Write-Host "Environment is ready."
Write-Host "Activate with:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host ""
Write-Host "Quick test:"
Write-Host "  python predict_cnn.py --ch1-file data\CH1_right_1_1_500Hz.txt --ch2-file data\CH2_right_1_1_500Hz.txt --pretty"
