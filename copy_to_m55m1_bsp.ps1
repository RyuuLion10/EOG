param(
    [string]$ProjectRoot = "C:\Users\User\Desktop\ML_M55M1_SampleCode\M55M1BSP-3.01.003\SampleCode\MachineLearning\NN_ModelInference"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$TargetDir = Join-Path $ProjectRoot "EOG_Integration"
$TargetIncludeDir = Join-Path $TargetDir "include"
$TargetSourceDir = Join-Path $TargetDir "src"

New-Item -ItemType Directory -Force -Path $TargetIncludeDir | Out-Null
New-Item -ItemType Directory -Force -Path $TargetSourceDir | Out-Null

Copy-Item (Join-Path $RepoRoot "board_m55m1\eog_board_inference.h") $TargetIncludeDir -Force
Copy-Item (Join-Path $RepoRoot "artifacts_m55_u55_256\eog_model_ethosu_u55_256_data.h") $TargetIncludeDir -Force
Copy-Item (Join-Path $RepoRoot "board_m55m1\eog_board_inference.cc") $TargetSourceDir -Force
Copy-Item (Join-Path $RepoRoot "board_m55m1\main.cc") $TargetSourceDir -Force
Copy-Item (Join-Path $RepoRoot "artifacts_m55_u55_256\eog_model_ethosu_u55_256_data.cc") $TargetSourceDir -Force

Write-Host "Copied integration files to $TargetDir"
Write-Host "Add these files to your Keil project and verify include paths."
