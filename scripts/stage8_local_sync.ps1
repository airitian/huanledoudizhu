# Stage8 local sync v2: deploy pinned commit in an independent dir,
# reference private material subdirs read-only via junctions only where
# missing, never overwrite/delete the original project or tracked logs.
param(
  [string]$Orig = "C:\Users\Administrator\Documents\ChatGPT\ai斗地主\project",
  [string]$Dest = "C:\Users\Administrator\Documents\ChatGPT\ai斗地主\project-stage8",
  [Parameter(Mandatory=$true)][string]$PinCommit,
  [string]$OfficialSrc = "C:\Users\Administrator\Documents\ChatGPT\ai斗地主\douzero_official"
)
$ErrorActionPreference = "Stop"
function Invoke-Checked($Name, $Script) {
  & $Script
  if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE" }
}
if (-not (Test-Path $Dest)) {
  Invoke-Checked "git clone" { git clone https://github.com/airitian/huanledoudizhu.git $Dest }
}
Invoke-Checked "git fetch" { git -C $Dest fetch origin }
Invoke-Checked "git checkout pin" { git -C $Dest checkout $PinCommit }
$actual = git -C $Dest rev-parse HEAD
if ($actual -ne $PinCommit) { throw "pinned commit mismatch: $actual" }
# Private subdirs: junction only if missing in Dest and present in Orig.
# Tracked logs/ content (176 files) is preserved untouched.
$private = @("single_20261220_115603","single_20261220_115728",
  "single_20261220_120408","single_20261220_120510","single_20261220_121000",
  "single_20261220_121758","single_20261220_124415","single_20261220_125214",
  "single_20261220_131919","single_20261220_144244","single_20261220_215657",
  "single_20261220_222910","single_20261220_223844",
  "accuracy_review","strategy_review","calib4")
foreach ($sub in $private) {
  $target = Join-Path $Dest "logs\$sub"
  $source = Join-Path $Orig "logs\$sub"
  if (Test-Path $target) { Write-Host "exists, skip: logs\$sub"; continue }
  if (-not (Test-Path $source)) { Write-Warning "missing private material: $source"; continue }
  New-Item -ItemType Junction -Path $target -Target $source | Out-Null
  Write-Host "junction (read-only use): logs\$sub -> $source"
}
# Private single_*.jpg files at logs root (pressure test)
Get-ChildItem "$Orig\logs\single_20261220_*.jpg" -ErrorAction SilentlyContinue | ForEach-Object {
  $t = Join-Path $Dest "logs\$($_.Name)"
  if (-not (Test-Path $t)) { New-Item -ItemType HardLink -Path $t -Target $_.FullName | Out-Null }
}
# Verify private material is not tracked
$tracked = git -C $Dest ls-files logs | Where-Object { $_ -match "single_|accuracy_review|strategy_review" }
if ($tracked) { throw "private material tracked by git: $tracked" }
$env:DOUZERO_OFFICIAL_SRC = $OfficialSrc
$offCommit = git -C $OfficialSrc rev-parse HEAD
if ($offCommit -ne "718a5c920bf3361e34178a38f3b80458e176b351") { throw "official source commit mismatch: $offCommit" }
Set-Location $Dest
if (-not (Test-Path ".venv")) { Invoke-Checked "venv" { python -m venv .venv } }
Invoke-Checked "pip" { .\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-yolo.txt }
Invoke-Checked "prepare_assets" { .\.venv\Scripts\python -m scripts.prepare_assets --vision }
.\.venv\Scripts\python -m pytest -q -rs --junitxml=stage8_test_results.xml 2>&1 |
  Tee-Object stage8_test_output.txt
if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }
Write-Host "== strategy config =="
Get-Content config\strategy.yaml
Write-Host "== model hashes =="
Get-FileHash models\douzero_official\douzero_WP\*.ckpt, models\yolo_cards_15.pt -Algorithm SHA256
Write-Host "pinned commit: $actual"
