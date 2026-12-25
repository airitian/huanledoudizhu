# Stage8 local sync: deploy audit-v2 in an independent dir, reuse private
# logs/calibration from the original project, run full tests.
# Does not overwrite the original project, screenshots, logs or models.
$ErrorActionPreference = "Stop"
$Orig = "C:\Users\Administrator\Documents\ChatGPT\ai斗地主\project"
$Dest = "C:\Users\Administrator\Documents\ChatGPT\ai斗地主\project-audit-v2"
if (-not (Test-Path $Dest)) {
  git clone --branch optimize/douzero-audit-v2 https://github.com/airitian/huanledoudizhu.git $Dest
} else {
  git -C $Dest fetch origin optimize/douzero-audit-v2
  git -C $Dest checkout optimize/douzero-audit-v2
  git -C $Dest pull --ff-only
}
# Reuse private material via junction (no copy, no upload; .gitignore covers logs/)
if (-not (Test-Path "$Dest\logs")) {
  New-Item -ItemType Junction -Path "$Dest\logs" -Target "$Orig\logs" | Out-Null
}
Set-Location $Dest
if (-not (Test-Path ".venv")) { python -m venv .venv }
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-yolo.txt
.\.venv\Scripts\python -m scripts.prepare_assets --vision
.\.venv\Scripts\python -m pytest -q -rs 2>&1 | Tee-Object stage8_test_output.txt
Select-String -Path config\strategy.yaml -Pattern "call_threshold|rob_threshold|rerob_threshold|teammate_protection|exit_guard|partner_last_card|pressure_review|cover_finish|bomb_control|two_turn_finish"
Get-FileHash models\douzero_official\douzero_WP\*.ckpt -Algorithm SHA256
