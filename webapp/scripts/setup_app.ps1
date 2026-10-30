# CorneaScope one-time setup (Windows PowerShell). Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File E:\cornea\webapp\scripts\setup_app.ps1
# Creates the project-local backend venv (.venv_app), installs pinned dependencies, installs and
# builds the frontend, and creates webapp\backend\.env with RANDOM passwords if it does not exist.
# Nothing is installed globally.
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
$Venv = Join-Path $Root ".venv_app"
$Py = Join-Path $Venv "Scripts\python.exe"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv is required (https://docs.astral.sh/uv/). It installs Python packages into the project venv only." }
if (-not (Test-Path $Py)) { uv venv --python 3.12 $Venv }
uv pip install --python $Py -r (Join-Path $Root "webapp\backend\requirements.txt") --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match

$Env = Join-Path $Root "webapp\backend\.env"
if (-not (Test-Path $Env)) {
  function New-Secret { $b = New-Object byte[] 18; [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b); [Convert]::ToBase64String($b).Replace("+","x").Replace("/","y").TrimEnd("=") }
  $a = New-Secret; $o = New-Secret; $v = New-Secret
  $content = (Get-Content (Join-Path $Root "webapp\backend\.env.example") -Raw)
  $content = $content.Replace("CS_ADMIN_PASSWORD=", "CS_ADMIN_PASSWORD=$a").Replace("CS_OPERATOR_PASSWORD=", "CS_OPERATOR_PASSWORD=$o").Replace("CS_VIEWER_PASSWORD=", "CS_VIEWER_PASSWORD=$v")
  Set-Content -Path $Env -Value $content -Encoding UTF8
  Write-Host "Created $Env with random passwords:" -ForegroundColor Green
  Write-Host "  admin    / $a`n  operator / $o`n  viewer   / $v"
  Write-Host "Keep them private; they are only stored in that git-ignored file." -ForegroundColor Yellow
} else { Write-Host "$Env already exists; leaving credentials unchanged." }

Push-Location (Join-Path $Root "webapp\frontend")
try { npm install --no-audit --no-fund; npm run build } finally { Pop-Location }
Write-Host "Setup complete. Start with: powershell -ExecutionPolicy Bypass -File $Root\webapp\scripts\start_app.ps1" -ForegroundColor Green
