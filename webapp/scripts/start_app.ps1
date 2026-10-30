# Start CorneaScope (API + built PWA on one port).
#   Laptop only (default, safest):  start_app.ps1
#   Trusted LAN demo (phone):        start_app.ps1 -Lan
#   LAN with HTTPS (needs cert/key): start_app.ps1 -Lan -CertFile cert.pem -KeyFile key.pem
param([switch]$Lan, [int]$Port = 8000, [string]$CertFile = "", [string]$KeyFile = "")
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
$Py = Join-Path $Root ".venv_app\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Run webapp\scripts\setup_app.ps1 first." }
if (-not (Test-Path (Join-Path $Root "webapp\frontend\dist\index.html"))) { throw "Frontend not built: cd webapp\frontend; npm run build" }

$HostAddr = "127.0.0.1"
if ($Lan) {
  $HostAddr = "0.0.0.0"
  $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' } | Select-Object -ExpandProperty IPAddress
  Write-Host "LAN MODE - reachable by devices on this network. Use only on a trusted private network." -ForegroundColor Yellow
  $scheme = if ($CertFile) { "https" } else { "http" }
  foreach ($ip in $ips) { Write-Host "  Phone URL: ${scheme}://${ip}:$Port" -ForegroundColor Cyan }
} else {
  Write-Host "Open http://127.0.0.1:$Port on this laptop." -ForegroundColor Cyan
}
$uvArgs = @("-m", "uvicorn", "corneascope_server.main:create_app", "--factory", "--app-dir", (Join-Path $Root "webapp\backend"), "--host", $HostAddr, "--port", "$Port", "--no-server-header")
if ($CertFile -and $KeyFile) { $uvArgs += @("--ssl-certfile", $CertFile, "--ssl-keyfile", $KeyFile) }
& $Py @uvArgs
