# Build the self-contained Nucleus HPC bundle (run on the Windows workstation; nothing is uploaded).
#   powershell -ExecutionPolicy Bypass -File scripts\hpc\make_nucleus_hpc_bundle.ps1
# Output: hpc_bundle\cornea_nucleus_hpc_bundle.zip (+ .sha256). Entry names use '/' so `unzip` works on Linux
# (Windows PowerShell 5 Compress-Archive writes '\' separators, which break on the cluster).
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
$OutDir = Join-Path $Root "hpc_bundle"
New-Item -ItemType Directory -Force $OutDir | Out-Null
$Zip = Join-Path $OutDir "cornea_nucleus_hpc_bundle.zip"
if (Test-Path $Zip) { Remove-Item $Zip -Force }

$include = @(
  "src", "scripts", "tests", "configs", "docs", "pyproject.toml", "README.md", "requirements.txt", "requirements-nucleus.txt",
  "datasets\README.md", "datasets\archive", "datasets\Nucleus",
  "datasets\my ref\DeekshaNaik_H1_JPG\Nucleus", "datasets\my ref\DeekshaNaik_H1_JPG\file_list.txt",
  "exports\_verify_extract\cornea_hpc_pilot_export\checkpoint"
)
$exclude = '\\(__pycache__|augmented|\.pytest_cache)\\|\.pyc$'
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$archive = [System.IO.Compression.ZipFile]::Open($Zip, [System.IO.Compression.ZipArchiveMode]::Create)
$count = 0
try {
  foreach ($item in $include) {
    $path = Join-Path $Root $item
    if (-not (Test-Path $path)) { Write-Warning "missing: $item"; continue }
    $files = if ((Get-Item $path).PSIsContainer) { Get-ChildItem $path -Recurse -File } else { Get-Item $path }
    foreach ($f in $files) {
      if ($f.FullName -match $exclude) { continue }
      $entry = "cornea_nucleus/" + $f.FullName.Substring($Root.Length + 1).Replace("\", "/")
      [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $f.FullName, $entry, [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
      $count++
    }
  }
  # torchvision ImageNet weights (compute nodes are usually offline) -> hpc_cache/torch/hub/checkpoints
  $tw = Join-Path $env:USERPROFILE ".cache\torch\hub\checkpoints"
  foreach ($w in @("resnet18-f37072fd.pth", "efficientnet_b0_rwightman-7f5810bc.pth", "mobilenet_v3_large-5c1a4163.pth")) {
    $src = Join-Path $tw $w
    if (Test-Path $src) {
      [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $src, "cornea_nucleus/hpc_cache/torch/hub/checkpoints/$w", [System.IO.Compression.CompressionLevel]::NoCompression) | Out-Null
      $count++
    } else { Write-Warning "torchvision weight not cached locally: $w (run the local benchmark once first)" }
  }
} finally { $archive.Dispose() }
$hash = (Get-FileHash $Zip -Algorithm SHA256).Hash.ToLower()
"$hash  cornea_nucleus_hpc_bundle.zip" | Set-Content -Encoding ascii "$Zip.sha256"
Write-Host ("Bundle: {0} ({1} files, {2:N1} MB)" -f $Zip, $count, ((Get-Item $Zip).Length / 1MB)) -ForegroundColor Green
Write-Host "SHA-256: $hash"
Write-Host "Next (see docs\HPC_NUCLEUS_RUNBOOK.md): scp the ZIP to the cluster, unzip, setup env, preflight, submit."
