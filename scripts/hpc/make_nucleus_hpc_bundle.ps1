# Build the self-contained Nucleus HPC bundle (run on the Windows workstation; nothing is uploaded).
#   powershell -ExecutionPolicy Bypass -File scripts\hpc\make_nucleus_hpc_bundle.ps1
# Output: hpc_bundle\cornea_nucleus_hpc_bundle.zip (+ .sha256). Entry names use '/' so `unzip` works on Linux
# (Windows PowerShell 5 Compress-Archive writes '\' separators, which break on the cluster).
# Inside the zip: GIT_COMMIT (provenance without .git) and SHA256SUMS.bundle.txt (verified by hpc/nucleus stage 01).
# Pretrained weights come from hpc_cache\torch (stage them first: python hpc\nucleus\scripts\stage_checkpoints.py).
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
$OutDir = Join-Path $Root "hpc_bundle"
New-Item -ItemType Directory -Force $OutDir | Out-Null
$Zip = Join-Path $OutDir "cornea_nucleus_hpc_bundle.zip"
if (Test-Path $Zip) { Remove-Item $Zip -Force }

$include = @(
  "src", "scripts", "tests", "configs", "docs", "hpc", "pyproject.toml", "README.md", "requirements.txt", "requirements-nucleus.txt",
  "datasets\README.md", "datasets\archive", "datasets\Nucleus",
  "datasets\my ref\DeekshaNaik_H1_JPG\Nucleus", "datasets\my ref\DeekshaNaik_H1_JPG\file_list.txt",
  "exports\_verify_extract\cornea_hpc_pilot_export\checkpoint"
)
# augmented images are regenerated deterministically; logs/outputs are cluster-side only
$exclude = '\\(__pycache__|augmented|\.pytest_cache)\\|\.pyc$|\\hpc\\nucleus\\(logs|outputs)\\'
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$sums = New-Object System.Collections.Generic.List[string]
function Add-Entry($archive, $src, $entry, $level) {
  [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $src, "cornea_nucleus/$entry", $level) | Out-Null
  $h = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLower()
  $script:sums.Add("$h  $entry")
}
$archive = [System.IO.Compression.ZipFile]::Open($Zip, [System.IO.Compression.ZipArchiveMode]::Create)
$count = 0
try {
  foreach ($item in $include) {
    $path = Join-Path $Root $item
    if (-not (Test-Path $path)) { Write-Warning "missing: $item"; continue }
    $files = if ((Get-Item $path).PSIsContainer) { Get-ChildItem $path -Recurse -File } else { Get-Item $path }
    foreach ($f in $files) {
      if ($f.FullName -match $exclude) { continue }
      Add-Entry $archive $f.FullName ($f.FullName.Substring($Root.Length + 1).Replace("\", "/")) ([System.IO.Compression.CompressionLevel]::Optimal)
      $count++
    }
  }
  # pretrained ImageNet weights for offline compute nodes -> hpc_cache/torch/hub/checkpoints (same names torchvision expects)
  $weights = @("resnet18-f37072fd.pth", "efficientnet_b0_rwightman-7f5810bc.pth", "mobilenet_v3_large-5c1a4163.pth", "convnext_tiny-983f1562.pth")
  foreach ($w in $weights) {
    $src = Join-Path $Root "hpc_cache\torch\hub\checkpoints\$w"
    if (-not (Test-Path $src)) { $src = Join-Path $env:USERPROFILE ".cache\torch\hub\checkpoints\$w" }
    if (Test-Path $src) {
      Add-Entry $archive $src "hpc_cache/torch/hub/checkpoints/$w" ([System.IO.Compression.CompressionLevel]::NoCompression)
      $count++
    } else { throw "pretrained weight not staged: $w. Run: python hpc\nucleus\scripts\stage_checkpoints.py" }
  }
  # provenance without .git
  $commit = (git -C $Root rev-parse HEAD).Trim()
  $dirty = (git -C $Root status --porcelain --untracked-files=no)
  $tmpCommit = Join-Path $OutDir "GIT_COMMIT"
  $note = if ($dirty) { "$commit (working tree had uncommitted changes when the bundle was built)" } else { $commit }
  Set-Content -Encoding ascii -NoNewline -Path $tmpCommit -Value $note
  Add-Entry $archive $tmpCommit "GIT_COMMIT" ([System.IO.Compression.CompressionLevel]::Optimal)
  # per-file checksums, verified on the cluster by `sha256sum -c SHA256SUMS.bundle.txt` (stage 01)
  $tmpSums = Join-Path $OutDir "SHA256SUMS.bundle.txt"
  [System.IO.File]::WriteAllText($tmpSums, (($sums | Where-Object { $_ -notmatch '  GIT_COMMIT$' }) -join "`n") + "`n")
  [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $tmpSums, "cornea_nucleus/SHA256SUMS.bundle.txt", [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
} finally { $archive.Dispose() }
$hash = (Get-FileHash $Zip -Algorithm SHA256).Hash.ToLower()
"$hash  cornea_nucleus_hpc_bundle.zip" | Set-Content -Encoding ascii "$Zip.sha256"
Write-Host ("Bundle: {0} ({1} files, {2:N1} MB)" -f $Zip, $count, ((Get-Item $Zip).Length / 1MB)) -ForegroundColor Green
Write-Host "Git commit: $note"
Write-Host "SHA-256: $hash"
Write-Host "Next: hpc\nucleus\NUCLEUS_HPC_EXECUTION_GUIDE.md section 2 (transfer + verify)."
