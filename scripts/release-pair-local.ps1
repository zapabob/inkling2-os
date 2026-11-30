[CmdletBinding()]
param(
    [string]$OsRepo = 'H:/Strata/inkling2-os',
    [string]$EngineRepo = 'H:/Strata/inkling2-cuda-engine',
    [string]$OutDir = 'H:/Strata/releases/inkling2-pair-154'
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$osRepo = (Resolve-Path -LiteralPath $OsRepo).Path
$engineRepo = (Resolve-Path -LiteralPath $EngineRepo).Path
$out = (New-Item -ItemType Directory -Force -Path $OutDir).Path
$osOut = Join-Path $out 'os'
$cudaOut = Join-Path $out 'cuda'
New-Item -ItemType Directory -Force -Path $osOut, $cudaOut | Out-Null

Write-Output 'PACKAGING OS'
& (Join-Path $osRepo 'scripts/package-windows-console.ps1') -OutDir $osOut
if ($LASTEXITCODE -ne 0) { throw 'OS packaging failed' }

Write-Output 'PACKAGING ENGINE'
$engineExe = 'H:/Strata/build/inkling2-cuda-engine/inkling2-engine.exe'
$install = Join-Path $env:LOCALAPPDATA 'Inkling2-OS/v0.1.1/native/bin'
$stage = Join-Path $cudaOut 'stage'
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item -LiteralPath $engineExe -Destination $stage
Copy-Item -LiteralPath (Join-Path $install 'cudart64_13.dll') -Destination $stage
Copy-Item -LiteralPath (Join-Path $install 'libzstd.dll') -Destination $stage
Copy-Item -LiteralPath (Join-Path $install 'LICENSE-zstd.txt') -Destination $stage
Copy-Item -LiteralPath (Join-Path $engineRepo 'LICENSE') -Destination $stage
Copy-Item -LiteralPath (Join-Path $engineRepo 'README.md') -Destination $stage
$engineZip = Join-Path $cudaOut 'inkling2-cuda-engine-win64-sm120a.zip'
Compress-Archive -Path "$stage/*" -DestinationPath $engineZip -Force

foreach ($dir in @($osOut, $cudaOut)) {
    $sums = Get-ChildItem -LiteralPath $dir -File | Where-Object { $_.Extension -in '.zip', '.json', '.spdx', '.txt' } |
        Sort-Object Name | ForEach-Object {
            "$((Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant())  $($_.Name)"
        }
    $sums | Set-Content -LiteralPath (Join-Path $dir 'SHA256SUMS.txt') -Encoding ascii
}

Write-Output 'OVERWRITING INSTALL'
$backup = Join-Path $install ('backup-1.5.4-' + (Get-Date).ToString('yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Force -Path $backup | Out-Null
foreach ($name in 'inkling2-shell.exe', 'inkling2-engine.exe') {
    Copy-Item -LiteralPath (Join-Path $install $name) -Destination $backup -Force
}
Copy-Item -LiteralPath (Join-Path $osRepo 'target/release/inkling2-shell.exe') -Destination (Join-Path $install 'inkling2-shell.exe') -Force
Copy-Item -LiteralPath $engineExe -Destination (Join-Path $install 'inkling2-engine.exe') -Force
$shellVersion = & (Join-Path $install 'inkling2-shell.exe') --version
$engineVersion = & (Join-Path $install 'inkling2-engine.exe') --version
if ($shellVersion -ne '1.5.4' -or $engineVersion -ne '1.5.4') {
    throw "Installed version mismatch: shell=$shellVersion engine=$engineVersion"
}
$receipt = @{
    version = '1.5.4'; at = (Get-Date).ToString('o'); backup = $backup
    shellVersion = $shellVersion; engineVersion = $engineVersion
    osZip = (Join-Path $osOut "inkling2-os-v1.5.4-win64-console.zip")
    engineZip = $engineZip
    shellSha256 = (Get-FileHash -LiteralPath (Join-Path $install 'inkling2-shell.exe')).Hash
    engineSha256 = (Get-FileHash -LiteralPath (Join-Path $install 'inkling2-engine.exe')).Hash
}
$receipt | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $out 'install-154.json') -Encoding UTF8
Write-Output ($receipt | ConvertTo-Json -Depth 3)
