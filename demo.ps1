# Opens a demo window drawn by the NPU: .\demo.ps1 cube, gears, glider or epsilon
param([ValidateSet('cube', 'gears', 'glider', 'epsilon')][string]$Name = 'cube')
$env:VK_DRIVER_FILES = Join-Path $PSScriptRoot 'vulkan_npu.json'
if ($Name -eq 'cube') {
    $exe = Join-Path $PSScriptRoot 'demos\vkcube.exe'
    if (-not (Test-Path $exe)) { $exe = 'vkcube' } # from the Vulkan SDK
    & $exe --suppress_popups
} else { & (Join-Path $PSScriptRoot "target\release\examples\$Name.exe") }
