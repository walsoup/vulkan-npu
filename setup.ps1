# Fetches the runtime for this machine's NPU into .\runtime and builds the driver.
#   .\setup.ps1               build only
#   .\setup.ps1 -Vendor amd   for an NPU by intel, qualcomm, amd or other, if it is not recognised
#   .\setup.ps1 -Register     also make the NPU visible to every Vulkan app of this user
#   .\setup.ps1 -Unregister   undo -Register
param([switch]$Register, [switch]$Unregister, [ValidateSet('intel', 'qualcomm', 'amd', 'other')][string]$Vendor)
$ErrorActionPreference = 'Stop'
$manifest = Join-Path $PSScriptRoot 'vulkan_npu.json'
$key = 'HKCU:\SOFTWARE\Khronos\Vulkan\Drivers'
if ($Unregister) {
    if (Test-Path $key) { Remove-ItemProperty -Path $key -Name $manifest -ErrorAction SilentlyContinue }
    'Unregistered.'; return
}
python "$PSScriptRoot\fetch.py" $(if ($Vendor) { '--vendor', $Vendor })
if ($LASTEXITCODE) { throw 'Could not get the NPU runtime' }
cargo build --release --manifest-path "$PSScriptRoot\Cargo.toml"
if ($LASTEXITCODE) { throw 'Build failed' }
if ($Register) {
    if (-not (Test-Path $key)) { New-Item $key -Force | Out-Null }
    New-ItemProperty -Path $key -Name $manifest -Value 0 -PropertyType DWord -Force | Out-Null
    'Registered for all of this user''s Vulkan apps.'
} else { "Built. For one shell: `$env:VK_ADD_DRIVER_FILES = '$manifest'" }
