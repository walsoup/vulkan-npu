# Fetches the OpenVINO NPU runtime into .\runtime and builds the driver.
#   .\setup.ps1               build only
#   .\setup.ps1 -Register     also make the NPU visible to every Vulkan app of this user
#   .\setup.ps1 -Unregister   undo -Register
param([switch]$Register, [switch]$Unregister)
$ErrorActionPreference = 'Stop'
$manifest = Join-Path $PSScriptRoot 'vulkan_npu.json'
$key = 'HKCU:\SOFTWARE\Khronos\Vulkan\Drivers'
if ($Unregister) {
    if (Test-Path $key) { Remove-ItemProperty -Path $key -Name $manifest -ErrorAction SilentlyContinue }
    'Unregistered.'; return
}
$runtime = Join-Path $PSScriptRoot 'runtime'
if (-not (Test-Path "$runtime\openvino_c.dll")) {
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid())
    New-Item -ItemType Directory $tmp, $runtime -Force | Out-Null
    python -m pip download openvino==2026.5.1 --no-deps --only-binary=:all: --platform win_amd64 --python-version 3.12 -d $tmp
    if ($LASTEXITCODE) { throw 'Could not download OpenVINO' }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead((Get-ChildItem $tmp -Filter *.whl | Select-Object -First 1).FullName)
    try {
        foreach ($n in 'openvino', 'openvino_c', 'openvino_intel_npu_plugin', 'openvino_intel_npu_compiler', 'openvino_intel_npu_compiler_loader', 'openvino_intel_npu_vm_runtime', 'openvino_ir_frontend', 'tbb12') {
            $e = $zip.GetEntry("openvino/libs/$n.dll")
            [IO.Compression.ZipFileExtensions]::ExtractToFile($e, "$runtime\$n.dll", $true)
        }
    } finally { $zip.Dispose() }
    Remove-Item $tmp -Recurse -Force
}
cargo build --release --manifest-path "$PSScriptRoot\Cargo.toml"
if ($LASTEXITCODE) { throw 'Build failed' }
if ($Register) {
    if (-not (Test-Path $key)) { New-Item $key -Force | Out-Null }
    New-ItemProperty -Path $key -Name $manifest -Value 0 -PropertyType DWord -Force | Out-Null
    'Registered for all of this user''s Vulkan apps.'
} else { "Built. For one shell: `$env:VK_ADD_DRIVER_FILES = '$manifest'" }
