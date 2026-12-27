#!/bin/sh
# Fetches the runtime for this machine's NPU into ./runtime and builds the driver.
#   ./setup.sh [--vendor intel|qualcomm|amd|other]
set -e
cd "$(dirname "$0")"
python3 fetch.py "$@"
cargo build --release
echo "Built. For one shell: export VK_ADD_DRIVER_FILES='$PWD/vulkan_npu.linux.json'"
