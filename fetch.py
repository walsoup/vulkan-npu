#!/usr/bin/env python3
"""Downloads the runtime for this machine's NPU from PyPI into ./runtime.

    python fetch.py [--vendor intel|qualcomm|amd|other] [--emulator]

--emulator gets Qualcomm's x64 emulator of a Hexagon NPU, or on Linux also OpenVINO's CPU device,
to test without the hardware.
"""
import argparse, hashlib, io, json, os, platform, re, subprocess, sys, urllib.request, zipfile
from pathlib import Path

RUNTIME = Path(__file__).resolve().parent / "runtime"
OPENVINO, ONNXRUNTIME, QNN = "2026.5.1", "1.28.0", "2.9.0"  # tested together
WINDOWS = os.name == "nt"


def run(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout
    except OSError:
        return ""


def architecture():
    """What the driver is built for, which is not always what Python was built for."""
    host = re.search(r"host: (\w+)", run("rustc", "-vV"))
    machine = (host.group(1) if host else platform.machine()).lower()
    return "arm64" if machine in ("aarch64", "arm64") else "x64"


def vendor():
    """The maker of this machine's NPU."""
    if WINDOWS:
        ids = run("powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_PnPEntity -Filter \"PNPClass='ComputeAccelerator'\" | ForEach-Object PNPDeviceID")
    else:
        ids = " ".join("VEN_" + p.read_text().strip()[2:] for p in Path("/sys/class/accel").glob("*/device/vendor"))
        if list(Path("/dev").glob("fastrpc-cdsp*")):
            ids += " QCOM"
    for name, pattern in (("intel", "VEN_8086"), ("amd", "VEN_1022"), ("qualcomm", "QCOM|VEN_17CB|VEN_5143")):
        if re.search(pattern, ids, re.I):
            return name
    return "qualcomm" if WINDOWS and architecture() == "arm64" else None


def wheel(package, version, arch):
    """The package's files, checked against the hash that PyPI lists."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/{version}/json") as r:
        files = json.load(r)["urls"]
    tag = {("x64", True): r"win_amd64", ("arm64", True): r"win_arm64", ("x64", False): r"manylinux\w*x86_64", ("arm64", False): r"manylinux\w*aarch64"}[arch, WINDOWS]
    fitting = [f for f in files if re.search(tag + r"\.whl$", f["filename"])]
    if not fitting:
        sys.exit(f"There is no {package} {version} for this system.")
    file = fitting[0]
    print(f"Downloading {file['filename']} ({file['size'] >> 20} MB)")
    with urllib.request.urlopen(file["url"]) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != file["digests"]["sha256"]:
        sys.exit("The download is damaged; try again.")
    return zipfile.ZipFile(io.BytesIO(data))


def extract(z, pattern, folder):
    """Copies the matching files into runtime/folder, without their directories."""
    out = RUNTIME / folder
    for name in z.namelist():
        if re.fullmatch(pattern, name):
            out.mkdir(parents=True, exist_ok=True)
            (out / name.rsplit("/", 1)[-1]).write_bytes(z.read(name))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vendor", choices=("intel", "qualcomm", "amd", "other"))
    p.add_argument("--emulator", action="store_true")
    a = p.parse_args()
    arch, maker = architecture(), a.vendor or ("other" if a.emulator else vendor())
    if not maker:
        sys.exit("No NPU found. If there is one, name its maker with --vendor intel, qualcomm, amd or other.")
    print(f"Runtime for: {maker}, {arch}")

    if maker == "intel" or a.emulator and not WINDOWS:
        if not any(f.is_file() for d in (RUNTIME, RUNTIME / "openvino") for f in d.glob("*openvino_c.*")):
            parts = "|_c|_intel_npu\\w*|_ir_frontend" + ("|_intel_cpu_plugin" if a.emulator else "")
            extract(wheel("openvino", OPENVINO, arch), rf"openvino/libs/(lib)?(openvino({parts})|tbb(12)?|hwloc)\.(dll|so[.\d]*)", "openvino")
    if maker == "intel" and not a.emulator:
        return
    if not (RUNTIME / "onnxruntime").is_dir():
        extract(wheel("onnxruntime", ONNXRUNTIME, arch), r"onnxruntime/capi/(lib)?onnxruntime\.(dll|so[.\d]*)", "onnxruntime")
    if maker == "qualcomm" or a.emulator:
        if not (RUNTIME / "onnxruntime_qnn").is_dir():
            z = wheel("onnxruntime-qnn", QNN, arch)
            # The x64 package holds the libraries for several systems.
            deep = "libs/amd64/" if any("/libs/amd64/" in n for n in z.namelist()) else ""
            extract(z, rf"onnxruntime_qnn/{deep}(?!.*(Genie|QnnGpu|DlModelTools))[^/]+\.(dll|so|cat)", "onnxruntime_qnn")
            extract(z, r"onnxruntime_qnn\.libs/[^/]+", "onnxruntime_qnn.libs")
    elif WINDOWS and "WinML" in run("powershell", "-NoProfile", "-Command", "(Get-AppxPackage *WinML*EP*).Name"):
        print("Will use the execution provider that Windows Update installed.")
    else:
        print("This NPU also needs its maker's ONNX Runtime plugin. Windows Update installs one on Windows 11 24H2 and later.\n"
              "For any other, set VKNPU_EP_PATH to the plugin's library or folder.")


main()
