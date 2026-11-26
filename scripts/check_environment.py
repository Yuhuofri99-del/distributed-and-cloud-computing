"""Verify the local WSL environment and the pinned Python packages."""

from importlib import import_module, metadata
import os
from pathlib import Path
import platform
from shlex import join
from shutil import disk_usage
from subprocess import run
import sys
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
PACKAGES = (
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("ultralytics", "ultralytics"),
    ("dagster", "dagster"),
    ("dagster-webserver", "dagster_webserver"),
    ("clearml", "clearml"),
    ("bentoml", "bentoml"),
)


def check_command(*args: str) -> None:
    print(f"$ {join(args)}", flush=True)
    run(args, cwd=PROJECT_ROOT, check=True, timeout=30)


def check_host() -> None:
    print(f"OS: {platform.freedesktop_os_release()['PRETTY_NAME']}")
    print(f"Kernel: {platform.release()}")
    print(f"WSL distribution: {os.environ.get('WSL_DISTRO_NAME', 'unset')}")
    print(f"CPUs available: {len(os.sched_getaffinity(0))}")
    with Path("/proc/meminfo").open() as meminfo:
        total_mib = int(meminfo.readline().split()[1]) / 1024
    print(f"Linux memory: {total_mib:.0f} MiB")
    print(f"Project filesystem free: {disk_usage(PROJECT_ROOT).free / GIB:.1f} GiB")
    windows_mount = Path("/mnt/c")
    if windows_mount.is_mount():
        print(f"Windows C: filesystem free: {disk_usage(windows_mount).free / GIB:.1f} GiB")

    check_command(
        "nvidia-smi",
        "--query-gpu=name,compute_cap,driver_version,memory.total",
        "--format=csv",
    )
    check_command("docker", "version", "--format", "{{.Server.Version}}")
    check_command("docker", "compose", "version")


def check_python() -> None:
    print(f"Python: {platform.python_version()} ({sys.executable})")
    if sys.version_info[:2] != (3, 10) or Path(sys.prefix).resolve() != (PROJECT_ROOT / ".venv").resolve():
        raise RuntimeError("Run this check with the project's Python 3.10 .venv.")
    check_command(sys.executable, "-m", "pip", "check")

    print("Installed packages and imports:")
    for distribution, module in PACKAGES:
        import_module(module)
        print(f"  {distribution}=={metadata.version(distribution)}: import PASS")


def check_cuda() -> None:
    import torch
    from torchvision.ops import nms

    print(f"PyTorch CUDA build: {torch.version.cuda}")
    if torch.version.cuda != "12.8" or not torch.cuda.is_available():
        raise RuntimeError("The project needs a working PyTorch cu128 build.")

    device = torch.device("cuda:0")
    print(f"CUDA device: {torch.cuda.get_device_name(device)}")
    print(f"Compute capability: {torch.cuda.get_device_capability(device)}")
    print(f"Compiled architectures: {', '.join(torch.cuda.get_arch_list())}")

    total = torch.arange(1, 1025, dtype=torch.int64, device=device).sum()
    boxes = torch.tensor(
        [[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 2.0, 2.0], [3.0, 3.0, 5.0, 5.0]],
        device=device,
    )
    scores = torch.tensor([0.9, 0.8, 0.7], device=device)
    kept = nms(boxes, scores, iou_threshold=0.5)
    torch.cuda.synchronize(device)
    total_value = total.item()
    kept_indices = kept.tolist()
    if total_value != 524800 or kept_indices != [0, 2]:
        raise RuntimeError(f"Unexpected CUDA results: {total_value}, {kept_indices}")
    print(f"CUDA tensor sum (synchronized and read back): {total_value} PASS")
    print(f"torchvision CUDA NMS (synchronized and read back): {kept_indices} PASS")


def main() -> None:
    check_host()
    with TemporaryDirectory(prefix="mlops-ultralytics-") as config_dir:
        os.environ["YOLO_CONFIG_DIR"] = config_dir
        check_python()
        check_cuda()
    print("Environment checks passed.")


if __name__ == "__main__":
    main()
