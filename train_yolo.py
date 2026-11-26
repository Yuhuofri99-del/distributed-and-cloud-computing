"""Train YOLOv8n on COCO128 and record a reproducible GPU benchmark."""

import argparse
from dataclasses import asdict, dataclass
from filelock import FileLock
import hashlib
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path, PurePosixPath
import shlex
from shutil import copyfileobj
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import torch


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ASSETS = ARTIFACTS / "assets"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
DATASET_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
DATASET_YAML_URL = "https://github.com/ultralytics/ultralytics/blob/v8.3.235/ultralytics/cfg/datasets/coco128.yaml"
MIB = 1024**2


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    imgsz: int = 640
    batch: int = 4
    device: int = 0
    seed: int = 42
    workers: int = 2
    amp: bool = False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(MIB), b""):
            digest.update(block)
    return digest.hexdigest()


def project_path(path: str | Path) -> str:
    """Store project-owned files relative to this checkout."""
    path = Path(path)
    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    resolved_artifacts = ARTIFACTS.resolve()
    if path.is_relative_to(resolved_artifacts):
        return (Path("artifacts") / path.relative_to(resolved_artifacts)).as_posix()
    return str(path)


def resolve_run_path(run_dir: Path, recorded_path: str | Path) -> Path:
    """Open a run file from this checkout, including files recorded by older runs."""
    path = Path(recorded_path)
    resolved_run = run_dir.resolve()
    if path.is_absolute() and not path.is_relative_to(resolved_run):
        run_key = run_dir.relative_to(ROOT).parts
        for parent in path.parents:
            if parent.parts[-len(run_key):] == run_key:
                path = run_dir / path.relative_to(parent)
                break
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(resolved_run):
        raise ValueError(f"Recorded file is outside Dagster run {run_dir.name}: {recorded_path}")
    return resolved


def asset_record(assets: dict) -> dict:
    weights = assets["weights"]
    dataset = assets["dataset"]
    archive = dataset["archive"]
    return {
        **assets,
        "weights": {**weights, "path": project_path(weights["path"])},
        "dataset": {
            **dataset,
            "archive": {**archive, "path": project_path(archive["path"])},
            "run_yaml": project_path(dataset["run_yaml"]),
        },
    }


def training_record(measurement: dict) -> dict:
    paths = {key: project_path(measurement[key]) for key in ("best_pt", "train_log", "results_csv")}
    return {**measurement, **paths, "assets": asset_record(measurement["assets"])}


def fetch_asset(url: str, filename: str, size: int, logger: logging.Logger) -> dict:
    path = ASSETS / filename
    cache_hit = path.is_file() and path.stat().st_size == size
    if not cache_hit:
        logger.info("Downloading %s from %s", filename, url)
        with NamedTemporaryFile(dir=ASSETS, delete=False) as output:
            temporary = Path(output.name)
            try:
                with urlopen(url, timeout=30) as response:
                    copyfileobj(response, output)
                output.flush()
                if temporary.stat().st_size != size:
                    raise RuntimeError(f"Unexpected size for {filename}: {temporary.stat().st_size}")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    return {"path": str(path), "url": url, "sha256": sha256(path), "cache_hit": cache_hit}


def prepare_assets(source_yaml: Path, run_dir: Path, yaml, logger: logging.Logger) -> dict:
    ASSETS.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ASSETS / ".prepare.lock")):
        weights = fetch_asset(WEIGHTS_URL, "yolov8n.pt", 6549796, logger)
        archive = fetch_asset(DATASET_URL, "coco128.zip", 6983030, logger)
        dataset_dir = ASSETS / "coco128"
        extracted_cache_hit = dataset_dir.is_dir()
        if not extracted_cache_hit:
            with TemporaryDirectory(dir=ASSETS) as staging, ZipFile(archive["path"]) as source:
                members = [name for name in source.namelist() if PurePosixPath(name).parts[:1] == ("coco128",)]
                if any(".." in PurePosixPath(name).parts for name in members) or not members:
                    raise RuntimeError("Unexpected paths in the COCO128 archive.")
                source.extractall(staging, members)
                (Path(staging) / "coco128").rename(dataset_dir)

    dataset = yaml.load(source_yaml)
    dataset.pop("download", None)
    # With no "path" key, the pinned Ultralytics resolves splits from the YAML's directory.
    dataset.pop("path", None)
    for split in ("train", "val"):
        image_dir = dataset_dir / dataset[split]
        if len(list(image_dir.glob("*.jpg"))) != 128:
            raise RuntimeError(f"Expected 128 COCO128 images in {image_dir}.")
        dataset[split] = os.path.relpath(image_dir.resolve(), run_dir)
    if not (dataset_dir / "labels" / "train2017").is_dir():
        raise RuntimeError(f"Missing COCO128 labels in {dataset_dir}.")
    run_yaml = run_dir / "coco128.yaml"
    yaml.save(run_yaml, dataset)
    return {
        "weights": weights,
        "dataset": {
            "archive": archive,
            "extracted_cache_hit": extracted_cache_hit,
            "source_yaml": DATASET_YAML_URL,
            "source_yaml_sha256": sha256(source_yaml),
            "run_yaml": str(run_yaml),
            "train": dataset["train"],
            "val": dataset["val"],
        },
    }


class EpochTimer:
    def __init__(self):
        self.started_at = None
        self.epochs = []

    def start(self, trainer):
        if trainer.device.type != "cuda":
            raise RuntimeError(f"Expected CUDA training, got {trainer.device}.")
        torch.cuda.synchronize(trainer.device)
        torch.cuda.reset_peak_memory_stats(trainer.device)
        self.started_at = perf_counter()

    def finish(self, trainer):
        # The pinned trainer also calls this hook during final best.pt validation.
        if self.started_at is None:
            return
        torch.cuda.synchronize(trainer.device)
        self.epochs.append({
            "epoch": trainer.epoch + 1,
            "seconds": perf_counter() - self.started_at,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(trainer.device) / MIB,
        })
        self.started_at = None


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(payload, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_training_run(runs_dir: Path = ARTIFACTS / "runs") -> dict:
    """Prepare cached inputs and a new run directory for CLI or Dagster training."""
    runtime = ARTIFACTS / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(runtime))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics.utils import LOGGER, ROOT as ULTRALYTICS_ROOT, YAML

    runs_dir = runs_dir.resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="yolov8n-", dir=runs_dir))
    started_at = perf_counter()
    assets = prepare_assets(
        ULTRALYTICS_ROOT / "cfg" / "datasets" / "coco128.yaml", run_dir, YAML, LOGGER
    )
    return {"run_dir": str(run_dir), "assets": assets, "seconds": perf_counter() - started_at}


def train_yolo(config: TrainingConfig = TrainingConfig(), *, prepared_run: dict | None = None) -> dict:
    """Run a single-device training job, returning metrics and artifact paths for Dagster."""
    if min(config.epochs, config.batch, config.imgsz) < 1 or config.workers < 0:
        raise ValueError("epochs, batch and imgsz must be positive; workers cannot be negative.")
    if not torch.cuda.is_available() or not 0 <= config.device < torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {config.device} is unavailable.")

    if prepared_run is None:
        prepared_run = prepare_training_run()
    run_dir = ROOT / prepared_run["run_dir"]
    prepared = prepared_run["assets"]
    from ultralytics import YOLO, settings
    from ultralytics.utils import LOGGER

    settings.update({"clearml": False, "sync": False})
    log_path = run_dir / "train.log"
    logfile = logging.FileHandler(log_path, encoding="utf-8")
    LOGGER.addHandler(logfile)
    try:
        LOGGER.info("Run directory: %s", run_dir)
        preparation_started = perf_counter()
        model = YOLO(str(ROOT / prepared["weights"]["path"]))
        prepare_seconds = prepared_run["seconds"] + (perf_counter() - preparation_started)
        LOGGER.info("Asset preparation: %.3f seconds", prepare_seconds)

        timer = EpochTimer()
        model.add_callback("on_train_epoch_start", timer.start)
        model.add_callback("on_fit_epoch_end", timer.finish)
        torch.cuda.synchronize(config.device)
        train_started = perf_counter()
        result = model.train(
            **asdict(config),
            data=str(ROOT / prepared["dataset"]["run_yaml"]),
            project=str(run_dir.parent),
            name=run_dir.name,
            exist_ok=True,
            val=True,
            save=True,
            plots=False,
        )
        trainer = model.trainer
        torch.cuda.synchronize(trainer.device)
        train_total_seconds = perf_counter() - train_started
        if len(timer.epochs) != config.epochs or not trainer.best.is_file():
            raise RuntimeError("Training did not produce the requested epochs and best.pt.")
        actual = {name: getattr(trainer.args, name) for name in asdict(config)}
        actual["device"] = str(trainer.device)
        actual["batch"] = trainer.batch_size
        last_epoch = timer.epochs[-1]
        measurement = {
            "requested_parameters": asdict(config),
            "actual_parameters": actual,
            "gpu": torch.cuda.get_device_name(trainer.device),
            "cuda_build": torch.version.cuda,
            "torch_version": torch.__version__,
            "ultralytics_version": version("ultralytics"),
            "prepare_seconds": prepare_seconds,
            "epoch_seconds": last_epoch["seconds"],
            "train_total_seconds": train_total_seconds,
            "peak_allocated_mib": last_epoch["peak_allocated_mib"],
            "epochs": timer.epochs,
            "mAP50": float(result.box.map50),
            "best_pt": str(trainer.best),
            "train_log": str(log_path),
            "results_csv": str(trainer.csv),
            "assets": prepared,
        }
        LOGGER.info("Epoch: %.3f s, train(): %.3f s, peak: %.1f MiB, mAP50: %.6f",
                    measurement["epoch_seconds"], train_total_seconds,
                    measurement["peak_allocated_mib"], measurement["mAP50"])
        measurement["oom_messages"] = [
            line for line in log_path.read_text(encoding="utf-8").splitlines() if "out of memory" in line.lower()
        ]
        write_json(run_dir / "benchmark.json", training_record(measurement))
        return measurement
    except Exception:
        LOGGER.exception("Training run failed in %s", run_dir)
        raise
    finally:
        LOGGER.removeHandler(logfile)
        logfile.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainingConfig()
    for name in ("epochs", "imgsz", "batch", "device", "seed", "workers"):
        parser.add_argument(f"--{name}", type=int, default=getattr(defaults, name))
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision and its Ultralytics checks.")
    args = parser.parse_args()
    measurement = train_yolo(TrainingConfig(**vars(args)))
    measurement["command"] = shlex.join([project_path(sys.executable), project_path(__file__), *sys.argv[1:]])
    write_json(ROOT / "evidence" / "benchmark.json", training_record(measurement))
    print("Benchmark saved to evidence/benchmark.json")


if __name__ == "__main__":
    main()
