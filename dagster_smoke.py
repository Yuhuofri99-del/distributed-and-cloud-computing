"""Run the local training and verify the ClearML artifact end to end."""

from contextlib import redirect_stderr, redirect_stdout, suppress
import json
import logging
import math
import os
from pathlib import Path
from time import sleep
from urllib.parse import urlsplit

from dagster import DagsterInstance, Definitions, Failure, OpExecutionContext, in_process_executor, job, op

from train_yolo import (
    ARTIFACTS,
    ROOT,
    TrainingConfig,
    asset_record,
    prepare_training_run,
    project_path,
    resolve_run_path,
    sha256,
    train_yolo,
    training_record,
    write_json,
)


PROJECT = "YOLO-MLOps-Experiment"
ARTIFACT_NAME = "best_model"
DAGSTER_HOME = ARTIFACTS / "dagster-home"
RUNS = ARTIFACTS / "dagster-runs"
REPORT = ROOT / "evidence" / "smoke.md"


def read_run(run_id: str) -> dict:
    state_file = RUNS / run_id / "state.json"
    return json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}


def record_run(run_id: str, **fields) -> None:
    write_json(RUNS / run_id / "state.json", {**read_run(run_id), **fields})


@op
def prepare_data(context: OpExecutionContext) -> dict:
    prepared = prepare_training_run(RUNS / context.run_id)
    record_run(context.run_id, prepared={
        **prepared,
        "run_dir": project_path(prepared["run_dir"]),
        "assets": asset_record(prepared["assets"]),
    })
    context.log.info("COCO128 and initial YOLOv8n weights are ready.")
    return prepared


@op
def train_and_evaluate(context: OpExecutionContext, prepared: dict) -> dict:
    result = train_yolo(TrainingConfig(), prepared_run=prepared)
    record_run(context.run_id, training=training_record(result), training_sha256=sha256(Path(result["best_pt"])))
    context.log.info(f"GPU training completed. mAP50: {result['mAP50']:.6f}.")
    return result


def confirm_scalars(task, scalars: dict) -> None:
    for attempt in range(5):
        observed = task.get_reported_scalars()
        if all(
            any(math.isclose(expected, sample, rel_tol=1e-6, abs_tol=1e-7)
                for sample in observed.get(title, {}).get(name, {}).get("y", ()))
            for title, metrics in scalars.items()
            for name, expected in metrics.items()
        ):
            return
        if attempt < 4:
            sleep(1)
    raise RuntimeError("ClearML did not return all the reported scalars.")


def publish(run_id: str, training: dict, remote: dict) -> None:
    def set_status(**fields) -> None:
        remote.update(fields)
        record_run(run_id, remote=remote)

    task = None
    try:
        config = ROOT / ".clearml.conf"
        if not config.is_file():
            raise FileNotFoundError("Initialize the project ClearML configuration first.")
        os.environ["CLEARML_CONFIG_FILE"] = str(config)
        from clearml import StorageManager, Task

        if Task.is_offline():
            raise RuntimeError("ClearML is in offline mode.")
        task = Task.create(
            project_name=PROJECT,
            task_name=f"Dagster smoke {run_id}",
            task_type="training",
            detect_repository=False,
            add_task_init_call=False,
            packages=False,
        )
        set_status(task_id=task.id, step="record_metrics")
        set_status(task_url=task.get_output_log_web_page())
        task.mark_started()
        parameters = {
            "Training": training["actual_parameters"],
            "Provenance": {"dagster_run_id": run_id, "dataset": "COCO128", "initial_weights": "yolov8n.pt"},
        }
        task.set_parameters_as_dict(parameters)
        scalars = {
            "evaluation": {"mAP50": training["mAP50"]},
            "timings_seconds": {key: training[key] for key in (
                "prepare_seconds", "epoch_seconds", "train_total_seconds"
            )},
        }
        logger = task.get_logger()
        for title, metrics in scalars.items():
            for name, value in metrics.items():
                logger.report_scalar(title, name, iteration=training["actual_parameters"]["epochs"], value=value)
        task.flush(wait_for_uploads=True)

        set_status(step="upload_best_model")
        task.output_uri = True
        if not task.upload_artifact(ARTIFACT_NAME, training["best_pt"], wait_on_upload=True):
            raise RuntimeError("ClearML did not confirm the artifact upload.")

        set_status(step="read_back_parameters_and_metrics")
        remote_task = Task.get_task(task_id=task.id)
        observed = remote_task.get_parameters_as_dict(cast=True)
        if any(observed.get(group, {}).get(key) != value
               for group, entries in parameters.items() for key, value in entries.items()):
            raise RuntimeError("ClearML did not return the expected task parameters.")
        confirm_scalars(remote_task, scalars)
        set_status(step="download_best_model", metrics_verified=True)

        artifact = remote_task.artifacts[ARTIFACT_NAME]
        location = urlsplit(artifact.url)
        if location.scheme != "https" or not location.hostname:
            raise RuntimeError("The artifact has no remote HTTPS storage URL.")
        destination = RUNS / run_id / "clearml-download"
        destination.mkdir(parents=True, exist_ok=True)
        path = StorageManager.download_file(artifact.url, str(destination), overwrite=True, silence_errors=True)
        if not path or not Path(path).resolve().is_relative_to(destination.resolve()):
            raise RuntimeError("ClearML did not write the artifact into the run download directory.")
        downloaded = Path(path).replace(destination / "best.pt")
        downloaded_hash = sha256(downloaded)
        set_status(step="verify_sha256", download_path=project_path(downloaded), downloaded_sha256=downloaded_hash)
        if downloaded_hash != read_run(run_id)["training_sha256"]:
            raise RuntimeError("The downloaded artifact hash differs from the training checkpoint.")
        set_status(step="complete_task", sha256_verified=True)
        task.mark_completed()
        set_status(step="verified")
    except Exception:
        if task is not None:
            with suppress(Exception):
                task.mark_failed(status_message=f"Dagster verification failed at {remote['step']}")
        raise


@op
def publish_and_verify(context: OpExecutionContext, training: dict) -> None:
    remote = {"artifact": ARTIFACT_NAME, "step": "create_task"}
    record_run(context.run_id, remote=remote)
    log_level = logging.root.manager.disable
    try:
        # SDK output can include private storage URLs. Dagster receives only vetted status fields.
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            logging.disable(logging.CRITICAL)
            publish(context.run_id, training, remote)
    except Exception as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        error = type(exc).__name__
        if isinstance(status_code, int):
            error += f" (HTTP {status_code})"
        record_run(context.run_id, remote={**remote, "error": error})
        raise Failure(description=f"ClearML verification stopped at {remote['step']}: {error}") from None
    finally:
        logging.disable(log_level)
    context.log.info(f"ClearML task {remote['task_id']} returned the expected model SHA-256.")


@job(executor_def=in_process_executor)
def yolo_mlops_smoke():
    publish_and_verify(train_and_evaluate(prepare_data()))


defs = Definitions(jobs=[yolo_mlops_smoke])


def local_link(label: str, run_dir: Path, path: str) -> str:
    relative = project_path(resolve_run_path(run_dir, path))
    return f"[{label}](<../{relative}>)"


def write_report(run_id: str, success: bool) -> None:
    run = read_run(run_id)
    run_dir = RUNS / run_id
    training = run.get("training")
    remote = run.get("remote", {})
    lines = [
        "# Dagster 与 ClearML 单节点验收",
        "",
        f"- Dagster Run ID：`{run_id}`",
        f"- Dagster 运行状态：**{'成功' if success else '失败'}**",
        f"- ClearML 项目：`{PROJECT}`",
        f"- ClearML Task ID：`{remote['task_id']}`" if "task_id" in remote else "- ClearML Task ID：尚未取得",
        f"- 产物名：`{ARTIFACT_NAME}`",
    ]
    if training:
        params = training["actual_parameters"]
        lines.extend([
            f"- GPU 与训练参数：{training['gpu']}，`{params}`",
            f"- mAP50：{training['mAP50']:.6f}",
            f"- 数据和权重准备 {training['prepare_seconds']:.3f} 秒，单轮 {training['epoch_seconds']:.3f} 秒，"
            f"`train()` 总计 {training['train_total_seconds']:.3f} 秒",
            f"- 本地训练权重 SHA-256：`{run['training_sha256']}`",
            f"- {local_link('本地 best.pt', run_dir, training['best_pt'])} · "
            f"{local_link('训练日志', run_dir, training['train_log'])}",
        ])
    if "download_path" in remote:
        lines.extend([
            f"- 远端下载权重 SHA-256：`{remote['downloaded_sha256']}`",
            f"- 权重哈希校验：**{'一致' if remote.get('sha256_verified') else '未通过'}**",
            f"- {local_link('本次从 ClearML 下载的权重', run_dir, remote['download_path'])}",
        ])
    if remote.get("metrics_verified"):
        lines.append("- 已从 ClearML 读回训练参数、mAP50 和耗时。")
    if remote.get("step") == "verified":
        lines.append("- ClearML 发布与回读：**通过**")
    elif remote:
        lines.append(f"- ClearML 远端验收尚未通过，停在 `{remote['step']}`（{remote.get('error', '未完成')}）。")
    elif not success:
        lines.append("- ClearML 远端验收尚未开始，详见 Dagster 运行日志。")
    if remote.get("task_url"):
        lines.append(f"- [查看 ClearML 任务]({remote['task_url']})")
    lines.extend([
        "",
        "## 查看 Dagster 运行",
        "",
        "从项目根目录启动本地界面。",
        "",
        "```bash",
        'DAGSTER_HOME="$PWD/artifacts/dagster-home" .venv/bin/dagster dev -m dagster_smoke -a defs -h 127.0.0.1 -p 3000',
        "```",
        "",
        f"[查看此次 Dagster 运行](http://localhost:3000/runs/{run_id})",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    DAGSTER_HOME.mkdir(parents=True, exist_ok=True)
    config = DAGSTER_HOME / "dagster.yaml"
    if not config.exists():
        config.write_text("telemetry:\n  enabled: false\n", encoding="utf-8")
    with DagsterInstance.from_config(str(DAGSTER_HOME)) as instance:
        result = yolo_mlops_smoke.execute_in_process(instance=instance, raise_on_error=False)
    write_report(result.run_id, result.success)
    print(f"Dagster Run ID: {result.run_id}. Evidence: {REPORT}", flush=True)
    raise SystemExit(0 if result.success else 1)


if __name__ == "__main__":
    main()
