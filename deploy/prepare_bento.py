"""Stage only the serving files and the verified ClearML checkpoint."""

import json
from pathlib import Path
import re
from shutil import copyfile

from train_yolo import ARTIFACTS, ROOT, resolve_run_path, sha256, write_json


def prepare_bento() -> Path:
    smoke = (ROOT / "evidence" / "smoke.md").read_text(encoding="utf-8")
    run_match = re.search(r"Dagster Run ID[：:]\s*`([0-9a-f-]{36})`", smoke)
    if run_match is None:
        raise RuntimeError("No Dagster Run ID was found in evidence/smoke.md.")

    run_id = run_match[1]
    run_dir = ARTIFACTS / "dagster-runs" / run_id
    state_file = run_dir / "state.json"
    if not state_file.is_file():
        raise FileNotFoundError(f"Dagster run {run_id} is missing in this checkout. Run dagster_smoke.py first.")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    remote = state.get("remote", {})
    if remote.get("step") != "verified" or not remote.get("sha256_verified") or remote.get("artifact") != "best_model":
        raise RuntimeError(f"Dagster run {run_id} has no verified ClearML checkpoint.")

    digest = state["training_sha256"]
    downloaded = resolve_run_path(run_dir, remote["download_path"])
    original = resolve_run_path(run_dir, state["training"]["best_pt"])
    if (
        downloaded == original
        or not downloaded.is_relative_to((run_dir / "clearml-download").resolve())
        or not downloaded.is_file()
        or not original.is_file()
        or sha256(downloaded) != digest
        or sha256(original) != digest
        or remote["downloaded_sha256"] != digest
        or digest not in smoke
        or remote["task_id"] not in smoke
    ):
        raise RuntimeError("The ClearML checkpoint or its provenance did not verify.")

    context = ARTIFACTS / "bento-build" / run_id
    (context / "model").mkdir(parents=True, exist_ok=True)
    for filename in ("service.py", "bentofile.yaml", "requirements.cpu.txt"):
        copyfile(ROOT / "deploy" / filename, context / filename)
    staged = context / "model" / "best.pt"
    copyfile(downloaded, staged)
    if sha256(staged) != digest:
        raise RuntimeError("Staged model SHA-256 verification failed.")

    write_json(context / "model_manifest.json", {
        "id": f"yolov8n:{remote['task_id']}:best_model",
        "dagster_run_id": run_id,
        "clearml_task_id": remote["task_id"],
        "clearml_artifact": remote["artifact"],
        "weights_sha256": digest,
    })
    return context


if __name__ == "__main__":
    print(prepare_bento())
