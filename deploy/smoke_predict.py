"""Send an actual request and record the response from each deployment."""

import argparse
from importlib.util import find_spec
import json
import math
from pathlib import Path
from subprocess import check_output

import requests

from train_yolo import ARTIFACTS, ROOT, sha256, write_json


RECORD = ROOT / "evidence" / "predict.json"
ENDPOINTS = {"local": "http://127.0.0.1:3001/predict", "container": "http://127.0.0.1:3002/predict"}


def predict(url: str, sample: Path, model: dict) -> dict:
    with sample.open("rb") as image:
        reply = requests.post(url, files={"image": (sample.name, image, "image/jpeg")}, timeout=30)
    reply.raise_for_status()
    result = reply.json()
    if reply.status_code != 200 or result["device"] != "cpu" or result["model"] != model:
        raise RuntimeError("The service did not return the expected model and CPU device.")
    if not result["detections"]:
        raise RuntimeError("No objects were detected in the public sample.")
    for detection in result["detections"]:
        left, top, right, bottom = detection["bbox_xyxy"]
        if not (
            0 <= left <= right <= result["image"]["width"]
            and 0 <= top <= bottom <= result["image"]["height"]
            and 0 <= detection["confidence"] <= 1
            and detection["class_name"]
        ):
            raise RuntimeError("The service returned an invalid detection.")
    return {"url": url, "http_status": reply.status_code, "response": result}


def verify_container(name: str, tag: str) -> dict:
    info = json.loads(check_output(["docker", "inspect", "--type", "container", name]))[0]
    image_id = check_output(["docker", "image", "inspect", "--format", "{{.Id}}", tag], text=True).strip()
    bindings = info["NetworkSettings"]["Ports"]["3000/tcp"]
    if (
        bindings != [{"HostIp": "127.0.0.1", "HostPort": "3002"}]
        or info["Image"] != image_id
        or info["HostConfig"].get("DeviceRequests")
        or any(mount["Type"] == "bind" for mount in info["Mounts"])
    ):
        raise RuntimeError("Container image, device, mounts or port binding differ from the test plan.")
    return {"tag": tag, "id": image_id, "container": name, "binding": "127.0.0.1:3002->3000/tcp"}


def compare_responses(local: dict, container: dict) -> None:
    if local["image"] != container["image"]:
        raise RuntimeError("The services returned different image dimensions.")
    keys = lambda item: (item["class_id"], item["bbox_xyxy"])
    left = sorted(local["detections"], key=keys)
    right = sorted(container["detections"], key=keys)
    if len(left) != len(right):
        raise RuntimeError("The services returned different detection counts.")
    for a, b in zip(left, right):
        if (
            (a["class_id"], a["class_name"]) != (b["class_id"], b["class_name"])
            or not math.isclose(a["confidence"], b["confidence"], abs_tol=1e-4)
            or any(not math.isclose(x, y, abs_tol=0.1) for x, y in zip(a["bbox_xyxy"], b["bbox_xyxy"]))
        ):
            raise RuntimeError("Local and container detections did not match within tolerance.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=ENDPOINTS)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--bento-tag")
    parser.add_argument("--container-name")
    args = parser.parse_args()

    manifest = ARTIFACTS / "bento-build" / args.run_id / "model_manifest.json"
    model = json.loads(manifest.read_text(encoding="utf-8"))
    if args.target == "container" and (not args.container_name or not args.bento_tag):
        parser.error("Container mode requires --container-name and --bento-tag.")
    sample = Path(find_spec("ultralytics").origin).parent / "assets" / "bus.jpg"
    sample_info = {
        "filename": sample.name,
        "sha256": sha256(sample),
        "source": "https://github.com/ultralytics/ultralytics/blob/v8.3.235/ultralytics/assets/bus.jpg",
    }
    result = predict(ENDPOINTS[args.target], sample, model)
    if args.target == "local":
        evidence = {"model": model, "sample": sample_info, "local": result}
    else:
        evidence = json.loads(RECORD.read_text(encoding="utf-8"))
        if evidence["model"] != model or evidence["sample"] != sample_info:
            raise RuntimeError("The previous local test used a different model or sample.")
        runtime = result["response"]["runtime"]
        if runtime["torch"] != "2.7.1+cpu" or runtime["torch_cuda_build"] is not None:
            raise RuntimeError("The image did not use the intended CPU PyTorch wheel.")
        evidence["bento_tag"] = args.bento_tag
        evidence["docker_image"] = verify_container(args.container_name, args.bento_tag)
        evidence["container"] = result
        compare_responses(evidence["local"]["response"], result["response"])
        evidence["comparison"] = "matched (confidence ≤ 0.0001; box coordinates ≤ 0.1 px)"
    write_json(RECORD, evidence)
    print(f"{args.target}: HTTP {result['http_status']}, {len(result['response']['detections'])} detections")


if __name__ == "__main__":
    main()
