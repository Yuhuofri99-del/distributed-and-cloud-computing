"""CPU object detection for the verified YOLOv8n checkpoint."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import gettempdir

import bentoml
from PIL import Image


BUNDLE = Path(__file__).resolve().parent


@bentoml.service(name="yolov8n_cpu", workers=1)
class YoloService:
    def __init__(self) -> None:
        import torch

        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(gettempdir()) / "yolov8n-bento"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO, settings

        settings.update({"clearml": False, "sync": False})
        torch.set_num_threads(2)
        self.provenance = json.loads((BUNDLE / "model_manifest.json").read_text(encoding="utf-8"))
        weights = BUNDLE / "model" / "best.pt"
        with weights.open("rb") as source:
            digest = hashlib.sha256(source.read()).hexdigest()
        if digest != self.provenance["weights_sha256"]:
            raise RuntimeError("Bundled checkpoint does not match the verified SHA-256.")

        self.model = YOLO(str(weights), task="detect")
        self.runtime = {
            "python": platform.python_version(),
            "bentoml": version("bentoml"),
            "torch": torch.__version__,
            "torchvision": version("torchvision"),
            "ultralytics": version("ultralytics"),
            "torch_cuda_build": torch.version.cuda,
        }

    @bentoml.api
    def predict(self, image: Image.Image) -> dict:
        rgb = image.convert("RGB")
        result = self.model.predict(rgb, device="cpu", imgsz=640, conf=0.25, verbose=False)[0]
        detections = []
        for class_id, confidence, coordinates in zip(
            result.boxes.cls.int().tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()
        ):
            detections.append({
                "class_id": class_id,
                "class_name": result.names[class_id],
                "confidence": confidence,
                "bbox_xyxy": coordinates,
            })
        return {
            "model": self.provenance,
            "device": "cpu",
            "runtime": self.runtime,
            "image": {"width": rgb.width, "height": rgb.height},
            "detections": detections,
        }
