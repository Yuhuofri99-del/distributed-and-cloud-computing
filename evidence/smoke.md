# Dagster 与 ClearML 单节点验收

- Dagster Run ID：`d6a25e29-6107-4d20-830d-0a4152a275db`
- Dagster 运行状态：**成功**
- ClearML 项目：`YOLO-MLOps-Experiment`
- ClearML Task ID：`94c758d0219b4a8882a89ba2666a00a5`
- 产物名：`best_model`
- GPU 与训练参数：NVIDIA GeForce RTX 5060 Laptop GPU，`{'epochs': 1, 'imgsz': 640, 'batch': 4, 'device': 'cuda:0', 'seed': 42, 'workers': 2, 'amp': False}`
- mAP50：0.619846
- 数据和权重准备 0.062 秒，单轮 7.307 秒，`train()` 总计 11.902 秒
- 本地训练权重 SHA-256：`231e7464fdd0271214c6654c8d7a57a1c8a0674646bc8903dcfd3daa34498296`
- [本地 best.pt](<../artifacts/dagster-runs/d6a25e29-6107-4d20-830d-0a4152a275db/yolov8n-8sxwpcvh/weights/best.pt>) · [训练日志](<../artifacts/dagster-runs/d6a25e29-6107-4d20-830d-0a4152a275db/yolov8n-8sxwpcvh/train.log>)
- 远端下载权重 SHA-256：`231e7464fdd0271214c6654c8d7a57a1c8a0674646bc8903dcfd3daa34498296`
- 权重哈希校验：**一致**
- [本次从 ClearML 下载的权重](<../artifacts/dagster-runs/d6a25e29-6107-4d20-830d-0a4152a275db/clearml-download/best.pt>)
- 已从 ClearML 读回训练参数、mAP50 和耗时。
- ClearML 发布与回读：**通过**
- [查看 ClearML 任务](https://app.clear.ml/projects/205166aa81c64d328788d5f361cc5efa/experiments/94c758d0219b4a8882a89ba2666a00a5/output/log)

## 查看 Dagster 运行

从项目根目录启动本地界面。

```bash
DAGSTER_HOME="$PWD/artifacts/dagster-home" .venv/bin/dagster dev -m dagster_smoke -a defs -h 127.0.0.1 -p 3000
```

[查看此次 Dagster 运行](http://localhost:3000/runs/d6a25e29-6107-4d20-830d-0a4152a275db)

## BentoML 和 Docker 推理验收

- Bento 标签和 Docker 镜像标签均为 `yolov8n_cpu:run-d6a25e29-cpu1`，BentoML 版本为 `1.4.29`。
- Docker 镜像 ID 为 `sha256:c72b0a1c6a1211ce8130b19e092e35f2926f8eae75b4dfed4796f04da05877df`。容器 `yolo-mlops-cpu-d6a25e29` 的发布端口为 `127.0.0.1:3002->3000/tcp`。
- 模型标识为 `yolov8n:94c758d0219b4a8882a89ba2666a00a5:best_model`，包内权重 SHA-256 为 `231e7464fdd0271214c6654c8d7a57a1c8a0674646bc8903dcfd3daa34498296`。
- 使用同一张公开 `bus.jpg`，SHA-256 为 `c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63`。
- 本地 `POST /predict` 返回 HTTP 200，Docker `POST /predict` 返回 HTTP 200。
- 两边均在 CPU 上检测到 1 辆公交车和 4 人。检测类别一致，置信度和边框坐标通过容差比较。
- 容器实测使用 Python `3.10.22`、PyTorch `2.7.1+cpu`、torchvision `0.22.1+cpu` 和 Ultralytics `8.3.235`。
- 已核对镜像的项目文件清单和容器挂载。模型、服务和来源清单在镜像内，凭证、数据集和训练日志保留在项目环境中。

两个服务就绪后，从项目根目录复跑以下请求。这些命令对应本次验收的运行与容器，复现新运行时按 README 使用新 Run ID 和标签。 [README](../README.md) · [本次实际响应](predict.json)

```bash
.venv/bin/python -m deploy.smoke_predict local --run-id d6a25e29-6107-4d20-830d-0a4152a275db
.venv/bin/python -m deploy.smoke_predict container --run-id d6a25e29-6107-4d20-830d-0a4152a275db \
  --bento-tag yolov8n_cpu:run-d6a25e29-cpu1 --container-name yolo-mlops-cpu-d6a25e29
```
