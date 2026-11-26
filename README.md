# 分布式与云计算实验预研

这个目录包含单节点 YOLO MLOps 预研的安装、GPU 训练、Dagster 和 ClearML 联调，以及 BentoML CPU 推理复现命令。课程指导书列出 Ubuntu 20.04 LTS 或 CentOS 8。本次本机验证使用 Ubuntu 24.04.5 LTS（WSL 2）、Python 3.10.22 和 RTX 5060 Laptop。RTX 5060 属于 Blackwell，本次以 PyTorch 官方支持该架构的 cu128 构建取代指导书示例中的 PyTorch 1.13.1 + CUDA 11.7。 [PyTorch 2.7 的 Blackwell 支持](https://pytorch.org/blog/pytorch-2-7/) · [PyTorch 2.7.1 的安装来源](https://pytorch.org/get-started/previous-versions/#v271)

## 获取项目

在 WSL 或 Linux 终端克隆仓库并进入项目根目录。

```bash
git clone https://github.com/Yuhuofri99-del/distributed-and-cloud-computing.git
cd distributed-and-cloud-computing
```

下文的命令都从项目根目录运行，也就是 `README.md`、`pyproject.toml` 和 `uv.lock` 所在的目录。克隆时可以自选目录名，另开终端时先进入自己的项目根目录。

换机器或移动项目后，在新目录按下文重建 `.venv`。训练环境支持 Linux x86_64（包括 WSL），需要可用的 NVIDIA CUDA。推理镜像使用 Linux amd64 和 CPU。

## 依赖和索引

| 包 | 锁定版本 |
| --- | --- |
| torch | `2.7.1+cu128` |
| torchvision | `0.22.1+cu128` |
| ultralytics | `8.3.235` |
| dagster | `1.11.16` |
| dagster-webserver | `1.11.16` |
| clearml | `2.0.2` |
| bentoml | `1.4.29` |

[pyproject.toml](pyproject.toml) 固定直接依赖及索引。[uv.lock](uv.lock) 锁定解析后的传递依赖、下载来源和校验值。仅 `torch` 和 `torchvision` 使用 PyTorch 官方 cu128 索引，其余包从 PyPI 安装。锁文件以 Linux x86_64 和 Python 3.10 为目标，已用 uv 0.13.10 验证。本机分段下载了八个较大的 PyPI wheel，按锁文件中的 SHA-256 校验后安装，随后用 `uv sync` 补齐并核对了全部依赖。 [PyTorch cu128 索引](https://download.pytorch.org/whl/cu128/) · [PyPI 索引](https://pypi.org/simple/) · [uv 按包固定索引](https://docs.astral.sh/uv/concepts/indexes/#pinning-a-package-to-an-index)

## 复现环境

若还没有安装 `uv`，可用下列命令装到个人目录并加入当前终端的 `PATH`。已有可从 `PATH` 调用的 `uv` 时，直接创建虚拟环境。 [uv 安装选项](https://docs.astral.sh/uv/reference/installer/)

```bash
curl -fsSL https://astral.sh/uv/install.sh |
  env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
export PATH="$HOME/.local/bin:$PATH"
```

首次建立环境时创建 `.venv`，再按锁文件安装。若已经有本项目的 Python 3.10.22 环境，从 `uv sync` 开始即可。`--inexact` 会保留创建环境时加入的 pip 等引导工具。

```bash
uv venv --python 3.10.22 --seed .venv
uv sync --locked --inexact --python .venv/bin/python
```

确认 Docker Engine 已启动且当前终端能访问它，再运行以下命令生成新的环境检查记录。在使用 Docker Desktop 的 WSL 环境中，先启动 Docker Desktop 并启用 WSL 集成。

```bash
set -o pipefail
mkdir -p evidence
{
  uv sync --locked --inexact --offline --python .venv/bin/python --check &&
    .venv/bin/python -u scripts/check_environment.py &&
    .venv/bin/clearml-init --help
} 2>&1 | tee evidence/environment.txt
```

检查包括 WSL、磁盘、NVIDIA 驱动、Docker Engine 与 Compose、`pip check`、关键模块导入，以及实际运行并同步读回的 PyTorch CUDA 张量求和与 torchvision CUDA NMS。原始输出见 [evidence/environment.txt](evidence/environment.txt)。

## 进入 Python 和配置 ClearML

在项目根目录激活环境。交互式 Python 用 `python` 启动，用 `Ctrl+D` 退出。

```bash
source .venv/bin/activate
python --version
python
```

Dagster 联调从项目根目录加载 `.clearml.conf`。激活环境后运行以下命令，将工作空间凭证粘贴到初始化向导。随后可在当前终端用 `CLEARML_CONFIG_FILE` 让其他 ClearML SDK 命令使用同一配置。项目的 `.gitignore` 已排除 `.clearml.conf`。 [ClearML SDK 初始化](https://clear.ml/docs/latest/docs/clearml_sdk/clearml_sdk_setup/#local-python)

```bash
(umask 077 && clearml-init --file "$PWD/.clearml.conf")
export CLEARML_CONFIG_FILE="$PWD/.clearml.conf"
```

## GPU 单轮基准

在项目根目录使用锁定环境运行。

```bash
.venv/bin/python train_yolo.py --epochs 1 --imgsz 640 --batch 4 --device 0 --seed 42
```

[train_yolo.py](train_yolo.py) 也提供 `train_yolo(TrainingConfig(...))`。Dagster 可以导入这两个名称来调用同一个入口，并使用返回的指标、`best_pt` 和日志路径。命令行还会更新 [evidence/benchmark.json](evidence/benchmark.json)。每次运行在 `artifacts/runs/` 下有独立目录，保留实际数据 YAML、`args.yaml`、`results.csv`、训练日志和模型权重。

计时默认使用 FP32、两个数据加载 worker 和单张 CUDA 卡。FP32 可以跳过 Ultralytics 的 AMP 自检及其额外模型下载。独立基准使用本地日志，关闭 Ultralytics 的自动 ClearML 记录。 [Ultralytics 8.3.235 的 AMP 检查](https://github.com/ultralytics/ultralytics/blob/v8.3.235/ultralytics/utils/checks.py#L737)

| 记录字段 | 计时或统计范围 |
| --- | --- |
| `prepare_seconds` | 准备数据及初始权重，包含下载或缓存检查、解压、校验和初始模型加载。 |
| `epoch_seconds` | 从本轮训练批次开始前，到本轮验证和保存权重结束。两个边界都同步 CUDA。 |
| `train_total_seconds` | 完整的 `train()` 调用，包含训练初始化和对 `best.pt` 的最终再验证。首次初始化可能含字体下载等一次性开销。 |
| `peak_allocated_mib` | 该轮计时区间内，当前进程的 PyTorch 峰值已分配 GPU 显存。 |
| `mAP50` | 最终对 `best.pt` 验证得到的 mAP50。 |

COCO128 和初始权重缓存于 `artifacts/assets/`。记录中分别标明权重、数据归档和已解压数据的缓存命中情况。COCO128 默认训练和验证使用同一组 128 张图像，适合验证实验流程。 [COCO128 数据划分](https://docs.ultralytics.com/datasets/detect/coco128/#dataset-structure) · [训练回调顺序](https://docs.ultralytics.com/usage/callbacks/#trainer-callbacks)

新生成的数据 YAML 以自身所在目录为基准定位图片，训练 JSON 中的项目文件路径以项目根目录为基准。仓库附带的原始基准和环境日志保留了当时实测的路径。

## Dagster 与 ClearML 联调

完成 ClearML 配置后运行以下命令。Dagster 依次运行数据准备、GPU 训练评估、ClearML 发布与验证。每次执行会创建一个 Dagster 运行，进入发布步骤后会在 `YOLO-MLOps-Experiment` 创建一个 ClearML 任务。

```bash
.venv/bin/python dagster_smoke.py
```

运行结果写入 `evidence/smoke.md`，仓库中已有的 [验收记录](evidence/smoke.md) 对应原始预研。每次运行的本地权重、训练日志、远端下载文件及阶段记录按 Dagster Run ID 保存到 `artifacts/dagster-runs/`。Dagster 的本地实例保存在 `artifacts/dagster-home/`。`artifacts/` 由各自的运行生成。发布步骤按任务 ID 从 ClearML 重新读取参数、指标和产物，再对比训练权重和下载文件的 SHA-256。 [ClearML 产物上传与下载](https://clear.ml/docs/latest/docs/guides/reporting/using_artifacts/)

完成一次本地联调后，从项目根目录启动 Dagster 界面，再打开本次验收记录里的运行链接。

```bash
DAGSTER_HOME="$PWD/artifacts/dagster-home" .venv/bin/dagster dev -m dagster_smoke -a defs -h 127.0.0.1 -p 3000
```

## BentoML CPU 推理

从新克隆的项目开始时，先完成上面的 Dagster 与 ClearML 联调，再准备构建上下文并启动本地服务。准备工具根据本次 `evidence/smoke.md` 中的 Dagster Run ID 找到本地产物，核对下载权重、训练权重和验收记录中的哈希，再复制下载权重和来源清单。Bento 打包范围由构建配置指定。 [bentofile.yaml](deploy/bentofile.yaml)

在另一个目录复用已验收的模型时，将同一 Run 的 `artifacts/dagster-runs/<Run ID>/` 和对应的 `evidence/smoke.md` 一并复制。Bento 准备工具会在当前项目中查找该 Run 的两份权重，并重新核对 SHA-256。

```bash
export BENTOML_HOME="$PWD/artifacts/bento-home"
export BENTOML_DO_NOT_TRACK=true
build_context=$(.venv/bin/python -m deploy.prepare_bento)
.venv/bin/bentoml serve "$build_context" --host 127.0.0.1 --port 3001
```

服务接收 multipart 表单字段 `image`。响应包含类别、置信度和原图像素坐标下的 `bbox_xyxy`，并附带 Dagster Run ID、ClearML Task ID、产物名和模型 SHA-256。两种运行方式都显式在 CPU 推理。Docker 镜像面向 Linux amd64，使用 [CPU 依赖清单](deploy/requirements.cpu.txt) 中的 PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 Ultralytics 8.3.235。 [官方 PyTorch 版本和 CPU 索引](https://pytorch.org/get-started/previous-versions/#v271)

等待本地服务就绪后，另开终端进入项目根目录，执行本地请求，再构建 Bento 与 Docker 镜像。命令从本次验收记录读取 Run ID，并据此生成版本标签和容器名。已有同标签镜像时，可跳过构建和容器化两条命令。 [BentoML 构建与容器化命令](https://docs.bentoml.com/en/latest/reference/bentoml/cli.html)

```bash
run_id=$(awk -F '`' '$1 ~ /^- Dagster Run ID/ { print $2; exit }' evidence/smoke.md)
bento_tag="yolov8n_cpu:run-${run_id%%-*}-cpu1"
container_name="yolo-mlops-cpu-${run_id%%-*}"
export BENTOML_HOME="$PWD/artifacts/bento-home"
export BENTOML_DO_NOT_TRACK=true

.venv/bin/python -m deploy.smoke_predict local --run-id "$run_id"
.venv/bin/bentoml build "artifacts/bento-build/$run_id" --version "${bento_tag#*:}"
.venv/bin/bentoml containerize "$bento_tag" --opt progress=plain
docker run --detach --name "$container_name" --publish 127.0.0.1:3002:3000 \
  --env BENTOML_DO_NOT_TRACK=true "$bento_tag" serve
for attempt in {1..30}; do
  curl -fsS --max-time 3 http://127.0.0.1:3002/readyz && break
  sleep 1
done
.venv/bin/python -m deploy.smoke_predict container --run-id "$run_id" \
  --bento-tag "$bento_tag" --container-name "$container_name"
```

两个测试都使用 Ultralytics wheel 附带的公开 `bus.jpg`。实测的 HTTP 状态、两份 JSON 响应、图片哈希、运行时版本和镜像 ID 保存在 `evidence/predict.json`。手动发起请求时，可用 `curl -F 'image=@bus.jpg;type=image/jpeg' http://127.0.0.1:3002/predict`，并把 `bus.jpg` 换成实际图片路径。要在同学的 CPU 机器上复验现成镜像，可以通过 `docker save` 和 `docker load` 传递镜像，再用上面的容器启动命令和手动请求命令。 [原始推理响应](evidence/predict.json)
