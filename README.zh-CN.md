# Shot Detection Python

[![PyPI version](https://img.shields.io/pypi/v/shot-detection.svg)](https://pypi.org/project/shot-detection/)

[English](README.md) | 简体中文

用于镜头边界检测的独立 Python 包。

它会读取视频文件，基于低分辨率 RGB 帧运行 TransNetV2 风格的 ONNX 推理，并返回带毫秒级时间戳的镜头片段范围。

由 [Seeknetic](https://www.seeknetic.com/) 构建。如果你希望让视频镜头可搜索，并支持更专业的视频理解工作流，欢迎访问 [seeknetic.com](https://www.seeknetic.com/)。

## 功能概览

- 使用 `ffprobe` 探测输入视频信息
- 使用 `ffmpeg` 提取低分辨率视频帧
- 执行滑动窗口 ONNX 推理
- 查找镜头边界
- 转换为 `{start_ms, end_ms}` 形式的镜头片段

## 安装

```bash
pip install shot-detection
```

从 `shot_detection` 导入：

```python
from shot_detection import ShotDetector
```

你还需要安装：

- `ffmpeg`
- `ffprobe`

首次运行时，本包会自动下载默认模型：

- URL：`https://download.shotai.io/model/shot-detection/transnetv2_open_fp16.onnx`
- 缓存目录：
  - Linux/macOS：`~/.cache/shot-detection/models/`
  - Windows：`%LOCALAPPDATA%\\shot-detection\\models\\`

可以通过 `SHOT_DETECTION_CACHE_DIR` 覆盖默认缓存根目录。

## 基础用法

```python
from shot_detection import ShotDetector

detector = ShotDetector()
shots = detector.detect("/path/to/video.mp4")

for shot in shots:
    print(shot.start_ms, shot.end_ms)
```

## 进阶用法

```python
from shot_detection import detect_shots

shots = detect_shots(
    video_path="/path/to/video.mp4",
    threshold=0.5,
    min_shot_duration_ms=500,
)
```

## 自定义模型路径

```python
from shot_detection import ShotDetector

detector = ShotDetector(model_path="/path/to/custom-transnetv2.onnx")
```

## 注意事项

- 本包期望 ONNX 模型输入支持 `48x27` RGB 的 100 帧窗口。
- `ffmpeg` 解码会自适应：优先使用系统原生硬件解码；不可用时会自动回退到软件解码。
- 默认解码计划中有意不包含 CUDA。

## 与 Seeknetic SDK 集成

如果你希望在镜头边界检测之后执行镜头级 embedding 或 tagging 任务，可以将本包与 [Seeknetic Python SDK](https://pypi.org/project/seeknetic/) 结合使用。

完整工作流见 [docs/seeknetic-sdk-integration.zh-CN.md](docs/seeknetic-sdk-integration.zh-CN.md)。

单独安装 SDK：

```bash
pip install seeknetic
```

调用 SDK 前设置 `SEEKNETIC_API_KEY`：

```bash
export SEEKNETIC_API_KEY="your_api_key"
```

使用该能力需要付费 Seeknetic 账号和 API 访问权限。你可以在 [accounts.seeknetic.com](https://accounts.seeknetic.com/) 获取 API key。

### 快速示例

```python
import os
import uuid

from seeknetic import Seeknetic
from shot_detection import ShotDetector

video_path = "/path/to/video.mp4"
shots = ShotDetector().detect(video_path)
client = Seeknetic(api_key=os.environ["SEEKNETIC_API_KEY"])
submitted_requests = {}

for shot in shots:
    request_id = str(uuid.uuid4())
    submitted_requests[shot.index] = {
        "request_id": request_id,
        "start_ms": shot.start_ms,
        "end_ms": shot.end_ms,
    }

    upload = client.preprocess_and_upload(
        video_path=video_path,
        service="embedding",
        request_id=request_id,
        start_ms=shot.start_ms,
        end_ms=shot.end_ms,
    )

    client.video_embedding.encode_video.submit_async(
        tensor={
            "video_input_key": upload.r2_keys["video_input"],
            "audio_input_key": upload.r2_keys["audio_input"],
        },
        request_id=upload.request_id,
    )

print(submitted_requests)
```

如果要做 tagging，可将 `service="embedding"` 改为 `service="tagging"`，并使用 `client.video_tagging.submit_async_job(...)`。
