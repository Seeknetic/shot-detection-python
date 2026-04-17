# Seeknetic SDK 集成指南

[English](seeknetic-sdk-integration.md) | 简体中文

本指南介绍如何将 `shot-detection` 与 [Seeknetic Python SDK](https://pypi.org/project/seeknetic/) 结合，用于镜头级 embedding 或 tagging 工作流。

## 前置要求

单独安装 SDK：

```bash
pip install seeknetic
```

调用 SDK 前设置 `SEEKNETIC_API_KEY`：

```bash
export SEEKNETIC_API_KEY="your_api_key"
```

使用该能力需要付费 Seeknetic 账号和 API 访问权限。你可以在 [accounts.seeknetic.com](https://accounts.seeknetic.com/) 获取 API key。

## 镜头级 embedding 工作流

常见流程如下：

1. 使用 `shot-detection` 在本地检测镜头范围
2. 将每个镜头范围作为独立的 Seeknetic embedding 任务提交
3. 轮询异步任务状态
4. 读取 embedding 结果，并映射回原始镜头范围

### 第 1 步：在本地检测镜头

```python
from shot_detection import ShotDetector

video_path = "/path/to/video.mp4"

detector = ShotDetector()
shots = detector.detect(video_path)

for shot in shots:
    print(shot.index, shot.start_ms, shot.end_ms)
```

### 第 2 步：为每个镜头提交一个 embedding 任务

```python
import os
import uuid

from seeknetic import Seeknetic
from shot_detection import ShotDetector

video_path = "/path/to/video.mp4"

detector = ShotDetector()
shots = detector.detect(video_path)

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

    job = client.video_embedding.encode_video.submit_async(
        tensor={
            "video_input_key": upload.r2_keys["video_input"],
            "audio_input_key": upload.r2_keys["audio_input"],
        },
        request_id=upload.request_id,
    )

    print(
        shot.index,
        shot.start_ms,
        shot.end_ms,
        job.request_id,
        job.status,
    )
```

### 第 3 步：轮询每个异步任务，直到处理完成

```python
import os
import time

from seeknetic import Seeknetic

client = Seeknetic(api_key=os.environ["SEEKNETIC_API_KEY"])

for shot_index, item in submitted_requests.items():
    request_id = item["request_id"]

    while True:
        status = client.async_status.retrieve(request_id)
        print(shot_index, request_id, status.status)

        if status.status == "completed":
            break
        if status.status in {"failed", "cancelled"}:
            raise RuntimeError(f"Embedding job failed for shot {shot_index}: {request_id}")

        time.sleep(2)
```

### 第 4 步：读取 embedding 结果并映射回镜头

```python
import os

from seeknetic import Seeknetic

client = Seeknetic(api_key=os.environ["SEEKNETIC_API_KEY"])
shot_embeddings = []

for shot_index, item in submitted_requests.items():
    status = client.async_status.retrieve(item["request_id"])

    if status.status != "completed":
        continue

    shot_embeddings.append(
        {
            "shot_index": shot_index,
            "request_id": item["request_id"],
            "start_ms": item["start_ms"],
            "end_ms": item["end_ms"],
            "embedding": status.embedding,
        }
    )

for item in shot_embeddings:
    print(item["shot_index"], item["start_ms"], item["end_ms"])
    print(item["embedding"])
```

实际使用中，通常会将 `request_id`、`shot_index`、`start_ms` 和 `end_ms` 一起持久化，方便后续把返回的 embedding 准确映射回对应镜头片段。

## 镜头级 tagging 工作流

如果你需要标签而不是 embedding，流程类似：

- 在 `client.preprocess_and_upload(...)` 中使用 `service="tagging"`
- 使用 `client.video_tagging.submit_async_job(...)` 提交异步任务
- 使用 `client.async_status.retrieve(request_id)` 查询结果
- 在任务状态变为 `completed` 后读取 `status.tags`

对于本地视频，本包通常先用于提供精确的镜头范围，然后 Seeknetic tagging 可以在每个检测到的镜头窗口上运行。

## 集成说明

- 对于本地视频文件，推荐的 SDK 流程是先调用 `preprocess_and_upload(...)`，再使用返回的 artifact keys 提交异步任务。
- `service` 参数必须与下游 API 调用匹配：
  - `service="embedding"` 对应 `client.video_embedding.encode_video.submit_async(...)`
  - `service="tagging"` 对应 `client.video_tagging.submit_async_job(...)`
- 镜头级 `request_id` 应保持唯一。使用 `uuid.uuid4()` 是一个简单且适合异步结果查询的默认选择。
- `ShotDetector` 只返回镜头边界和时间范围。Seeknetic 负责上传、远程处理和结果获取。
- 如果视频已经托管在远程地址上，Seeknetic SDK 也支持通过 `video_url` 直接提交。对本包而言，本地视频工作流通常更合适，因为你已经通过镜头检测得到了精确的 `start_ms` / `end_ms` 范围。
