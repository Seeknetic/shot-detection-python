# Shot Detection Python

[![PyPI version](https://img.shields.io/pypi/v/shot-detection.svg)](https://pypi.org/project/shot-detection/)

Standalone Python package for shot boundary detection.

It takes a video file, runs TransNetV2-style ONNX inference on low-resolution RGB frames, and returns shot ranges with millisecond timestamps.

Built by [Seeknetic](https://www.seeknetic.com/). If you want to make video shots searchable and enable more professional video understanding workflows, visit [seeknetic.com](https://www.seeknetic.com/).

## What it does

- Probes the input video with `ffprobe`
- Extracts low-resolution frames with `ffmpeg`
- Runs sliding-window ONNX inference
- Finds shot boundaries
- Converts them into `{start_ms, end_ms}` shot segments

## Installation

```bash
pip install shot-detection
```

Import from `shot_detection`:

```python
from shot_detection import ShotDetector
```

You also need:

- `ffmpeg`
- `ffprobe`

On first run, the package downloads the default model automatically:

- URL: `https://download.shotai.io/model/shot-detection/transnetv2_open_fp16.onnx`
- cache dir:
  - Linux/macOS: `~/.cache/shot-detection/models/`
  - Windows: `%LOCALAPPDATA%\\shot-detection\\models\\`

You can override the cache root with `SHOT_DETECTION_CACHE_DIR`.

## Usage

```python
from shot_detection import ShotDetector

detector = ShotDetector()
shots = detector.detect("/path/to/video.mp4")

for shot in shots:
    print(shot.start_ms, shot.end_ms)
```

## Advanced usage

```python
from shot_detection import detect_shots

shots = detect_shots(
    video_path="/path/to/video.mp4",
    threshold=0.5,
    min_shot_duration_ms=500,
)
```

## Custom model path

```python
from shot_detection import ShotDetector

detector = ShotDetector(model_path="/path/to/custom-transnetv2.onnx")
```

## Notes

- The package expects the ONNX model input to accept 100-frame windows at `48x27` RGB.
- `ffmpeg` decode is adaptive: it prefers system-native hardware decoding when available and falls back to software decoding automatically.
- CUDA is intentionally not part of the default decode plan.

## Integration with Seeknetic SDK

If you want to run shot-level embedding or tagging jobs after boundary detection, you can combine this package with the [Seeknetic Python SDK](https://pypi.org/project/seeknetic/).

Install the SDK separately:

```bash
pip install seeknetic
```

The SDK expects a `SEEKNETIC_API_KEY` environment variable:

```bash
export SEEKNETIC_API_KEY="your_api_key"
```

You can get an API key at [accounts.seeknetic.com](https://accounts.seeknetic.com/). This is a paid service.

### Shot-level embedding workflow

This is a practical way to make detected shots searchable: first detect shot ranges locally, then submit each shot as a separate Seeknetic embedding job using `start_ms` and `end_ms`.

Step 1: detect shots locally.

```python
from shot_detection import ShotDetector

video_path = "/path/to/video.mp4"

detector = ShotDetector()
shots = detector.detect(video_path)

for shot in shots:
    print(shot.index, shot.start_ms, shot.end_ms)
```

Step 2: submit one Seeknetic embedding job per shot.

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

Step 3: poll each async job until Seeknetic finishes processing.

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

Step 4: read the embedding result and associate it back to the original shot range.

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

In practice, you would usually persist `request_id`, `shot_index`, `start_ms`, and `end_ms` together so the returned embedding can be mapped back to the correct shot segment later.

### Shot-level tagging workflow

If you want tags instead of embeddings, the flow is the same:

- use `service="tagging"` in `client.preprocess_and_upload(...)`
- submit the async job with `client.video_tagging.submit_async_job(...)`
- query the result with `client.async_status.retrieve(request_id)`
- read `status.tags` after the job reaches `completed`

For local videos, this package is typically used to provide precise shot ranges first, and then Seeknetic tagging can run on each detected shot window.

## Seeknetic integration notes

- For local video files, the recommended SDK flow is `preprocess_and_upload(...)` first, then submit an async job with the returned artifact keys.
- The `service` parameter must match the downstream API call:
  - `service="embedding"` pairs with `client.video_embedding.encode_video.submit_async(...)`
  - `service="tagging"` pairs with `client.video_tagging.submit_async_job(...)`
- A shot-level `request_id` should be unique. Using `uuid.uuid4()` is a simple default and works well with async result lookup.
- `ShotDetector` only returns shot boundaries and time ranges. Seeknetic handles upload, remote processing, and result retrieval.
- If your video is already hosted remotely, the Seeknetic SDK also supports direct submission with `video_url`. For this package, the local-video workflow is usually the best fit because you already have exact `start_ms` / `end_ms` ranges from shot detection.
