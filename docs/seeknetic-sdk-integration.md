# Seeknetic SDK Integration

English | [简体中文](seeknetic-sdk-integration.zh-CN.md)

This guide shows how to combine `shot-detection` with the [Seeknetic Python SDK](https://pypi.org/project/seeknetic/) for shot-level embedding or tagging workflows.

## Requirements

Install the SDK separately:

```bash
pip install seeknetic
```

Set `SEEKNETIC_API_KEY` before calling the SDK:

```bash
export SEEKNETIC_API_KEY="your_api_key"
```

A paid Seeknetic account and API access are required. You can get an API key from [accounts.seeknetic.com](https://accounts.seeknetic.com/).

## Shot-level embedding workflow

A common workflow is:

1. Detect shot ranges locally with `shot-detection`
2. Submit each shot range as a separate Seeknetic embedding job
3. Poll the async job status
4. Read the embedding result and map it back to the original shot range

### Step 1: detect shots locally

```python
from shot_detection import ShotDetector

video_path = "/path/to/video.mp4"

detector = ShotDetector()
shots = detector.detect(video_path)

for shot in shots:
    print(shot.index, shot.start_ms, shot.end_ms)
```

### Step 2: submit one embedding job per shot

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

### Step 3: poll each async job until processing finishes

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

### Step 4: read embedding results and map them back to shots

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

In practice, you will usually persist `request_id`, `shot_index`, `start_ms`, and `end_ms` together so the returned embedding can be mapped back to the correct shot segment later.

## Shot-level tagging workflow

If you want tags instead of embeddings, the flow is similar:

- use `service="tagging"` in `client.preprocess_and_upload(...)`
- submit the async job with `client.video_tagging.submit_async_job(...)`
- query the result with `client.async_status.retrieve(request_id)`
- read `status.tags` after the job reaches `completed`

For local videos, this package is typically used to provide precise shot ranges first, and then Seeknetic tagging can run on each detected shot window.

## Integration notes

- For local video files, the recommended SDK flow is `preprocess_and_upload(...)` first, then submit an async job with the returned artifact keys.
- The `service` parameter must match the downstream API call:
  - `service="embedding"` pairs with `client.video_embedding.encode_video.submit_async(...)`
  - `service="tagging"` pairs with `client.video_tagging.submit_async_job(...)`
- A shot-level `request_id` should be unique. Using `uuid.uuid4()` is a simple default and works well with async result lookup.
- `ShotDetector` only returns shot boundaries and time ranges. Seeknetic handles upload, remote processing, and result retrieval.
- If your video is already hosted remotely, the Seeknetic SDK also supports direct submission with `video_url`. For this package, the local-video workflow is usually the best fit because you already have exact `start_ms` / `end_ms` ranges from shot detection.
