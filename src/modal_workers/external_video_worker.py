from __future__ import annotations

import base64
import hashlib
import os
import time
from pathlib import Path
from typing import Any

from .common import (
    app,
    external_image,
    kling_secret,
    production_volume,
    safe_id,
    seedance_secret,
)


def _data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _download(client: Any, url: str, output: Path) -> None:
    response = client.get(url)
    response.raise_for_status()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(response.content)


@app.function(image=external_image, secrets=[kling_secret],
              volumes={"/production": production_volume}, timeout=3600, max_containers=2)
def animate_kling(project_id: str, scene_number: int, prompt: str, duration: float,
                  model: str = "kling-v1-6", poll_seconds: int = 10) -> dict[str, object]:
    """Submit and poll Kling's documented image-to-video task API."""
    import httpx
    import jwt

    project_id = safe_id(project_id)
    access, secret = os.getenv("KLING_ACCESS_KEY"), os.getenv("KLING_SECRET_KEY")
    if not access or not secret:
        raise RuntimeError("NON_RETRYABLE: KLING_ACCESS_KEY and KLING_SECRET_KEY are required")
    now = int(time.time())
    token = jwt.encode({"iss": access, "exp": now + 1800, "nbf": now - 5}, secret,
                       algorithm="HS256", headers={"typ": "JWT"})
    base = os.getenv("KLING_BASE_URL", "https://api-singapore.klingai.com").rstrip("/")
    image = Path("/production") / project_id / "images" / f"scene_{scene_number:03}.png"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    with httpx.Client(headers=headers, timeout=300) as client:
        response = client.post(f"{base}/v1/videos/image2video", json={
            "model_name": model, "image": _data_url(image), "prompt": prompt,
            "duration": "10" if duration > 5 else "5", "mode": "pro",
        })
        response.raise_for_status()
        task_id = response.json().get("data", {}).get("task_id")
        if not task_id:
            raise RuntimeError(f"Kling did not return a task id: {response.text[:500]}")
        deadline = time.monotonic() + 3300
        while time.monotonic() < deadline:
            status_response = client.get(f"{base}/v1/videos/image2video/{task_id}")
            status_response.raise_for_status()
            data = status_response.json().get("data", {})
            status = data.get("task_status")
            if status == "succeed":
                url = data["task_result"]["videos"][0]["url"]
                output = Path("/production") / project_id / "animation" / f"scene_{scene_number:03}.mp4"
                _download(client, url, output)
                production_volume.commit()
                return {"path": str(output), "provider": "kling", "provider_job_id": task_id,
                        "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
            if status == "failed":
                raise RuntimeError(f"NON_RETRYABLE: Kling job {task_id} failed: {data}")
            time.sleep(poll_seconds)
    raise TimeoutError(f"Kling job {task_id} did not finish before timeout")


@app.function(image=external_image, secrets=[seedance_secret],
              volumes={"/production": production_volume}, timeout=3600, max_containers=2)
def animate_seedance(project_id: str, scene_number: int, prompt: str, duration: float,
                     model: str = "", poll_seconds: int = 10) -> dict[str, object]:
    """Submit and poll BytePlus ModelArk's asynchronous content-generation task API."""
    import httpx

    project_id = safe_id(project_id)
    api_key = os.getenv("SEEDANCE_API_KEY")
    model = model or os.getenv("SEEDANCE_MODEL", "")
    if not api_key or not model:
        raise RuntimeError("NON_RETRYABLE: SEEDANCE_API_KEY and SEEDANCE_MODEL are required")
    base = os.getenv("SEEDANCE_BASE_URL", "https://ark.ap-southeast.bytepluses.com/api/v3").rstrip("/")
    image = Path("/production") / project_id / "images" / f"scene_{scene_number:03}.png"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": _data_url(image)}},
    ]
    with httpx.Client(headers=headers, timeout=300) as client:
        response = client.post(f"{base}/contents/generations/tasks", json={
            "model": model, "content": content, "duration": round(duration),
            "ratio": "9:16",
        })
        response.raise_for_status()
        task_id = response.json().get("id")
        if not task_id:
            raise RuntimeError(f"Seedance did not return a task id: {response.text[:500]}")
        deadline = time.monotonic() + 3300
        while time.monotonic() < deadline:
            status_response = client.get(f"{base}/contents/generations/tasks/{task_id}")
            status_response.raise_for_status()
            data = status_response.json()
            status = data.get("status")
            if status == "succeeded":
                url = data["content"]["video_url"]
                output = Path("/production") / project_id / "animation" / f"scene_{scene_number:03}.mp4"
                _download(client, url, output)
                production_volume.commit()
                return {"path": str(output), "provider": "seedance",
                        "provider_job_id": task_id,
                        "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
            if status in {"failed", "cancelled"}:
                raise RuntimeError(f"NON_RETRYABLE: Seedance job {task_id} ended as {status}: {data}")
            time.sleep(poll_seconds)
    raise TimeoutError(f"Seedance job {task_id} did not finish before timeout")
