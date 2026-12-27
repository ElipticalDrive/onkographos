# Dataset Build Pipeline

Also called: build_dataset workflow

## Overview
The Dataset Build Pipeline orchestrates the creation of a 3D Gaussian Splatting (3DGS) dataset by managing the lifecycle of a build session, from initialization through point sampling and sequential rendering to final output writing [S1, unofficial]. It provides the procedural workflow for constructing the dataset files rather than just filtering existing ones [S1, unofficial], distinguishing it from [Novel View Synthesis Rendering](6402-novel-view-synthesis-rendering.md) and [Replica Dataset Preparation](12080-replica-dataset-preparation.md).

## How it works
**Inputs and Outputs:**
*   **Inputs:** A scene object, a target collection object, a dataset settings snapshot, an output directory path, and sampling parameters [S1, unofficial].
*   **Outputs:** A directory structure containing rendered images, camera information, and diagnostic logs [S1, unofficial].

**Data Structures:**
The core state is held in a `BuildSession` object with the following fields [S1, unofficial]:
*   `scene`: Object representing the 3D scene.
*   `target_collection`: Object representing the collection of assets.
*   `snapshot`: `DatasetSettingsSnapshot` object containing configuration.
*   `output_dir`: `Path` to the final output directory.
*   `images_dir`: `Path` to the subdirectory for rendered images.
*   `render_state`: `RenderState` object tracking rendering progress.
*   `temp_camera_obj`: Temporary camera object for sampling.
*   `focus_point`: `Vector` defining the center of interest.
*   `camera_info`: `dict` storing camera parameters.
*   `diagnostics`: `DiagnosticsSession` for logging.
*   `samples`: `list[CameraSample]` of generated camera poses.
*   `frames`: `list[dict]` of frame metadata.
*   `warnings`: `list[WarningRecord]` of issues encountered.
*   `warning_keys`: `set[str]` of unique warning identifiers.
*   `point_state`: `PointSamplingState | None` holding mesh data and sampling parameters.

**Steps:**
1.  **Initialize:** Call `begin_dataset_build` to create the `BuildSession` with the target collection, settings, output directory, temporary camera, and initial camera samples [S1, unofficial].
2.  **Prepare Sampling:** Call `prepare_point_sampling` to populate `session.point_state` with mesh data and sampling parameters [S1, unofficial].
3.  **Generate Points:** Call `run_point_sampling_sync` to generate the 3DGS points from the prepared state [S1, unofficial].
4.  **Render Loop:** While `has_remaining_frames(session)` is true, call `render_next_frame(session)` to render and save each frame sequentially [S1, unofficial].
5.  **Finalize:** Call `write_outputs(session)` to write all accumulated data (images, camera info, diagnostics) to the output directory [S1, unofficial].
6.  **Cleanup:** In a `finally` block, call `cleanup_dataset_build(session)` to release resources [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

class DatasetBuildError(Exception):
    pass

class BuildSession:
    def __init__(self, scene: Any, target_collection: Any, snapshot: Any, output_dir: Path) -> None:
        self.scene = scene
        self.target_collection = target_collection
        self.snapshot = snapshot
        self.output_dir = output_dir
        self.images_dir = output_dir / "images"
        self.render_state: Any = None
        self.temp_camera_obj: Any = None
        self.focus_point: Any = None
        self.camera_info: Dict[str, Any] = {}
        self.diagnostics: Any = None
        self.samples: List[Any] = []
        self.frames: List[Dict[str, Any]] = []
        self.warnings: List[Any] = []
        self.warning_keys: set = set()
        self.point_state: Optional["PointSamplingState"] = None

class PointSamplingState:
    def __init__(self) -> None:
        self.mesh: Any = None
        self.parameters: Any = None
        self.sampled_count: int = 0
        self.points: List[Any] = []
        self.worker_state: Optional["PointSamplingWorkerState"] = None

class PointSamplingWorkerState:
    def __init__(self, process: subprocess.Popen, temp_dir: Path, task_path: Path, progress_path: Path, result_path: Path, error_path: Path, stderr_path: Path) -> None:
        self.process = process
        self.temp_dir = temp_dir
        self.task_path = task_path
        self.progress_path = progress_path
        self.result_path = result_path
        self.error_path = error_path
        self.stderr_path = stderr_path

def begin_dataset_build(scene: Any, target_collection: Any, settings: Any, output_dir: Path) -> BuildSession:
    return BuildSession(scene, target_collection, settings, output_dir)

def prepare_point_sampling(session: BuildSession) -> None:
    session.point_state = PointSamplingState()
    session.point_state.mesh = session.scene.mesh
    session.point_state.parameters = session.snapshot.sampling_params

def poll_point_sampling_worker(session: BuildSession) -> bool:
    if session.point_state is None:
        raise DatasetBuildError("Point sampling has not been prepared.")
    point_state = session.point_state
    worker_state = point_state.worker_state
    if worker_state is None:
        raise DatasetBuildError("Point sampling worker has not been started.")
    if worker_state.progress_path.exists():
        try:
            progress_payload = json.loads(worker_state.progress_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            progress_payload = None
        if isinstance(progress_payload, dict):
            point_state.sampled_count = max(point_state.sampled_count, progress_payload.get("count", 0))
    return worker_state.process.poll() is None

def run_point_sampling_sync(session: BuildSession) -> None:
    point_state = session.point_state
    temp_dir = session.output_dir / "temp"
    temp_dir.mkdir(exist_ok=True)
    task_path = temp_dir / "task.json"
    progress_path = temp_dir / "progress.json"
    result_path = temp_dir / "result.json"
    error_path = temp_dir / "error.json"
    stderr_path = temp_dir / "stderr.log"
    stderr_handle = open(stderr_path, "w")
    try:
        process = subprocess.Popen(
            ["python", "worker_script.py", str(task_path), str(progress_path), str(result_path), str(error_path)],
            stdout=subprocess.DEVNULL, stderr=stderr_handle
        )
    except Exception:
        stderr_handle.close()
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    else:
        stderr_handle.close()
    point_state.worker_state = PointSamplingWorkerState(
        process=process, temp_dir=temp_dir, task_path=task_path,
        progress_path=progress_path, result_path=result_path,
        error_path=error_path, stderr_path=stderr_path
    )
    while poll_point_sampling_worker(session):
        pass
    if process.returncode != 0:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise DatasetBuildError("Point sampling worker failed.")
    point_state.points = json.loads(result_path.read_text())
    shutil.rmtree(temp_dir, ignore_errors=True)

def has_remaining_frames(session: BuildSession) -> bool:
    return len(session.samples) > len(session.frames)

def render_next_frame(session: BuildSession) -> None:
    idx = len(session.frames)
    cam = session.samples[idx]
    frame_data = {"pixels": [], "width": 1920, "height": 1080}  # Standard rasterization/compositing operation [G]
    session.frames.append({"index": idx, "image": frame_data, "camera": cam})
    (session.images_dir / f"{idx:06d}.png").write_bytes(frame_data["pixels"])  # Standard file I/O operation [G]

def write_outputs(session: BuildSession) -> None:
    with open(session.output_dir / "camera_info.json", "w") as f:
        json.dump(session.camera_info, f)
    # Diagnostics write [G]
    session.diagnostics.write(session.output_dir / "diagnostics.json")

def cleanup_dataset_build(session: BuildSession) -> None:
    if session.point_state and session.point_state.worker_state:
        ws = session.point_state.worker_state
        if ws.process.poll() is None:
            ws.process.terminate()
        shutil.rmtree(ws.temp_dir, ignore_errors=True)
    session.point_state = None

def run_dataset_build_pipeline(scene: Any, target_collection: Any, settings: Any, output_dir: Path) -> None:
    session = begin_dataset_build(scene, target_collection, settings, output_dir)
    try:
        prepare_point_sampling(session)
        run_point_sampling_sync(session)
        while has_remaining_frames(session):
            render_next_frame(session)
        write_outputs(session)
    finally:
        cleanup_dataset_build(session)
```

**Parameters and Edge Cases:**
*   **Point Sampling:** The sampling process spawns a subprocess worker that writes progress to a JSON file at `worker_state.progress_path` [S1, unofficial].
*   **Progress Polling:** Progress is polled by reading this JSON file and updating `point_state.sampled_count` [S1, unofficial].
*   **Precision:** Not given in the sources [S1, unofficial].
*   **Boundaries:** The loop condition `has_remaining_frames` ensures all planned views are rendered [S1, unofficial].
*   **Error Handling:** If `point_state` is accessed before preparation, a `DatasetBuildError` is raised [S1, unofficial].

## Subtopics

### DL3DV-GS Dataset Preparation
A dataset preparation process for training Fast Feedforward 3D Gaussian Splatting (FCGS), involving generating 3DGS from multi-view scenes and filtering for quality [S2, unofficial]. It uses the DL3DV dataset containing approximately 7,000 multi-view scenes [S2, unofficial]. Scenes are trained to generate 3DGS at 960P resolution, taking about 60 GPU days on NVIDIA L40s [S2, unofficial]. Low-quality scenes are filtered out to obtain 6,770 valid 3DGS scenes, which are then randomly split with 100 for testing and the remainder for training [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Generating 3DGS for the DL3DV dataset at 960P resolution requires approximately 60 GPU days on NVIDIA L40s [S2, unofficial].
*   **Scaling:** The pipeline is designed to handle large-scale datasets (e.g., ~7K scenes) but requires significant computational resources for the point sampling and rendering phases [S2, unofficial].
*   **Strengths:** Provides a structured, automated workflow for creating high-quality 3DGS datasets with diagnostic tracking [S1, unofficial].
*   **Limitations:** Computationally expensive for large scene counts [S2, unofficial].
*   **When to use:** When constructing a custom 3DGS dataset from mesh data and camera trajectories [S1, unofficial].

## Background
The pipeline is part of the 3DGS dataset builder ecosystem, designed to automate the creation of training data for 3D Gaussian Splatting models [S1, unofficial]. The DL3DV-GS variant was developed to support the training of FCGS, leveraging the large-scale DL3DV dataset to provide abundant 3DGS representations for compression research [S2, unofficial].

## Sources
[S1] yumehiko/3dgs-dataset-builder, https://github.com/yumehiko/3dgs-dataset-builder, fetched 2026-10-27 (unofficial)
[S2] Fast Feedforward 3D Gaussian Splatting Compression, https://doi.org/10.48550/arxiv.2410.08017, fetched 2026-10-26 (unofficial)
