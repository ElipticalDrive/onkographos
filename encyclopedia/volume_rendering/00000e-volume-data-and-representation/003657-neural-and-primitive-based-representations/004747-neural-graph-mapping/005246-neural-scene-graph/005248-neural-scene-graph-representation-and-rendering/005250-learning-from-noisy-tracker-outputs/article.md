# Learning from Noisy Tracker Outputs

Also called: Noisy Tracker Scene Graph Learning

## Overview
This method enables training neural scene graphs using automatically generated object trajectories from tracking algorithms instead of manual annotations [S1]. It solves the problem of prohibitively costly and time-consuming manual labeling for dynamic scenes [S1]. While manual annotations exhibit low noise, tracker outputs introduce noise; nevertheless, neural scene graphs trained from these outputs achieve representation quality comparable to those trained from manual annotations [S1].

## How it works
**Inputs:**
1. Raw sensor data consisting of LiDAR point clouds or unannotated video frames [S1].
2. Pre-trained detection and tracking models (e.g., PointRCNN, AB3DMOT, or CenterTrack) [S1].

**Outputs:**
1. Temporal object tracks representing sequences of detections with persistent IDs [S1].
2. A neural scene graph where nodes represent tracked objects, initialized with poses and features derived from the tracker outputs [S1].

**Data Structures:**
*   **Track:** A list of detections over time $t$. Each detection contains spatial coordinates (position, orientation) and object class [S1].
*   **Scene Graph Node:** Represents a specific object instance [S1]. Its initial state (position, scale, orientation) is derived from the centroid or bounding box of the tracker's output for that object at the current frame [S1].

**Steps:**
1.  **Detection:** Apply an object detector to the input data [S1]. For LiDAR, use PointRCNN to detect 3D objects from point clouds [S1]. For camera-only input, use CenterTrack to detect 2D objects from video frames [S1].
2.  **Tracking:** Associate detections across frames into tracks [S1]. For LiDAR, combine detections with the AB3DMOT tracker to generate 3D tracks [S1]. For camera-only input, CenterTrack provides temporal consistency implicitly through its architecture [S1].
3.  **Graph Construction:** For each frame, instantiate scene graph nodes corresponding to detected and tracked objects [S1].
4.  **Initialization:** Initialize the pose and appearance features of each node using the tracker's output (e.g., bounding box center for position) [S1].
5.  **Training:** Train the neural scene graph representation using the noisy poses as initialization or weak supervision [S1]. The network learns to correct for tracking noise during the optimization process [S1].

**Parameters:**
*   Detection/Tracking Model: Pre-trained weights (e.g., PointRCNN, AB3DMOT, CenterTrack) [S1].
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Long-distance degradation:** Monocular camera-only tracking (e.g., CenterTrack) degrades significantly for objects at long distances [S1]. This occurs because the detection and tracking stack cannot provide accurate depth information for distant objects [S1].
*   **Tracking ID switches:** Not explicitly detailed in the sources, but are inherent to multi-object tracking methods [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def learn_scene_graph_from_tracker(sensor_data, detection_fn, tracking_fn):
    scene_graph = {}
    tracks = {}
    for frame_idx, frame in enumerate(sensor_data):
        detections = detection_fn(frame)
        tracks = tracking_fn.update(detections, frame_idx)
        for track_id, state in tracks.items():
            scene_graph[track_id] = {
                'position': state['centroid'],
                'orientation': state['orientation'],
                'features': state['appearance']
            }
    # Training loop details are not provided in the sources.
    # The neural scene graph is optimized using the noisy tracker outputs as initialization or weak supervision.
    return scene_graph
```

## Subtopics

### [SG-NeRF Confidence Estimation](16013-sg-nerf-confidence-estimation.md)
A variant that addresses noisy camera poses by constructing a scene graph from input images, sparsifying it using an angular threshold, and assigning confidence scores to guide ray sampling. It differs by providing a dynamic initialization strategy updated during training, whereas this method focuses on object-level tracking noise.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Qualitative results indicate comparable neural scene graph quality when using different trackers (LiDAR-based vs. Camera-based) compared to manual annotations [S1].
*   **Strengths:** Avoids costly manual labeling; leverages existing tracking methods; works with unannotated video frames [S1].
*   **Limitations:** Accuracy is bounded by the tracker's performance. Monocular approaches fail for distant objects due to depth ambiguity [S1].
*   **When to use:** When manual annotations are unavailable or too expensive [S1].
*   **When not to use:** When high-precision depth information is required for distant objects using only monocular cameras [S1].

## Background
Originated in the paper "Neural Scene Graphs for Dynamic Scenes" [S1]. The method was developed to address the bottleneck of manual annotation in dynamic scene representation [S1]. It builds on the premise that existing tracking methods (like AB3DMOT and CenterTrack) can provide sufficient supervision for learning neural scene graphs, despite the noise inherent in automated tracking [S1].

## Sources
[S1] Neural Scene Graphs for Dynamic Scenes, https://doi.org/10.1109/cvpr46437.2021.00288, fetched 2026-10-26
