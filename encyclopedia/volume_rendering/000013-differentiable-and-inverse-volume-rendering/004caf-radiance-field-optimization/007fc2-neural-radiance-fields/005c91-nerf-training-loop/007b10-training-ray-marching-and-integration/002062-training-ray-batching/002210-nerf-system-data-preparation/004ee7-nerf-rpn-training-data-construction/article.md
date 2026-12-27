# NeRF-RPN Training Data Construction

Also called: NeRF-RPN Data Preparation

## Overview
This method constructs the training dataset for NeRF-RPN, a framework for object detection in Neural Radiance Fields, by selecting and preprocessing real-world indoor scenes from ScanNet, SceneNN, and INRIA datasets [S1]. It differs from standard NeRF training by integrating depth-guided supervision and specific data augmentation strategies to optimize for both radiance field reconstruction and Region Proposal Network accuracy [S1].

## How it works
**Inputs:** Raw video frames, camera poses, focal lengths, and depth maps from ScanNet, SceneNN, or INRIA datasets [S1].
**Outputs:** A dataset of rays, RGB values, and depth targets, split into training and validation sets [S2, unofficial].

**Data Structures:**
*   **Scene Data:** A collection of 90 scenes, each containing a sequence of video frames, corresponding $4 \times 4$ camera poses, focal length $f$, and depth maps [S1].
*   **Selected Frames:** For each scene, 100 frames are selected [S1].
*   **Ray Data:** For each image, rays are generated with origins and directions [S2, unofficial].

**Steps:**

1.  **Scene Selection:** Randomly select 90 scenes from the ScanNet, SceneNN, and INRIA datasets [S1].
2.  **Frame Selection:** For each selected scene, uniformly divide the video frames into 100 bins [S1]. In each bin, select the single sharpest frame based on the variance of the Laplacian [S1].
3.  **Bounding Box Computation:** Compute minimum bounding boxes based on annotated meshes [S1]. Discard objects of certain categories (the sources mention text cut off as an example of filtering criteria) [S1].
4.  **Data Splitting:** Split the selected images into 80% for training and 20% for validation [S2, unofficial].
5.  **Ray Generation:** For each pose, generate rays and sample depths [S2, unofficial]. Ray origins are the camera translation vector, and directions are unprojected pixel coordinates [G].
6.  **Augmentation:** During training, apply random augmentations to input scenes: random flip along x-axis with probability 0.5, random flip along y-axis with probability 0.5, random rotation along z-axis by $\pi/2$ with probability 0.5, and random rotation along z-axis by $\alpha \in [-\pi/18, \pi/18]$ with probability 0.5 [S1].
7.  **Shuffling and Batching:** Shuffle the training data and batch it [S2, unofficial].

**Parameters:**
*   `batch_size`: Number of rays per batch. Default: 5 [S2, unofficial].
*   `epochs`: Number of training epochs. Default: 20 [S2, unofficial].
*   `seed`: Random seed for reproducibility. Default: 42 [S2, unofficial].
*   `learning_rate`: Initial learning rate for AdamW. Default: 0.0003 [S1].
*   `weight_decay`: Weight decay for AdamW. Default: 0.001 [S1].
*   `lambda_1`: Weight for Eq. (3) in NeRF-RPN. Default: 5.0 [S1].
*   `lambda_2`: Weight for Eq. (6) in NeRF-RPN. Default: 1.0 [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def select_sharpest_frame(frames):
    """Select the sharpest frame from a list of frames using variance of Laplacian [S1]."""
    scores = []
    for frame in frames:
        gray = frame.mean(axis=2) if frame.ndim == 3 else frame
        laplacian = np.diff(gray, axis=0) + np.diff(gray, axis=1)
        scores.append(laplacian.var())
    return frames[np.argmax(scores)]

def construct_nerf_rpn_dataset(scenes):
    """Construct the NeRF-RPN training dataset [S1][S2, unofficial]."""
    selected_scenes = np.random.choice(scenes, 90, replace=False)
    dataset = []
    for scene in selected_scenes:
        frames = scene.frames
        num_bins = 100
        bin_size = len(frames) // num_bins
        selected_frames = []
        for i in range(num_bins):
            start = i * bin_size
            end = start + bin_size
            bin_frames = frames[start:end]
            if len(bin_frames) > 0:
                selected_frames.append(select_sharpest_frame(bin_frames))
        # Compute minimum bounding boxes based on annotated meshes [S1]
        bounding_boxes = compute_minimum_bounding_boxes(scene.meshes) # [G]
        valid_indices = []
        for i, frame in enumerate(selected_frames):
            # Discard objects of certain categories (e.g., text cut off) [S1]
            if is_object_valid(bounding_boxes, scene.depths[i]): # [G]
                valid_indices.append(i)
        split_idx = int(len(valid_indices) * 0.8)
        train_indices = valid_indices[:split_idx]
        val_indices = valid_indices[split_idx:]
        train_data = create_ray_dataset(selected_frames, train_indices, scene)
        val_data = create_ray_dataset(selected_frames, val_indices, scene)
        dataset.append({'train': train_data, 'val': val_data})
    return dataset

def create_ray_dataset(frames, indices, scene):
    """Generate rays and sample depths for a set of frames [S2, unofficial]."""
    rays = []
    targets = []
    for i in indices:
        frame = frames[i]
        pose = scene.poses[i]
        depth = scene.depths[i]
        origins, directions = get_rays(frame.shape[0], frame.shape[1], scene.focal, pose) # [G]
        sampled_depths = sample_depths(origins, directions, depth) # [G]
        rays.append((origins, directions))
        targets.append((frame, sampled_depths))
    return rays, targets

def get_rays(height, width, focal, pose):
    """Generate ray origins and directions from camera pose [G]."""
    # Standard NeRF ray generation: origins = pose[:3, 3], directions = unproject(u, v, focal, pose)
    pass

def sample_depths(origins, directions, depth_map):
    """Sample depths along rays using the depth map [G]."""
    # Interpolate depth map along ray directions
    pass

def compute_minimum_bounding_boxes(meshes):
    """Compute minimum bounding boxes based on annotated meshes [G]."""
    pass

def is_object_valid(bounding_boxes, depth):
    """Check if objects in the scene are valid (not cut off, etc.) [G]."""
    pass
```

## Operating characteristics
*   **Time Complexity:** Depends on the number of scenes (90), frames per scene (100), and image resolution [G]. Ray generation is $O(H \times W)$ per image [G].
*   **Memory Complexity:** Stores rays, RGB values, and depth maps for all selected frames [G].
*   **Strengths:** Integrates depth information for better 3D reconstruction and object detection, and uses real-world data for generalization [S1].
*   **Limitations:** Relies on annotated meshes for bounding boxes, which may not be available for all scenes, and filtering criteria for object categories are not fully specified [S1].
*   **When to use:** Training NeRF-RPN for object detection in indoor environments with available depth and pose information [S1].

## Background
NeRF-RPN was introduced to address the challenge of object detection in Neural Radiance Fields [S1]. The method leverages real-world datasets like ScanNet, SceneNN, and INRIA, which provide indoor 3D scans with depth and pose information [S1]. The approach combines radiance field optimization with a Region Proposal Network (RPN) to detect objects in 3D space [S1].

## Sources
[S1] NeRF-RPN: A general framework for object detection in NeRFs, https://doi.org/10.1109/cvpr52729.2023.02253, fetched 2026-10-26
[S2] BodanampatiMohith/3D-volumetric-rendering-with-NeRF, https://github.com/BodanampatiMohith/3D-volumetric-rendering-with-NeRF, fetched 2026-11-02 (unofficial)
