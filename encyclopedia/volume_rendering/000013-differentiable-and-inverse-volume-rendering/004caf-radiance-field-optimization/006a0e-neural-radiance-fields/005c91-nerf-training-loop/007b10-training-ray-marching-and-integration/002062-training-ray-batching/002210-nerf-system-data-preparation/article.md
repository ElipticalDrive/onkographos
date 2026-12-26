# NeRF System Data Preparation

Also called: Blender Dataset Loading, NeRF training data sampling, NeRF validation data sampling, Synthetic NeRF Dataset

## Overview
NeRF System Data Preparation loads synthetic Blender dataset scenes, parses JSON metadata for camera poses and images, and precomputes rays and RGB values for training and validation [S1, unofficial]. It differs from generic loaders by handling alpha compositing onto a white background to handle transparent foregrounds, and random ray sampling per optimization step [S1, unofficial]. Unlike [LLFF Dataset Loading](2818-llff-dataset-loading.md), which handles sparse real-world poses and NDC normalization, this method assumes known, precise camera poses from synthetic renders [S1, unofficial].

## How it works
**Inputs:**
- `transforms_{split}.json`: Metadata file containing `camera_angle_x`, `frames` array (with `file_path`, `transform_matrix`), and optional background color configuration [S1, unofficial].
- `split`: String identifier for the dataset split, used to load the corresponding JSON file and determine the sampling stage (training vs. validation/testing) [S1, S2, unofficial].

**Outputs:**
- `rays`: Tensor of shape `(N, 6)` or `(H, W, 6)` containing concatenated ray origins and normalized directions [S1, S2, unofficial].
- `rgb`: Tensor of shape `(N, 3)` or `(H, W, 3)` containing the target RGB colors [S1, S2, unofficial].

**Data Structures:**
- `rays`: Float32 tensor. Columns 0-2 store ray origins $(o_x, o_y, o_z)$, columns 3-5 store normalized ray directions $(d_x, d_y, d_z)$ [S2, unofficial].
- `c2w`: 3×4 or 4×4 camera-to-world transformation matrix [S1, unofficial].
- `focal`: Float scalar, computed from the horizontal field of view [S1, unofficial].
- `dirs`: Tensor of shape `(H, W, 3)` (or `(H, W, 4)` in some variants) containing camera-space directions, computed from pixel coordinates and focal length [S1, unofficial].

**Parameters:**
- `WHITE_BG`: Boolean, always `True` for the Blender dataset [S1, unofficial].
- `near`: Float, typically `2.0` [S1, unofficial].
- `far`: Float, typically `6.0` [S1, unofficial].
- `train_num_rays`: Integer, number of random rays to sample per training step [S2, unofficial].
- `batch_image_sampling`: Boolean, if `True` samples `train_num_rays` random indices from all training images; otherwise, samples 1 random index per step [S2, unofficial].

**Steps:**

1. **Parse Metadata:** Load `transforms_{split}.json` [S1, unofficial]. Extract `camera_angle_x`. Compute focal length:
   $$ f = \frac{0.5 \times W}{\tan(0.5 \times \text{camera\_angle\_x})} $$
   where $W$ is the original image width [S1, unofficial].

2. **Load and Preprocess Images:** For each frame in the JSON, load the image specified by `file_path` [S1, unofficial]. Convert to RGBA. Resize to $(W, H)$ [S1, unofficial]. Composite onto a white background:
   $$ \text{rgb} = \text{rgba}_{:,:3} \times \text{rgba}_{:,:,3} + (1 - \text{rgba}_{:,:,3}) $$
   [S1, unofficial].

3. **Compute Ray Directions (Precomputation):** Generate a grid of pixel coordinates $(i, j)$ for the image dimensions [S1, unofficial]. Compute camera-space directions using the focal length and principal point $(W/2, H/2)$:
   $$ d_x = \frac{i - W/2}{f}, \quad d_y = -\frac{j - H/2}{f}, \quad d_z = -1 $$
   (The negative signs on $d_y$ and $d_z$ account for the coordinate system flip from image space to NeRF's camera space) [S1, unofficial]. Store these directions in a tensor `self.dataset.directions` [S2, unofficial].

4. **Sample Rays (Per Iteration/Step):** If `split` is `'train'`: if `batch_image_sampling` is `True`, sample `train_num_rays` random indices from `self.dataset.all_images`; else, sample 1 random index [S2, unofficial]. For each sampled index, retrieve the camera-to-world matrix `c2w` [S2, unofficial]. Sample random pixel coordinates $(x, y)$ within the image dimensions $w, h$ [S2, unofficial]. Extract ray origins from `c2w` and directions from `self.dataset.directions` based on the sampled coordinates. Rotate directions to world space using the upper-left 3×3 rotation matrix of `c2w` [S1, unofficial]. Extract RGB values for the sampled pixels [S2, unofficial]. If `split` is `'val'` or `'test'`, use the first camera for the index. Extract all directions and full image RGB/masks [S2, unofficial].

5. **Normalize and Concatenate:** Normalize ray directions to unit length:
   $$ \hat{d} = \frac{d}{\|d\|_2} $$
   Concatenate origins and normalized directions:
   $$ \text{rays} = [\text{ray\_o}, \hat{d}] $$
   Shape is `(N, 6)` for sampled rays or `(H, W, 6)` for full images [S1, S2, unofficial].

6. **Set Background Color:** If training, set `self.model.background_color` based on config. For Blender, this is `torch.ones((3,), dtype=torch.float32)` (white) [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
import json
from PIL import Image

def load_blender_data(data_dir, split):
    """
    Loads NeRF Blender dataset.
    Returns: all_images, all_c2w, dirs, focal
    """
    with open(f"{data_dir}/transforms_{split}.json", 'r') as f:
        meta = json.load(f)
    
    W_orig = meta['w']
    H_orig = meta['h']
    focal = 0.5 * W_orig / np.tan(0.5 * meta['camera_angle_x'])
    W, H = W_orig, H_orig
    
    # Precompute directions for the full image
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    dirs = np.stack([
        (i - W/2.0) / focal,
        -(j - H/2.0) / focal,
        -np.ones_like(i)
    ], axis=-1)  # (H, W, 3)
    
    frames = meta['frames']
    all_images = []
    all_c2w = []
    
    for frame in frames:
        img_path = f"{data_dir}/{frame['file_path']}"
        img = Image.open(img_path).convert('RGBA')
        img = img.resize((W, H), Image.Resampling.BILINEAR)
        rgba = np.array(img).astype(np.float32) / 255.0
        
        # Composite on white background
        rgb = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
        all_images.append(rgb)
        
        # Convert 4x4 transform matrix to 3x4 (c2w)
        c2w = np.array(frame['transform_matrix'])[:3, :]
        all_c2w.append(c2w)
        
    return np.stack(all_images), np.stack(all_c2w), dirs, focal

def sample_rays(all_images, all_c2w, dirs, focal, split, batch_image_sampling=True, train_num_rays=1024):
    """
    Samples rays for a single training step or full validation set.
    Returns: rays (N, 6), rgbs (N, 3)
    """
    if split in ('val', 'test'):
        c2w = all_c2w[0]
        h, w = all_images[0].shape[:2]
        i, j = np.meshgrid(np.arange(w), np.arange(h), indexing='xy')
        dirs_full = np.stack([
            (i - w/2.0) / focal,
            -(j - h/2.0) / focal,
            -np.ones_like(i)
        ], axis=-1)
        
        # Rotate to world space
        dirs_world = dirs_full @ c2w[:3, :3].T
        # Normalize directions
        dirs_norm = dirs_world / np.linalg.norm(dirs_world, axis=-1, keepdims=True)
        
        # Origins
        o = c2w[:, 3]
        rays_o = np.broadcast_to(o, (h, w, 3))
        
        rays = np.concatenate([rays_o, dirs_norm], axis=-1).reshape(-1, 6)
        rgbs = all_images[0].reshape(-1, 3)
        return rays, rgbs

    num_images = all_images.shape[0]
    
    # Sample image indices
    if batch_image_sampling:
        img_indices = np.random.randint(0, num_images, size=train_num_rays)
    else:
        img_indices = np.random.randint(0, num_images, size=1)
        
    rays_o_list = []
    rays_d_list = []
    rgbs_list = []
    
    for idx in img_indices:
        c2w = all_c2w[idx]
        rgb = all_images[idx]
        h, w = rgb.shape[:2]
        
        # Sample random pixel coordinates
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        
        # Get direction in camera space and rotate to world space
        d_cam = dirs[y, x]
        d_world = d_cam @ c2w[:3, :3].T
        d = d_world / np.linalg.norm(d_world)
        
        # Get origin
        o = c2w[:, 3]
        
        rays_o_list.append(o)
        rays_d_list.append(d)
        rgbs_list.append(rgb[y, x])
        
    rays_o = np.stack(rays_o_list, axis=0)
    rays_d = np.stack(rays_d_list, axis=0)
    rgbs = np.stack(rgbs_list, axis=0)
    
    rays = np.concatenate([rays_o, rays_d], axis=-1)
    return rays, rgbs
```

**Edge Cases and Pitfalls:**
- **Coordinate Systems:** The Blender dataset uses a right-handed coordinate system with Y-up and Z-forward (or similar, depending on the exporter), while NeRF assumes a specific camera space (Z-back, Y-down). The ray generation must correctly flip the Y and Z axes of the direction vectors [S1, unofficial].
- **Precision and Boundaries:** The focal length computation assumes `camera_angle_x` is provided in radians [S1, unofficial]. Division by zero or invalid focal values will crash ray generation [G]. The `near` and `far` clipping planes (typically 2.0 and 6.0) must be set to match the scene's depth distribution to avoid sampling empty space or clipping foreground objects [S1, unofficial].

## Subtopics

### NeRF-RPN Training Data Construction
Selects 90 scenes from ScanNet, SceneNN, and INRIA datasets [S3]. For each scene, video frames are uniformly divided into 100 bins, and the sharpest frame in each bin is selected based on the variance of the Laplacian [S3]. Provided depth maps and a depth-guided NeRF are used for training [S3]. Minimum bounding boxes are computed based on annotated meshes, and objects of certain categories (e.g., text cut off) are discarded [S3].

### [NeRF Dataset Loading](3084-nerf-dataset-loading.md)
Loads the NeRF-Synthetic (Blender) dataset by parsing JSON metadata for camera poses and images. It handles coordinate system conversions, half-resolution resizing, and alpha compositing to return normalized RGBA images and camera parameters. It differs from [LLFF Dataset Loading](2818-llff-dataset-loading.md) by assuming known, precise camera poses from synthetic renders rather than estimating them from sparse, unstructured real-world photos.

## Operating characteristics
Not given in the sources.

## Background
The NeRF System Data Preparation method originates from the standard training pipeline for the Blender synthetic dataset introduced in the original NeRF paper (Mildenhall et al., 2020) [S1, unofficial].

## Sources
[S1] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S2] bennyguo/instant-nsr-pl, https://github.com/bennyguo/instant-nsr-pl, fetched 2026-10-27 (unofficial)
[S3] NeRF-RPN: A general framework for object detection in NeRFs, https://doi.org/10.1109/cvpr52729.2023.02253, fetched 2026-10-26
