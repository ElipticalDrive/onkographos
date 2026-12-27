# Precomputed Ray Buffering

Also called: Offline Ray Generation, Ray Caching

## Overview
Precomputed Ray Buffering generates and caches all camera rays (origins, directions, near/far planes) and ground-truth RGB images into memory before the training loop begins [S1, unofficial]. It trades significant CPU RAM for faster batch loading, distinguishing it from methods that compute rays per image or use flattened point indices [S1, unofficial].

## How it works
**Inputs:** A set of training images, camera poses ($C2W$), image resolution $H \times W$, and a list of training image indices (excluding validation/test splits) [S1, unofficial].
**Outputs:** Two tensors: `self.all_rays` of shape $(B, 8)$ and `self.all_rgbs` of shape $(B, 3)$, where $B = (N_{\text{images}}-1) \times H \times W$ [S1, unofficial].

**Data Structures:**
*   `self.all_rays`: `torch.float32` tensor, shape $(B, 8)$.
    *   Columns 0-2: Ray origin $(x, y, z)$ [S1, unofficial].
    *   Columns 3-5: Ray direction $(x, y, z)$ [S1, unofficial].
    *   Column 6: Near plane distance [S1, unofficial].
    *   Column 7: Far plane distance [S1, unofficial].
*   `self.all_rgbs`: `torch.float32` tensor, shape $(B, 3)$.
    *   Columns 0-2: RGB values normalized to $[0, 1]$ [S1, unofficial].

**Steps:**
1. Initialize empty lists `rays_list` and `rgbs_list` [S1, unofficial].
2. Iterate over each training image index $i$ (excluding validation indices) [S1, unofficial].
3. Load image $I_i$, resize to target resolution $(H, W)$, and convert to tensor [S1, unofficial].
4. Flatten image tensor to shape $(H \cdot W, 3)$ [S1, unofficial].
5. Compute rays via `get_rays(directions, c2w)` [S1, unofficial].
6. Concatenate `rays_o`, `rays_d`, `near`, and `far` into a tensor of shape $(H \cdot W, 8)$ [S1, unofficial].
7. Append the ray tensor and the flattened RGB tensor to `rays_list` and `rgbs_list` [S1, unofficial].
8. After the loop, concatenate all lists into final tensors `self.all_rays` and `self.all_rgbs` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
from PIL import Image

def precompute_rays(images, poses, img_wh, train_indices):
    """
    Precomputes rays and RGBs for training.
    images: List of PIL images.
    poses: List of 4x4 C2W matrices.
    img_wh: Tuple (W, H).
    train_indices: List of indices for training images.
    """
    rays_list = []
    rgbs_list = []
    W, H = img_wh

    for idx in train_indices:
        # Load, resize, and convert to tensor
        img = images[idx]
        img = img.resize((W, H), Image.Resampling.BILINEAR)
        img_tensor = torch.from_numpy(np.array(img)).float() / 255.0  # (H, W, 3)

        # Flatten RGB to (H*W, 3)
        rgbs_flat = img_tensor.view(-1, 3)
        rgbs_list.append(rgbs_flat)

        # Get camera pose
        c2w = poses[idx]

        # Compute rays via get_rays(directions, c2w) [S1, unofficial]
        # Generate pixel coordinates
        u, v = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
        u = u.float().flatten()
        v = v.float().flatten()
        # Compute directions in camera space and normalize
        dirs_cam = torch.stack([u, v, torch.ones_like(u)], dim=1)
        dirs_cam = torch.nn.functional.normalize(dirs_cam, dim=1)
        # Transform directions to world space
        R_world = c2w[:3, :3]
        dirs_world = (R_world @ dirs_cam.T).T
        # Origins are camera centers
        origins = c2w[:3, 3].unsqueeze(0).repeat(H * W, 1)
        # Near and far bounds not given in sources [G]
        near = torch.full((H * W,), 0.2)
        far = torch.full((H * W,), 6.0)

        # Concatenate into (H*W, 8)
        rays = torch.cat([origins, dirs_world, near.unsqueeze(1), far.unsqueeze(1)], dim=1)
        rays_list.append(rays)

    # Concatenate all lists into final tensors
    all_rays = torch.cat(rays_list, dim=0)  # (B, 8)
    all_rgbs = torch.cat(rgbs_list, dim=0)  # (B, 3)
    return all_rays, all_rgbs
```

**Parameters:**
*   `img_wh`: Default 800x800 [S1, unofficial].

**Edge Cases:**
*   **Memory Exhaustion:** Precomputing all rays for high-resolution datasets can exhaust CPU RAM [S1, unofficial].
*   **Validation Split:** Validation and test splits bypass this buffer, computing rays on-the-fly per image to save memory [S1, unofficial].

## Subtopics

### [Cached Supervision](25554-cached-supervision.md)
Cached Supervision is a training-time supervision method that provides depth targets by loading pre-generated ray data (origins, directions, ground-truth depth, and hit flags) from a disk cache file, eliminating the need for runtime model queries or rasterization to generate supervision signals. It achieves speed comparable to Gaussian Splatting (GS) supervision while maintaining NeuS-quality accuracy, distinguishing it from methods like GSSupervisor that may incur query overhead.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Significantly reduces CPU overhead during training iterations by eliminating repeated ray generation and image decoding [S1, unofficial].
*   **Strengths:** Eliminates repeated ray generation and image decoding latency [S1, unofficial].
*   **Limitations:** High memory consumption; not suitable for very large datasets or high-resolution images without disk caching [S1, unofficial].
*   **When to use:** Small to medium datasets with manageable resolution (e.g., 800x800) [S1, unofficial].
*   **When not to use:** Large-scale datasets, high-resolution images, or memory-constrained environments [S1, unofficial].

## Background
Originating from implementations like `nerf_pl`, this method decouples data preparation from training iterations [S1, unofficial]. It is widely used in academic research and open-source NeRF implementations where training speed is prioritized over memory efficiency [S1, unofficial].

## Sources
[S1] kwea123/nerf_pl, https://github.com/kwea123/nerf_pl, fetched 2026-10-26 (unofficial)
