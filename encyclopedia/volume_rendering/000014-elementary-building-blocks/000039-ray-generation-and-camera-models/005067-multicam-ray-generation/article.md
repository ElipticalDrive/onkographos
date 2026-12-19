# Multicam Ray Generation

Also called: Ray Generation (Multicam)

## Overview
Multicam Ray Generation constructs ray origins and directions for a multi-camera dataset by applying per-image intrinsic and extrinsic metadata stored in a JSON file [S1, unofficial]. It processes each camera's image grid independently to produce view directions and sampling parameters [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: A list of camera metadata dictionaries loaded from `metadata.json`, each containing `pix2cam` (3×3 intrinsic matrix), `cam2world` (4×4 extrinsic matrix), `width`, `height`, `lossmult`, `near`, and `far` [S1, unofficial].
- **Outputs**: Tensors of shape `(H, W, 3)` for `origins` and `viewdirs`, and `(H, W)` tensors for `lossmult`, `near`, and `far` [S1, unofficial].

**Data Structures**
- `pix2cam`: 3×3 matrix mapping pixel coordinates to camera frame directions [S1, unofficial].
- `cam2world`: 4×4 matrix mapping camera frame to world frame [S1, unofficial].

**Steps**
1. **Load Metadata**: Parse `metadata.json` to extract `pix2cam`, `cam2world`, `width`, `height`, `lossmult`, `near`, and `far` [S1, unofficial].
2. **Create Pixel Grid**: Generate pixel coordinates $(x, y)$ using a meshgrid of $(x+0.5, y+0.5)$ with `indexing='xy'` [S1, unofficial].
3. **Compute Camera Directions**: Construct pixel direction vectors $\mathbf{p} = [x, y, 1]$ and transform to camera frame via $\mathbf{d}_{\text{cam}} = \mathbf{p} \cdot \mathbf{K}^\top$, where $\mathbf{K} = \text{pix2cam}[:3, :3]$ [S1, unofficial].
4. **Transform to World Space**: Rotate directions $\mathbf{d}_{\text{world}} = \mathbf{d}_{\text{cam}} \cdot \mathbf{R}^\top$, where $\mathbf{R} = \text{cam2world}[:3, :3]$, and set origins $\mathbf{o} = \text{broadcast}(\text{cam2world}[:3, -1])$ to match $\mathbf{d}_{\text{world}}$ shape [S1, unofficial].
5. **Normalize Directions**: Compute $\mathbf{v} = \frac{\mathbf{d}_{\text{world}}}{\|\mathbf{d}_{\text{world}}\|}$ to obtain `viewdirs` [S1, unofficial].
6. **Calculate Spacing**: Compute $\Delta x$ as the distance between adjacent direction vectors along the width dimension, and pad the last column to match the spatial dimensions [S1, unofficial].
7. **Calculate Radii**: Compute $r = \frac{\Delta x \cdot 2}{\sqrt{12}}$ [S1, unofficial].
8. **Broadcast Attributes**: Expand `lossmult`, `near`, and `far` from scalars to `(H, W)` tensors [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def generate_rays(metadata):
    K = metadata['pix2cam'][:3, :3]
    R = metadata['cam2world'][:3, :3]
    T = metadata['cam2world'][:3, 3]
    H, W = metadata['height'], metadata['width']

    # Generate pixel grid: (x+0.5, y+0.5) with indexing='xy'
    x = torch.arange(W, dtype=torch.float32) + 0.5
    y = torch.arange(H, dtype=torch.float32) + 0.5
    x, y = torch.meshgrid(x, y, indexing='xy')

    # Pixel directions [x, y, 1]
    pixel_dirs = torch.stack([x, y, torch.ones_like(x)], dim=-1)

    # Camera directions: pixel_dirs @ K^T
    camera_dirs = torch.matmul(pixel_dirs, K.T)

    # World directions: camera_dirs @ R^T
    directions = torch.matmul(camera_dirs, R.T)

    # Origins: broadcast camera translation to directions shape
    origins = torch.broadcast_to(T, directions.shape)

    # Normalize directions
    viewdirs = directions / torch.norm(directions, dim=-1, keepdim=True)

    # Calculate dx: distance between adjacent direction vectors along width
    dx = torch.norm(viewdirs[:, 1:, :] - viewdirs[:, :-1, :], dim=-1)
    # Pad last element to match shape
    dx = torch.cat([dx, dx[:, -1:]], dim=1)

    # Radii
    radii = dx * 2.0 / torch.sqrt(torch.tensor(12.0))

    # Broadcast scalar attributes
    loss_mult = torch.full((H, W), metadata['lossmult'])
    near = torch.full((H, W), metadata['near'])
    far = torch.full((H, W), metadata['far'])

    return origins, viewdirs, radii, loss_mult, near, far
```

**Edge Cases and Pitfalls**
- **Degenerate Input**: If `pix2cam` or `cam2world` are singular, ray generation will fail [G].
- **Precision**: Normalization of direction vectors may introduce floating-point drift for near-parallel rays; use `torch.linalg.norm` for stability [G].

## Subtopics

### Panorama Projection
A variant where the image width must be exactly twice the height ($W = 2H$) to support correct equirectangular projection [S2]. This constraint ensures proper mapping of spherical coordinates to the 2D image plane [S2].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N = H \times W$, as each pixel is processed independently [G].
- **Memory Complexity**: $O(N)$ to store origins, directions, and attributes [G].
- **Strengths**: Efficiently handles multiple cameras by reusing the same ray generation logic with different metadata [S1, unofficial].
- **Limitations**: Requires pre-computed metadata for each camera [S1, unofficial].
- **When to Use**: Multi-view reconstruction, NeRF training with multiple cameras [S1, unofficial].
- **When Not to Use**: Single-camera scenarios where simpler ray generation suffices [G].

## Background
Implemented in the CaSE-NeRF repository, this method adapts standard NeRF ray generation for multi-camera datasets [S1, unofficial]. It relies on JSON-stored metadata for flexibility across different camera setups [S1, unofficial].

## Sources
[S1] https://github.com/CPREgroup/CaSE-NeRF, fetched 2026-10-30 (unofficial)
[S2] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
