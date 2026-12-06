# Multicam Ray Generation

Also called: Ray Generation (Multicam)

## Overview
Multicam Ray Generation constructs ray origins and directions for a multi-camera dataset by applying per-image intrinsic and extrinsic metadata stored in a JSON file [S1, unofficial]. It differs from single-camera models by iterating over distinct camera poses to synthesize views from multiple sensors [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: A list of camera metadata dictionaries loaded from `metadata.json`, each containing `pix2cam` (3×3 intrinsic matrix), `cam2world` (4×4 extrinsic matrix), `width`, `height`, `lossmult`, `near`, and `far` [S1, unofficial].
- **Outputs**: Tensors of shape `(H, W, 3)` for `origins` and `viewdirs`, and `(H, W)` tensors for `lossmult`, `near`, and `far` [S1, unofficial].

**Data Structures**
- `pix2cam`: 3×3 matrix mapping pixel coordinates to camera frame directions [S1, unofficial].
- `cam2world`: 4×4 matrix mapping camera frame to world frame [S1, unofficial].
- `res2grid(w, h)`: Helper generating a meshgrid of pixel coordinates using `indexing='xy'` [S1, unofficial].

**Steps**
1. **Load Metadata**: Parse `metadata.json` to extract `pix2cam`, `cam2world`, `width`, `height`, `lossmult`, `near`, and `far` [S1, unofficial].
2. **Create Pixel Grid**: Generate pixel coordinates using `res2grid(width, height)` [S1, unofficial].
3. **Compute Camera Directions**: Construct pixel direction vectors $\mathbf{p} = [x, y, 1]$ and transform to camera frame via $\mathbf{d}_{\text{cam}} = \mathbf{p} \cdot \mathbf{K}^\top$, where $\mathbf{K} = \text{pix2cam}[:3, :3]$ [S1, unofficial].
4. **Transform to World Space**: Rotate directions $\mathbf{d}_{\text{world}} = \mathbf{d}_{\text{cam}} \cdot \mathbf{R}^\top$, where $\mathbf{R} = \text{cam2world}[:3, :3]$, and set origins $\mathbf{o} = \text{broadcast}(\text{cam2world}[:3, -1])$ to match $\mathbf{d}_{\text{world}}$ shape [S1, unofficial].
5. **Normalize Directions**: Compute $\mathbf{v} = \frac{\mathbf{d}_{\text{world}}}{\|\mathbf{d}_{\text{world}}\|}$ to obtain `viewdirs` [S1, unofficial].
6. **Calculate Radii**: Compute $\Delta x$ as the distance between adjacent direction vectors for the image, pad the last element to match the spatial dimensions, and calculate radii $r = \frac{\Delta x \cdot 2}{\sqrt{12}}$ [S1, unofficial].
7. **Broadcast Attributes**: Expand `lossmult`, `near`, and `far` from scalars to `(H, W)` tensors [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def res2grid(w, h):
    """Returns meshgrid of (x+0.5, y+0.5) with indexing='xy'."""
    x = torch.arange(w, dtype=torch.float32) + 0.5
    y = torch.arange(h, dtype=torch.float32) + 0.5
    return torch.meshgrid(x, y, indexing='xy')

def generate_rays(metadata):
    K = metadata['pix2cam'][:3, :3]
    R = metadata['cam2world'][:3, :3]
    T = metadata['cam2world'][:3, 3]
    H, W = metadata['height'], metadata['width']

    x, y = res2grid(W, H)
    pixel_dirs = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    camera_dirs = torch.matmul(pixel_dirs, K.T)
    directions = torch.matmul(camera_dirs, R.T)
    origins = torch.broadcast_to(T, directions.shape)
    viewdirs = directions / torch.norm(directions, dim=-1, keepdim=True)

    # Calculate dx: distance between adjacent direction vectors
    # Note: The source specifies calculating dx as the distance between adjacent direction vectors and padding the last element.
    dx_x = torch.norm(viewdirs[:, 1:, :] - viewdirs[:, :-1, :], dim=-1)
    dx_x = torch.cat([dx_x, dx_x[:, -1:]], dim=1)
    dx_y = torch.norm(viewdirs[1:, :, :] - viewdirs[:-1, :, :], dim=-1)
    dx_y = torch.cat([dx_y, dx_y[-1:, :]], dim=0)
    dx = (dx_x + dx_y) / 2.0
    radii = dx * 2.0 / torch.sqrt(torch.tensor(12.0))

    loss_mult = torch.full((H, W), metadata['lossmult'])
    near = torch.full((H, W), metadata['near'])
    far = torch.full((H, W), metadata['far'])

    return origins, viewdirs, radii, loss_mult, near, far
```

**Edge Cases and Pitfalls**
- **Boundaries**: Padding is required for `dx` calculation to maintain spatial dimensions [S1, unofficial].
- **Degenerate Input**: If `pix2cam` or `cam2world` are singular, ray generation will fail [G].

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
Originating from the CaSE-NeRF project, this method adapts standard NeRF ray generation for multi-camera datasets [S1, unofficial]. It relies on JSON-stored metadata for flexibility across different camera setups [S1, unofficial].

## Sources
[S1] CaSE-NeRF, https://github.com/CPREgroup/CaSE-NeRF, fetched 2026-10-30 (unofficial)
[S2] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
