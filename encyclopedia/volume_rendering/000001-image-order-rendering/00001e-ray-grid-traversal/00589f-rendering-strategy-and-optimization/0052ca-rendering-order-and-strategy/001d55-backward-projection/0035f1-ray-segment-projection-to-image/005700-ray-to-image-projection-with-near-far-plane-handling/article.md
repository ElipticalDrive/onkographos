# Ray-to-Image Projection with Near/Far Plane Handling

Also called: Ray Segment Projection, Ray-Image Frame Intersection (Ray Segment Projection)

## Overview
This method computes the intersection of camera-space rays with the normalized image frame boundaries ($x, y \in [0, 1]$) to determine the valid ray segment that overlaps the image plane [S1, S2, unofficial]. It projects 3D rays into 2D image space, computing bounding segments ($t_{min}, t_{max}, xy_{min}, xy_{max}$) and validity flags, while explicitly handling near/far clipping planes and degenerate camera origins [S2, unofficial]. It builds on [Ray Segment Projection to Image](7631-ray-segment-projection-to-image.md) by adding robust handling for infinite depth and zero-depth origins [S1, S2, unofficial].

## How it works
**Inputs:**
- `extrinsics`: Camera-to-world transformation matrices (shape `B, 4, 4`) [S2, unofficial].
- `intrinsics`: Camera intrinsic matrices (shape `B, 3, 3`) [S1, S2, unofficial].
- `o_world`: Ray origins in world space (shape `B, 3`) [G].
- `d_world`: Ray directions in world space (shape `B, 3`) [G].
- `near`: Optional near clipping plane distance. If `None`, handled as zero depth [S1, S2, unofficial].
- `far`: Optional far clipping plane distance. If `None`, handled as infinite depth [S1, S2, unofficial].
- `epsilon`: Floating-point tolerance for boundary and depth checks. Default $10^{-6}$ [S1, S2, unofficial].

**Outputs:**
- `t_min`: Start parameter of the valid ray segment (shape `B`) [S1, S2, unofficial].
- `t_max`: End parameter of the valid ray segment (shape `B`) [S1, S2, unofficial].
- `xy_min`: Minimum 2D image coordinate $(x, y)$ of the segment (shape `B, 2`) [S1, S2, unofficial].
- `xy_max`: Maximum 2D image coordinate $(x, y)$ of the segment (shape `B, 2`) [S1, S2, unofficial].
- `overlaps_image`: Boolean mask indicating if the ray intersects the image frame (shape `B`) [S1, S2, unofficial].

**Data Structures:**
- Ray origins $o$ and directions $d$ are 3D vectors [G].
- Projections are stored as tuples or vectors containing $(t, x, y)$ [G].
- Masks are boolean tensors of shape matching the input batch [G].

**Steps:**

1. **Transform to Camera Space:**
   Compute the world-to-camera matrix $W_{cam} = \text{inv}(extrinsics)$ [S2, unofficial].
   Homogenize ray origins (append 1) and directions (append 0) before multiplication [S1, unofficial].
   Multiply origins and directions by $W_{cam}$ and slice to the first 3 components to obtain camera-space origins $o_c$ and directions $d_c$ [S1, S2, unofficial].

2. **Compute Boundary Intersections:**
   For each of the four image frame boundaries ($x=0, x=1, y=0, y=1$), compute the intersection parameter $t$ and the coordinate in the orthogonal dimension [S1, S2, unofficial].
   Division by zero is avoided by relying on floating-point infinity handling; infinite values of $t$ are acceptable [S1, unofficial].

3. **Handle Near/Far Clipping:**
   - **Near Plane:** If `near` is `None`, compute the projection at zero depth ($t=0$) [S1, S2, unofficial].
   - **Far Plane:** If `far` is `None`, compute the projection at infinite depth by setting $t = \infty$ and using the direction vector components as the 2D point [S1, S2, unofficial].

4. **Handle Degenerate Origins:**
   Check if the camera origin's depth $z_c < \epsilon$ [S1, S2, unofficial].
   - If $\|o_c\| < \epsilon$ (origin at camera position), replace the origin with the direction vector for projection purposes [S1, S2, unofficial].
   - If $z_c < \epsilon$ but $\|o_c\| \ge \epsilon$ (origin on zero-depth plane but not at camera), mark the projection invalid (`valid=False`) [S1, S2, unofficial].

5. **Reduce Intersections:**
   Determine validity for each boundary intersection based on whether the orthogonal coordinate lies within $[0, 1]$ [S1, S2, unofficial].
   Use reduction modes "min" and "max" to find the minimum and maximum valid $t$ values among the four boundaries and the near/far planes [S1, S2, unofficial].

6. **Determine Final Segment:**
   Iterate over all 4 validity combinations of min/max projections using `itertools.product([True, False], [True, False])` [S2, unofficial].
   Construct masks for each combination and assign $t_{min}, t_{max}, xy_{min}, xy_{max}$ based on the valid projections [S1, S2, unofficial].

**Formulas:**
- Other coordinate at intersection: $y_{other} = c_o + \frac{f_o (o_o (c \cdot d_z - d_s) + d_o (o_s - c \cdot o_z))}{d_z \cdot o_s - d_s \cdot o_z}$, where $c_o, f_o$ are principal point and focal length for the other dimension, $o_o, d_o$ are origin/direction components for the other dimension, $c$ is the principal point for the current dimension, and $o_z, d_z$ are the z-components of origin and direction [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import itertools

def ray_to_image_projection(extrinsics, intrinsics, o_world, d_world, near=None, far=None, epsilon=1e-6):
    """
    Compute ray-to-image projection with near/far plane handling.
    
    Args:
        extrinsics: (B, 4, 4) camera-to-world matrices.
        intrinsics: (B, 3, 3) camera intrinsic matrices.
        o_world: (B, 3) ray origins in world space.
        d_world: (B, 3) ray directions in world space.
        near: Optional (B,) tensor of near clipping distances.
        far: Optional (B,) tensor of far clipping distances.
        epsilon: Float tolerance.
        
    Returns:
        t_min, t_max, xy_min, xy_max, overlaps_image
    """
    B = extrinsics.shape[0]
    
    # 1. Transform to Camera Space
    w2c = torch.linalg.inv(extrinsics)
    # Homogenize origins (append 1) and directions (append 0)
    o_world_h = torch.cat([o_world, torch.ones(B, 1, device=o_world.device)], dim=1)
    d_world_h = torch.cat([d_world, torch.zeros(B, 1, device=d_world.device)], dim=1)
    o_cam_h = torch.einsum('bij,bj->bi', w2c, o_world_h)
    d_cam_h = torch.einsum('bij,bj->bi', w2c, d_world_h)
    o_cam = o_cam_h[:, :3]
    d_cam = d_cam_h[:, :3]

    projections = []
    
    # Extract intrinsics components
    fx = intrinsics[:, 0, 0]
    fy = intrinsics[:, 1, 1]
    cx = intrinsics[:, 0, 2]
    cy = intrinsics[:, 1, 2]

    # 2. Compute Boundary Intersections
    for dim, val in [(0, 0.0), (0, 1.0), (1, 0.0), (1, 1.0)]:
        d_s = d_cam[:, dim]
        o_s = o_cam[:, dim]
        # Division by zero avoided by float inf handling [S1, unofficial]
        t = (val - o_s) / d_s
        other_dim = 1 - dim
        # Perspective projection formula for the other coordinate [S1, unofficial]
        c_o_val = cy if other_dim == 1 else cx
        f_o_val = fy if other_dim == 1 else fx
        c_val = cy if dim == 1 else cx
        oz = o_cam[:, 2]
        dz = d_cam[:, 2]
        oo = o_cam[:, other_dim]
        do = d_cam[:, other_dim]
        numerator = f_o_val * (oo * (c_val * dz - d_s) + do * (o_s - c_val * oz))
        denominator = dz * o_s - d_s * oz
        p_other = c_o_val + numerator / denominator
        valid = (p_other >= 0) & (p_other <= 1)
        # Store (t, projected_x, projected_y, valid)
        projections.append((t, val, p_other, valid))
        
    # 3. Handle Near/Far Clipping
    if near is None:
        t_near = torch.zeros(B, device=o_cam.device)
        x_near = o_cam[:, 0]
        y_near = o_cam[:, 1]
        valid_near = (x_near >= 0) & (x_near <= 1) & (y_near >= 0) & (y_near <= 1)
        projections.append((t_near, x_near, y_near, valid_near))
        
    if far is None:
        t_far = torch.full((B,), float('inf'), device=o_cam.device)
        x_far = d_cam[:, 0]
        y_far = d_cam[:, 1]
        valid_far = (x_far >= 0) & (x_far <= 1) & (y_far >= 0) & (y_far <= 1)
        projections.append((t_far, x_far, y_far, valid_far))
        
    # 4. Handle Degenerate Origins
    origin_norm = torch.norm(o_cam, dim=1)
    at_camera = origin_norm < epsilon
    mask_depth_zero = o_cam[:, 2] < epsilon
    mask_invalid_zero_depth = mask_depth_zero & ~at_camera
    
    # Adjust near projection validity for degenerate origins [S1, S2, unofficial]
    if near is None:
        o_adj = torch.where(at_camera.unsqueeze(1), d_cam, o_cam)
        x_adj = o_adj[:, 0]
        y_adj = o_adj[:, 1]
        valid_near_adj = (x_adj >= 0) & (x_adj <= 1) & (y_adj >= 0) & (y_adj <= 1)
        projections[-1] = (t_near, x_adj, y_adj, valid_near_adj)
        
    # 5. Reduce Intersections
    all_t = torch.stack([p[0] for p in projections], dim=1)
    all_x = torch.stack([p[1] for p in projections], dim=1)
    all_y = torch.stack([p[2] for p in projections], dim=1)
    all_valid = torch.stack([p[3] for p in projections], dim=1)
    
    # Mask invalid t for min/max search
    t_min_cand = torch.where(all_valid, all_t, torch.full_like(all_t, float('inf')))
    t_max_cand = torch.where(all_valid, all_t, torch.full_like(all_t, float('-inf')))
    
    t_min = torch.min(t_min_cand, dim=1).values
    t_max = torch.max(t_max_cand, dim=1).values
    
    idx_min = torch.argmin(t_min_cand, dim=1)
    idx_max = torch.argmax(t_max_cand, dim=1)
    
    xy_min = torch.stack([all_x[torch.arange(B), idx_min], all_y[torch.arange(B), idx_min]], dim=1)
    xy_max = torch.stack([all_x[torch.arange(B), idx_max], all_y[torch.arange(B), idx_max]], dim=1)
    
    # 6. Determine Final Segment
    # Iterate over 4 validity combinations of min/max projections [S2, unofficial]
    overlaps_image = torch.zeros(B, dtype=torch.bool, device=o_cam.device)
    for min_valid, max_valid in itertools.product([True, False], [True, False]):
        mask = (all_valid[torch.arange(B), idx_min] == min_valid) & (all_valid[torch.arange(B), idx_max] == max_valid)
        overlaps_image = overlaps_image | mask
    overlaps_image = overlaps_image & (t_min < t_max) & (t_min < float('inf')) & (t_max > float('-inf')) & ~mask_invalid_zero_depth
    
    return t_min, t_max, xy_min, xy_max, overlaps_image
```

## Subtopics

### Near-edge coordinate proxy for grazing views
A deterministic least-squares 2D line proxy used to compute a stable near-edge coordinate for clipping planes in grazing camera views, where perspective projection of 3D planes is nonlinear [S3, unofficial]. The proxy line $l$ is oriented so that the reference foreground adjacent to the cut lies at signed distance $s < 0$, independent of the stored plane orientation [S3, unofficial]. It is computed as $l = \text{pinv}(P)^\top [n; -\tau]$, where $P$ is the camera projection matrix, $n$ is the plane normal, $\tau$ is the plane offset, and $l$ is the 2D line parameter vector [S3, unofficial]. Equivalently, $l$ minimizes $\|P^\top l - [n; -\tau]\|_2$ [S3, unofficial]. This is used when cameras are placed $1.5^\circ$ from edge-on to ensure grazing geometry [S3, unofficial]. The general 3D planes project nonlinearly under perspective, causing unstable edge coordinates, so this proxy provides a numerically stable approximation [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Efficient for batched ray generation. The use of floating-point infinity handling avoids expensive division-by-zero checks [S1, unofficial].
- **Strengths:** Robust handling of degenerate camera origins and infinite depth. Deterministic results for grazing views using the least-squares proxy [S3, unofficial].
- **Limitations:** Assumes normalized image coordinates $[0, 1]$. Precision issues may arise if $t$ values are very large or very small, though infinity handling mitigates this [S1, unofficial].
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
This method is implemented in the `depthsplat` [S1, unofficial] and `NoPoSplat` [S2, unofficial] repositories, which are used for novel view synthesis and 3D Gaussian Splatting. The near-edge coordinate proxy for grazing views is described in `XClipGS: Exact Half-Space Clipping for Medical Volume Gaussian Splatting` [S3, unofficial], which addresses stability issues in medical volume rendering.

## Sources
[S1] cvg/depthsplat, https://github.com/cvg/depthsplat, fetched 2026-10-27 (unofficial)
[S2] cvg/NoPoSplat, https://github.com/cvg/NoPoSplat, fetched 2026-10-27 (unofficial)
[S3] XClipGS: Exact Half-Space Clipping for Medical Volume Gaussian Splatting, https://doi.org/10.48550/arxiv.2608.07760, fetched 2026-10-26 (unofficial)
