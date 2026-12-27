# Patch-based Ray Sampling for NeRF Rendering
## Overview
This method selects random 2D image patches within a valid 3D bounding volume to generate rays for volume rendering, ensuring coverage of both object interior and exterior regions [S1, unofficial]. It differs from its parent [Grid-based Patch Sampling](16453-grid-based-patch-sampling.md) by using random patch centers and probabilistic selection between inside/outside mask regions rather than a rigid grid shuffle [S1, unofficial].
## How it works
**Inputs:**
- `color_img`: RGB image of shape $(H, W, 3)$ [S1, unofficial].
- `mask_img`: Binary mask of shape $(H, W)$ indicating object presence [S1, unofficial].
- `depth_img`: Depth map of shape $(H, W)$ [S1, unofficial].
- `live_bounds`: 3D bounding box limits (min/max coordinates) [S1, unofficial].
- `intr`: $3 \times 3$ camera intrinsic matrix [S1, unofficial].
- `extr`: $4 \times 4$ camera extrinsic matrix (camera-to-world) [S1, unofficial].
- `patch_num`: Number of patches to sample per iteration (default 2) [S1, unofficial].
- `patch_size`: Width and height of each square patch in pixels (default 32) [S1, unofficial].
- `inside_radio`: Probability ratio for selecting a patch center from inside the object mask versus outside (range $[0.0, 1.0]$, default 0.5) [S1, unofficial].
- `resize_factor`: Factor to scale image dimensions and intrinsics before sampling (default 1.0) [S1, unofficial].
- `unsample_region_mask`: Optional mask to exclude specific regions from sampling [S1, unofficial].

**Outputs:**
- Dictionary containing:
  - `uv`: $(N, 2)$ UV coordinates of sampled pixels [S1, unofficial].
  - `mask_within_patch`: $(N,)$ Boolean mask indicating valid rays within patches [S1, unofficial].
  - `ray_o`: $(N, 3)$ Ray origins [S1, unofficial].
  - `ray_d`: $(N, 3)$ Ray directions [S1, unofficial].
  - `near`: $(N,)$ Near clipping distances [S1, unofficial].
  - `far`: $(N,)$ Far clipping distances [S1, unofficial].
  - `color_gt`: $(N, 3)$ Ground truth colors [S1, unofficial].
  - `mask_gt`: $(N,)$ Ground truth masks [S1, unofficial].
  - `depth_gt`: $(N,)$ Ground truth depths [S1, unofficial].
  - `dist`: $(N,)$ 3D distance from camera center to depth points [S1, unofficial].

**Steps:**
1. **Resize and Adjust Intrinsics:** If `resize_factor` $\neq 1.0$, resize `color_img`, `mask_img`, `depth_img`, and `unsample_region_mask` (if present) using nearest-neighbor interpolation (`cv2.INTER_NEAREST`) [S1, unofficial]. Update intrinsics by scaling the first two rows: `intr[:2] *= resize_factor` [S1, unofficial].
2. **Compute Bound Mask:** Calculate `bound_mask` by projecting `live_bounds` into 2D image space using `intr` and `extr`, then thresholding values $> 0$ [S1, unofficial].
3. **Exclude Unsampled Regions:** If `unsample_region_mask` is provided, update `bound_mask` to exclude these regions: `bound_mask = np.logical_and(bound_mask, unsample_region_mask < 1e-6)` [S1, unofficial].
4. **Generate UV Grid:** Create a UV grid using image dimensions $(W, H)$ [S1, unofficial]. Identify `inside_uv` as pixels where `mask_img` AND `bound_mask` $> 1e-6$ [S1, unofficial]. Identify `outside_uv` as pixels where `~mask_img` AND `bound_mask` $> 1e-6$ [S1, unofficial].
5. **Sample Patches:** Loop `patch_idx` from $0$ to `patch_num` - 1:
   a. Generate random $p = \text{np.random.rand()}$ [S1, unofficial].
   b. If $p < \text{inside\_radio}$, select candidate UVs from `inside_uv`; else from `outside_uv` [S1, unofficial].
   c. Select a random center UV from candidates [S1, unofficial].
   d. Calculate patch boundaries:
      $$u_{min} = \text{clip}(center\_uv[0] - \text{patch\_size} // 2, 0, W - \text{patch\_size})$$
      $$v_{min} = \text{clip}(center\_uv[1] - \text{patch\_size} // 2, 0, H - \text{patch\_size})$$
   e. Extract `uv_patch` from `uv_img[v_min:v_max, u_min:u_max]` reshaped to $(-1, 2)$ [S1, unofficial]. Extract `bound_mask_patch` from `bound_mask[v_min:v_max, u_min:u_max]` reshaped to $(-1)$ [S1, unofficial].
   f. Compute rays for pixels in `bound_mask_patch`:
      $$ray\_d\_patch, ray\_o\_patch = \text{get\_rays}(uv\_patch[\text{bound\_mask\_patch}], extr, intr)$$
      Compute near/far bounds:
      $$near\_patch, far\_patch, mask\_at\_bound = \text{get\_near\_far}(live\_bounds, ray\_o\_patch, ray\_d\_patch)$$
   g. Append filtered rays and bounds to lists:
      $$ray\_o.\text{append}(ray\_o\_patch[mask\_at\_bound])$$
      $$ray\_d.\text{append}(ray\_d\_patch[mask\_at\_bound])$$
      $$near.\text{append}(near\_patch)$$
      $$far.\text{append}(far\_patch)$$
      $$uv.\text{append}(uv\_patch)$$
   h. Update `mask_within_patch`: Initialize as a copy of `bound_mask_patch` [S1, unofficial]. Set positions corresponding to `mask_at_bound=False` to `False` in `bound_mask_patch` [S1, unofficial]. Append modified `bound_mask_patch` to `mask_within_patch` [S1, unofficial].
6. **Concatenate:** Concatenate all lists (`uv`, `mask_within_patch`, `ray_o`, `ray_d`, `near`, `far`) along axis 0 [S1, unofficial].
7. **Retrieve Ground Truth:** Use advanced indexing:
   $$color\_gt = color\_img[uv[:, 1].astype(int), uv[:, 0].astype(int)]$$
   $$mask\_gt = mask\_img[uv[:, 1].astype(int), uv[:, 0].astype(int)]$$
   $$depth\_gt = depth\_img[uv[:, 1].astype(int), uv[:, 0].astype(int)]$$
   Set `color_gt` to 0 where `mask_gt` $< 1e-6$ [S1, unofficial].
8. **Compute 3D Distance:** Calculate distance from camera center to depth points:
   $$x = (uv[:, 0] + 0.5 - intr[0, 2]) \times depth\_gt / intr[0, 0]$$
   $$y = (uv[:, 1] + 0.5 - intr[1, 2]) \times depth\_gt / intr[1, 1]$$
   $$dist = \sqrt{x^2 + y^2 + depth\_gt^2}$$
   Cast to `float32` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import cv2

def sample_patches_for_nerf(
    color_img, mask_img, depth_img, live_bounds, intr, extr,
    patch_num=2, patch_size=32, inside_radio=0.5, resize_factor=1.0,
    unsample_region_mask=None
):
    # 1. Resize and Adjust Intrinsics
    if resize_factor != 1.0:
        h, w = color_img.shape[:2]
        new_h, new_w = int(h * resize_factor), int(w * resize_factor)
        color_img = cv2.resize(color_img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        mask_img = cv2.resize(mask_img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        depth_img = cv2.resize(depth_img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        if unsample_region_mask is not None:
            unsample_region_mask = cv2.resize(unsample_region_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        intr[:2] *= resize_factor
        h, w = color_img.shape[:2]

    # 2. Compute Bound Mask
    # Standard AABB intersection projected to image plane [G]
    def get_bound_2d_mask(bounds, intr, extr, img_h, img_w):
        u, v = np.meshgrid(np.arange(img_w), np.arange(img_h))
        u = u.astype(np.float32)
        v = v.astype(np.float32)
        fx, fy = intr[0, 0], intr[1, 1]
        cx, cy = intr[0, 2], intr[1, 2]
        dir_cam = np.stack([((u - cx) / fx), ((v - cy) / fy), np.ones_like(u)], axis=-1)
        cam_to_world = extr
        ray_o = cam_to_world[:3, 3]
        rot = cam_to_world[:3, :3]
        ray_d = dir_cam @ rot.T
        ray_o = np.broadcast_to(ray_o, (img_h, img_w, 3))
        ray_d = ray_d.reshape(img_h, img_w, 3)
        
        bounds_min = np.array(bounds[:3])
        bounds_max = np.array(bounds[3:])
        t_min = (bounds_min - ray_o) / ray_d
        t_max = (bounds_max - ray_o) / ray_d
        t1 = np.minimum(t_min, t_max)
        t2 = np.maximum(t_min, t_max)
        near = np.maximum(t1, 0)
        far = np.minimum(t2, np.inf)
        return (near < far).any(axis=-1).astype(np.float32)

    bound_mask = get_bound_2d_mask(live_bounds, intr, extr, h, w) > 0

    # 3. Exclude Unsampled Regions
    if unsample_region_mask is not None:
        bound_mask = np.logical_and(bound_mask, unsample_region_mask < 1e-6)

    # 4. Generate UV Grid and Identify Inside/Outside
    u_coords, v_coords = np.meshgrid(np.arange(w), np.arange(h))
    uv_grid = np.stack([u_coords, v_coords], axis=-1).astype(np.float32)
    
    inside_uv = uv_grid[(mask_img > 1e-6) & (bound_mask > 1e-6)]
    outside_uv = uv_grid[(~mask_img.astype(bool)) & (bound_mask > 1e-6)]

    # Helper to get rays
    def get_rays(uv, extr, intr):
        u = uv[:, 0]
        v = uv[:, 1]
        fx, fy = intr[0, 0], intr[1, 1]
        cx, cy = intr[0, 2], intr[1, 2]
        dir_x = (u - cx) / fx
        dir_y = (v - cy) / fy
        dir_z = np.ones_like(u)
        dir_cam = np.stack([dir_x, dir_y, dir_z], axis=-1)
        cam_to_world = extr
        ray_o = cam_to_world[:3, 3]
        rot = cam_to_world[:3, :3]
        ray_d = dir_cam @ rot.T
        return ray_d, ray_o

    # Helper to get near/far
    def get_near_far(bounds, ray_o, ray_d):
        bounds_min = np.array(bounds[:3])
        bounds_max = np.array(bounds[3:])
        t_min = (bounds_min - ray_o) / ray_d
        t_max = (bounds_max - ray_o) / ray_d
        t1 = np.minimum(t_min, t_max)
        t2 = np.maximum(t_min, t_max)
        near = np.maximum(t1, 0)
        far = np.minimum(t2, np.inf)
        mask = near < far
        return near, far, mask

    # 5. Sample Patches
    all_uv = []
    all_mask_within_patch = []
    all_ray_o = []
    all_ray_d = []
    all_near = []
    all_far = []

    for _ in range(patch_num):
        p = np.random.rand()
        if p < inside_radio:
            candidates = inside_uv
        else:
            candidates = outside_uv
        
        if len(candidates) == 0:
            continue
            
        center_uv = candidates[np.random.randint(len(candidates))]
        
        u_min = int(np.clip(center_uv[0] - patch_size // 2, 0, w - patch_size))
        v_min = int(np.clip(center_uv[1] - patch_size // 2, 0, h - patch_size))
        u_max = u_min + patch_size
        v_max = v_min + patch_size
        
        uv_patch = uv_grid[v_min:v_max, u_min:u_max].reshape(-1, 2)
        bound_mask_patch = bound_mask[v_min:v_max, u_min:u_max].reshape(-1)
        
        valid_indices = np.where(bound_mask_patch)[0]
        if len(valid_indices) == 0:
            continue
            
        uv_valid = uv_patch[valid_indices]
        
        ray_d_patch, ray_o_patch = get_rays(uv_valid, extr, intr)
        near_patch, far_patch, mask_at_bound = get_near_far(live_bounds, ray_o_patch, ray_d_patch)
        
        all_uv.append(uv_valid)
        all_ray_o.append(ray_o_patch[mask_at_bound])
        all_ray_d.append(ray_d_patch[mask_at_bound])
        all_near.append(near_patch)
        all_far.append(far_patch)
        
        mask_within = bound_mask_patch.copy()
        mask_within[valid_indices[~mask_at_bound]] = False
        all_mask_within_patch.append(mask_within)

    # 6. Concatenate
    if not all_uv:
        return {}
        
    uv = np.concatenate(all_uv, axis=0)
    mask_within_patch = np.concatenate(all_mask_within_patch, axis=0)
    ray_o = np.concatenate(all_ray_o, axis=0)
    ray_d = np.concatenate(all_ray_d, axis=0)
    near = np.concatenate(all_near, axis=0)
    far = np.concatenate(all_far, axis=0)

    # 7. Retrieve Ground Truth
    u_idx = np.clip(uv[:, 0].astype(int), 0, w - 1)
    v_idx = np.clip(uv[:, 1].astype(int), 0, h - 1)
    
    color_gt = color_img[v_idx, u_idx]
    mask_gt = mask_img[v_idx, u_idx]
    depth_gt = depth_img[v_idx, u_idx]
    
    color_gt[mask_gt < 1e-6] = 0

    # 8. Compute 3D Distance
    x = (uv[:, 0] + 0.5 - intr[0, 2]) * depth_gt / intr[0, 0]
    y = (uv[:, 1] + 0.5 - intr[1, 2]) * depth_gt / intr[1, 1]
    dist = np.sqrt(x**2 + y**2 + depth_gt**2).astype(np.float32)

    return {
        'uv': uv,
        'mask_within_patch': mask_within_patch,
        'ray_o': ray_o,
        'ray_d': ray_d,
        'near': near,
        'far': far,
        'color_gt': color_gt,
        'mask_gt': mask_gt,
        'depth_gt': depth_gt,
        'dist': dist
    }
```
## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Ensures coverage of both object interior and exterior by probabilistically selecting patch centers [S1, unofficial].
- **Limitations:** Performance depends on the quality of the `mask_img` and `depth_img` [S1, unofficial]. The method requires valid `live_bounds` to compute near/far clipping [S1, unofficial].
- **When to use:** When training NeRFs on datasets with known masks and depth [S1, unofficial].
- **When not to use:** When masks are unavailable or unreliable [S1, unofficial].
## Background
This method is part of the training pipeline for animatable Gaussian avatars, specifically as implemented in the `AnimatableGaussians` repository [S1, unofficial].
## Sources
[S1] lizhe00/AnimatableGaussians, https://github.com/lizhe00/AnimatableGaussians, fetched 2026-11-16 (unofficial)
