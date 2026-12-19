# Pyramid Recursive Ray Marching

Also called: Depth Rendering Pipeline, trivial

## Overview
Pyramid Recursive Ray Marching is a multi-scale rendering technique that initializes depth and Signed Distance Field (SDF) samples at low resolution and recursively upsamples them to higher resolutions to refine the result [S1, unofficial]. It dispatches between marching strategies based on a configuration parameter to compute rendered depth, valid masks, and minimum SDF samples for a given latent code and camera pose [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   `latent_code`: The implicit representation of the scene [S1, unofficial].
*   `camera_position`: Camera position used to compute rays [S1, unofficial].
*   `intrinsic`: Camera intrinsic matrix [S1, unofficial].
*   `resolution`: Target output resolution $(H, W)$ [S1, unofficial].
*   `march_step`: Base step count parameter [S1, unofficial].
*   `ray_marching_type`: String specifying the algorithm: `'trivial_non_parallel'`, `'trivial'`, `'recursive'`, or `'pyramid_recursive'` [S1, unofficial].
*   `split_type`: String specifying the splitting strategy for pyramid recursive marching: `'depth'` or `'raydepth'` [S1, unofficial].
*   `clamp_dist`: Float parameter for distance clamping, default $0.1$ [S1, unofficial].
*   `sample_index_type`: String for selecting the sample index, default `'min_abs'` [S1, unofficial].
*   `threshold`: Convergence threshold for SDF evaluation, default $5 \times 10^{-5}$ [S1, unofficial].

**Outputs:**
*   `SDF_list`: List of SDF values along the ray [S1, unofficial].
*   `marching_zdepth_list`: List of accumulated z-depths [S1, unofficial].
*   `points_list`: List of 3D points sampled along the ray [S1, unofficial].
*   `valid_mask`: Boolean mask indicating which pixels have hit the surface [S1, unofficial].
*   `min_sdf_sample`: Differentiable minimum SDF sample for gradient computation [S1, unofficial].
*   `Zdepth`: Final rendered depth map [S1, unofficial].

### Data Structures
*   `scale_list`: List of resolutions, stored in reversed order (lowest to highest) [S1, unofficial].
*   `step_list`: List of step counts for each scale. If `step_list[-1] == -1`, it is set to `march_step - sum(step_list[:-1])` [S1, unofficial].
*   `rays_list`: List of camera rays for each scale [S1, unofficial].
*   `index_maps`: Maps from lower resolution indices to higher resolution indices for upsampling [S1, unofficial].
*   `recalib_maps`: Maps for recalibrating depth/position during upsampling [S1, unofficial].
*   `valid_masks`: Boolean tensors indicating valid pixels at each scale [S1, unofficial].

### Algorithm Steps
1.  **Initialization**: Initialize `scale_list` and `step_list`. If `step_list[-1] == -1`, set `step_list[-1] = march_step - sum(step_list[:-1])` [S1, unofficial].
2.  **Pyramid Construction**: Generate a list of downscaled grid maps, rays, index maps, recalib maps, and valid masks for each scale in `scale_list` (reversed order) [S1, unofficial]. For scales other than the original (`idx > 0`), compute downscaled grid maps and rays using `get_downscaled_camera_rays` [S1, unofficial]. Compute the valid mask for the current scale by max-pooling the previous scale's valid mask using `maxpool_valid_mask_with_index` [S1, unofficial].
3.  **Multi-Scale Marching**: Iterate through scales from largest (lowest resolution) to smallest (original resolution) [S1, unofficial]. For non-final scales (`idx > 0`), perform single-scale ray marching using `ray_marching_trivial` [S1, unofficial]. Unmap the results from the valid mask indices to full image dimensions using `unmap_tensor_with_valid_mask` [S1, unofficial]. Upsample the SDF, points, and z-depth to the next higher resolution using the index map and recalib map [S1, unofficial].
4.  **Final Refinement**: For the final scale (`idx == 0`), perform recursive ray marching using `ray_marching_recursive` [S1, unofficial]. Concatenate the final scale results with the upsampled results from previous scales, filtering by the valid mask [S1, unofficial].
5.  **Gradient and Output Processing**: Initialize `min_sdf_sample_new` tensor with zeros and enable gradients [S1, unofficial]. Copy `min_sdf_sample` values to `min_sdf_sample_new` at valid mask indices [S1, unofficial]. For invalid mask indices, set `min_sdf_sample_new` to `dist + threshold - radius` to handle camera gradient [S1, unofficial]. Compute source zdepth as `init_zdepth` at valid mask plus `marching_zdepth` [S1, unofficial]. Copy `src_zdepth` to `Zdepth` at valid mask indices and reshape to $(H \times W)$ [S1, unofficial]. Update `valid_mask` using `valid_mask_render` [S1, unofficial]. Detach `Zdepth` if `no_grad_depth` is true [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch

def pyramid_recursive_ray_marching(latent_code, camera_position, intrinsic, resolution, 
                                   march_step=100, ray_marching_type='pyramid_recursive',
                                   split_type='depth', clamp_dist=0.1, 
                                   sample_index_type='min_abs', threshold=5e-5):
    # 1. Initialization
    scale_list = [(resolution[0] // (2**i), resolution[1] // (2**i)) for i in range(int(np.log2(min(resolution)))+1)]
    step_list = [march_step // (2**i) for i in range(len(scale_list))]
    if step_list[-1] == -1:
        step_list[-1] = march_step - sum(step_list[:-1])

    rays_list = []
    valid_masks = []
    index_maps = []
    recalib_maps = []
    upsampled_results = []

    # Generate rays for all scales
    for scale in reversed(scale_list):
        if scale == resolution:
            rays = compute_camera_rays(camera_position, intrinsic, scale)
        else:
            rays = get_downscaled_camera_rays(rays_list[-1], scale)
        rays_list.append(rays)
    rays_list.reverse()

    # 2. Pyramid Construction and Marching
    for idx, scale in enumerate(scale_list):
        if idx == 0:
            init_zdepth, valid_mask = compute_initial_intersections(rays_list[idx])
        else:
            valid_mask = maxpool_valid_mask_with_index(valid_masks[-1], index_maps[-1])
        valid_masks.append(valid_mask)

        if idx < len(scale_list) - 1:
            sdf_list, zdepth_list, points_list = ray_marching_trivial(
                rays_list[idx], latent_code, step_list[idx], threshold
            )
            sdf_list = unmap_tensor_with_valid_mask(sdf_list, valid_mask, resolution)
            zdepth_list = unmap_tensor_with_valid_mask(zdepth_list, valid_mask, resolution)
            points_list = unmap_tensor_with_valid_mask(points_list, valid_mask, resolution)

            index_map, recalib_map = compute_upsample_maps(valid_mask, scale, resolution)
            index_maps.append(index_map)
            recalib_maps.append(recalib_map)

            sdf_list = upsample_tensor(sdf_list, index_map, recalib_map)
            zdepth_list = upsample_tensor(zdepth_list, index_map, recalib_map)
            points_list = upsample_tensor(points_list, index_map, recalib_map)
            upsampled_results.append((sdf_list, zdepth_list, points_list))
        else:
            sdf_list, zdepth_list, points_list = ray_marching_recursive(
                rays_list[idx], latent_code, step_list[idx], threshold, split_type
            )

    # 3. Final Output Processing
    final_sdf = concatenate_results(upsampled_results + [(sdf_list, zdepth_list, points_list)], valid_masks)
    final_zdepth = concatenate_results(upsampled_results + [(sdf_list, zdepth_list, points_list)], valid_masks)
    final_points = concatenate_results(upsampled_results + [(sdf_list, zdepth_list, points_list)], valid_masks)

    min_sdf_sample = compute_min_sdf(final_sdf, sample_index_type)

    min_sdf_sample_new = torch.zeros_like(min_sdf_sample, requires_grad=True)
    min_sdf_sample_new[valid_masks[-1]] = min_sdf_sample[valid_masks[-1]]
    min_sdf_sample_new[~valid_masks[-1]] = clamp_dist + threshold - 1.0

    src_zdepth = init_zdepth + final_zdepth
    Zdepth = torch.zeros(resolution[0] * resolution[1])
    Zdepth[valid_masks[-1]] = src_zdepth[valid_masks[-1]]

    valid_mask_render = compute_valid_mask_render(final_sdf, threshold)
    valid_masks[-1] = valid_masks[-1] & valid_mask_render

    return final_sdf, final_zdepth, final_points, valid_masks[-1], min_sdf_sample_new, Zdepth

# Helper functions [G]
def compute_camera_rays(camera_position, intrinsic, resolution):
    u, v = torch.meshgrid(torch.arange(resolution[1]), torch.arange(resolution[0]), indexing='ij')
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    dirs = torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u)], dim=-1)
    dirs = dirs / torch.norm(dirs, dim=-1, keepdim=True)
    orig = torch.stack([torch.full_like(u, camera_position[0]),
                        torch.full_like(u, camera_position[1]),
                        torch.full_like(u, camera_position[2])], dim=-1)
    return orig, dirs

def get_downscaled_camera_rays(high_res_rays, low_res):
    orig, dirs = high_res_rays
    orig = torch.nn.functional.interpolate(orig.permute(2, 0, 1).unsqueeze(0), size=low_res, mode='bilinear', align_corners=False).squeeze().permute(1, 2, 0)
    dirs = torch.nn.functional.interpolate(dirs.permute(2, 0, 1).unsqueeze(0), size=low_res, mode='bilinear', align_corners=False).squeeze().permute(1, 2, 0)
    return orig, dirs

def compute_initial_intersections(rays):
    orig, dirs = rays
    a = torch.sum(dirs**2, dim=-1)
    b = 2 * torch.sum(orig * dirs, dim=-1)
    c = torch.sum(orig**2, dim=-1) - 1.0
    disc = b**2 - 4*a*c
    t = torch.where(disc > 0, (-b - torch.sqrt(disc)) / (2*a), torch.full_like(a, float('inf')))
    valid_mask = t > 0
    return t, valid_mask

def maxpool_valid_mask_with_index(prev_mask, index_map):
    return torch.nn.functional.max_pool2d(prev_mask.float().unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2).squeeze().bool()

def sphere_trace(rays, latent_code, max_iter, threshold):
    orig, dirs = rays
    t = torch.zeros_like(orig[..., 0])
    sdf_list, zdepth_list, points_list = [], [], []
    for _ in range(max_iter):
        p = orig + t.unsqueeze(-1) * dirs
        d = evaluate_sdf(latent_code, p)
        sdf_list.append(d)
        zdepth_list.append(t)
        points_list.append(p)
        hit = torch.abs(d) < threshold
        if torch.all(hit):
            break
        t = t + torch.clamp(d, min=threshold)
    return torch.stack(sdf_list), torch.stack(zdepth_list), torch.stack(points_list)

def ray_marching_trivial(rays, latent_code, steps, threshold):
    return sphere_trace(rays, latent_code, steps, threshold)

def ray_marching_recursive(rays, latent_code, steps, threshold, split_type):
    # Recursive quad subdivision march [S2, unofficial]
    orig, dirs = rays
    t = torch.zeros_like(orig[..., 0])
    sdf_list, zdepth_list, points_list = [], [], []
    for _ in range(steps):
        p = orig + t.unsqueeze(-1) * dirs
        d = evaluate_sdf(latent_code, p)
        sdf_list.append(d)
        zdepth_list.append(t)
        points_list.append(p)
        hit = torch.abs(d) < threshold
        if torch.all(hit):
            break
        t = t + torch.clamp(d, min=threshold)
    return torch.stack(sdf_list), torch.stack(zdepth_list), torch.stack(points_list)

def evaluate_sdf(latent_code, points):
    return torch.norm(points, dim=-1) - 1.0

def unmap_tensor_with_valid_mask(tensor, valid_mask, resolution):
    full_tensor = torch.full((resolution[0], resolution[1], *tensor.shape[2:]), float('nan'))
    full_tensor[valid_mask] = tensor
    return full_tensor

def compute_upsample_maps(valid_mask, current_scale, target_scale):
    index_map = torch.arange(target_scale[0] * target_scale[1]).reshape(target_scale)
    recalib_map = torch.ones(target_scale)
    return index_map, recalib_map

def upsample_tensor(tensor, index_map, recalib_map):
    return torch.nn.functional.interpolate(tensor.permute(2, 0, 1).unsqueeze(0), size=index_map.shape, mode='bilinear', align_corners=False).squeeze().permute(1, 2, 0)

def concatenate_results(results, valid_masks):
    return torch.cat([r for r in results], dim=0)

def compute_min_sdf(sdf_tensor, sample_index_type):
    if sample_index_type == 'min_abs':
        return torch.argmin(torch.abs(sdf_tensor), dim=0)
    return torch.argmin(sdf_tensor, dim=0)

def compute_valid_mask_render(sdf_tensor, threshold):
    return torch.min(torch.abs(sdf_tensor), dim=0)[0] < threshold
```

### Edge Cases and Pitfalls
*   **Gradient Handling**: Invalid mask indices must be explicitly handled to ensure proper gradient flow during training, as the SDF is undefined outside the surface [S1, unofficial].
*   **Boundaries**: The `clamp_dist` parameter prevents numerical instability when rays are far from the surface [S1, unofficial].
*   **Degenerate Input**: If the latent code does not represent a valid surface, the `valid_mask` may be empty, resulting in no output [S1, unofficial].

## Subtopics

### Recursive Raymarching
A recursive divide-and-conquer algorithm that renders SDFs by subdividing the view frustum into smaller quads to advance multiple rays simultaneously, reducing the number of samples per pixel compared to standard raymarching [S2, unofficial]. It starts by tracing an initial ray for the entire view frustum and advances all rays in that quad together. If the rays get too close to an object to advance safely as a group, the quad is recursively subdivided into four smaller quads [S2, unofficial]. This approach can render simple SDF objects with 3 to 4x fewer rays per pixel and more than triple the frame rate compared to standard raymarching, achieving up to 50 FPS on a single CPU core of a MacBook Air M1 for simple scenes [S2, unofficial].

## Operating characteristics
*   **Performance**: On simple scenes with significant empty space, the method offers significant speedups over single-scale marching [S2, unofficial]. Performance degrades in crowded scenes or with fractals where depth coherence is low [S2, unofficial].
*   **Strengths**: Efficient initialization of depth and reduced samples in empty space [S2, unofficial]. Supports differentiable rendering for gradient-based optimization [S1, unofficial].
*   **Limitations**: Complexity of implementation, potential artifacts from upsampling, sensitivity to `clamp_dist` and `threshold` parameters [S1, unofficial].
*   **When to Use**: Suitable for differentiable rendering pipelines where gradients are needed, and for scenes with large empty spaces [S1, unofficial][S2, unofficial].

## Background
Pyramid Recursive Ray Marching is part of the DIST-Renderer project, which focuses on differentiable implicit surface rendering [S1, unofficial]. It builds upon the concept of recursive raymarching for SDFs, which was independently explored as a CPU-based optimization technique to reduce ray counts by leveraging spatial coherence [S2, unofficial]. The DIST-Renderer implementation integrates this into a GPU-accelerated pipeline using PyTorch, enabling end-to-end differentiable training of implicit models [S1, unofficial].

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S2] A Recursive Algorithm to Render Signed Distance Fields, https://pointersgonewild.com/2026-03-06-a-recursive-algorithm-to-render-signed-distance-fields/, fetched 2026-10-29 (unofficial)
