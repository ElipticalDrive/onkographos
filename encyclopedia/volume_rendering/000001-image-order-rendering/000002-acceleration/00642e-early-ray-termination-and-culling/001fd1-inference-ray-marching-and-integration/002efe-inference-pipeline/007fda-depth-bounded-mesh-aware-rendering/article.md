# Depth-Bounded / Mesh-Aware Rendering
## Overview
This method renders an image at a specified camera pose, optionally using depth or mesh bounds to constrain ray marching intervals, and supports view-dependent deformation parameters and static camera overrides [S1, unofficial]. It distinguishes itself from sibling methods by explicitly using mesh-derived depth bounds to define near/far clipping planes for the integration range [S1, unofficial].
## How it works
**Inputs:**
- `render_pose`: Camera pose matrix [S1, unofficial].
- `mesh`: Optional mesh object providing geometric bounds [S1, unofficial].
- `resolution_level`: Integer controlling ray sampling density (default 2) [S1, unofficial].
- `c2w_staticcam`: Optional static camera pose override [S1, unofficial].
- `cos_anneal_ratio`, `background_rgb`: Rendering parameters [S1, unofficial].
- `use_deform`, `query_delta`, `hull`, `deltas`, `vis_coord_ind`: Deformation and sampling parameters passed to the renderer [S1, unofficial].
- `dataset`: Object providing ray generation methods [S1, unofficial].
- `renderer`: Object performing the neural rendering step [S1, unofficial].
- `H`, `W`: Image height and width in pixels [S1, unofficial].

**Outputs:**
- Rendered image as a `uint8` array of shape `[H, W, 4]` [S1, unofficial].

**Data Structures:**
- `rays_o`: Origin coordinates, shape `[N, 3]` [S1, unofficial].
- `rays_d`: Direction vectors, shape `[N, 3]` [S1, unofficial].
- `depth`: Depth values per ray, shape `[N, 1]` [S1, unofficial].
- `mask`: Validity mask, shape `[H, W, 1]` [S1, unofficial].
- `view_dirs`: List of direction tensors or `None` values [S1, unofficial].
- `batches`: List of ray/depth tuples for processing [S1, unofficial].
- `near`, `far`: Scalar or array bounds for ray marching [S1, unofficial].
- `render_out`: Dictionary containing `color_fine` and `weights` tensors [S1, unofficial].

**Steps:**
1. **Ray Generation:** If a mesh is provided, generate rays and corresponding depth values using `self.dataset.gen_rays_at_pose_with_depth(render_pose, mesh, resolution_level=2)` [S1, unofficial].
2. **Masking:** Compute a validity mask for pixels where depth is significant: `mask = (depth > 1e-5).reshape(H, W, -1).astype(np.uint8) * 255` [S1, unofficial].
3. **Static Camera Handling:** If `c2w_staticcam` is provided, generate rays for this pose; otherwise, initialize `view_dirs` as a list of `None` values matching the number of ray batches [S1, unofficial].
4. **Batching and Normalization:** Reshape and split rays into batches [S1, unofficial]. If a mesh is provided, reshape `depth` to `[-1, 1]`, cast to float, split into batches, and set `epsilon = 0.2` [S1, unofficial].
5. **Bounding Box Calculation:** For each batch, if a mesh is provided, set near/far bounds as `depth_batch ± epsilon`; otherwise, compute near/far bounds via a bounding sphere [S1, unofficial].
6. **Rendering:** Call the renderer with `view_dir`, `cos_anneal_ratio`, `background_rgb`, `use_deform`, `query_delta`, `hull`, `deltas`, and `vis_coord_ind` [S1, unofficial].
7. **Accumulation:** For each batch, accumulate fine color and summed weights per ray: `out_rgb_fine.append(np.concatenate([render_out['color_fine'].numpy(), render_out['weights'].sum(dim=-1, keepdims=True).numpy()], axis=-1))` [S1, unofficial].
8. **Post-processing:** Concatenate results, reshape to `[H, W, 4]`, scale by 256, clip to `[0, 255]`, and cast to `uint8` [S1, unofficial].

**Formulas:**
- Validity mask: $mask = \mathbb{I}(depth > 10^{-5}) \times 255$ [S1, unofficial].
- Marching bounds: $near = depth_{batch} - \epsilon$, $far = depth_{batch} + \epsilon$ [S1, unofficial].
- Output scaling: $image_{out} = \text{clip}(image_{raw} \times 256, 0, 255)$ [S1, unofficial].

**Parameters:**
- `resolution_level`: Controls ray sampling density; default is 2 [S1, unofficial].
- `epsilon`: Depth margin for bounding box expansion; default is 0.2 [S1, unofficial].

**Edge Cases and Pitfalls:**
- When `depth` values fall below $10^{-5}$, the mask zeroes out those pixels to prevent invalid marching [S1, unofficial].
- If `c2w_staticcam` is provided, it overrides the active camera pose for ray generation [S1, unofficial].
- The `near` and `far` bounds are computed per-batch when a mesh is present; otherwise, they fall back to a global sphere intersection [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def render_image(render_pose, mesh, resolution_level=2, c2w_staticcam=None, 
                 cos_anneal_ratio=0.0, background_rgb=None, use_deform=False, 
                 query_delta=None, hull=None, deltas=None, vis_coord_ind=None,
                 dataset=None, renderer=None, H=None, W=None):
    # 1. Generate rays and depth
    if mesh is not None:
        rays_o, rays_d, depth = dataset.gen_rays_at_pose_with_depth(
            render_pose, mesh, resolution_level=resolution_level
        )
    else:
        rays_o, rays_d = dataset.gen_rays_at_pose(render_pose, resolution_level)
        depth = None

    # 2. Compute mask
    if depth is not None:
        mask = (depth > 1e-5).reshape(H, W, -1).astype(np.uint8) * 255
    else:
        mask = np.ones((H, W, 1), dtype=np.uint8) * 255

    # 3. Handle static camera
    num_batches = 1
    if c2w_staticcam is not None:
        rays_o_static, rays_d_static = dataset.gen_rays_at_pose(c2w_staticcam, resolution_level)
        view_dirs = [rays_d_static]
    else:
        view_dirs = [None] * num_batches

    # 4. Prepare batches
    batches = [(rays_o, rays_d, depth)]
    epsilon = 0.2 if mesh is not None else 0.0
    out_rgb_fine = []

    for i, (rays_o_b, rays_d_b, depth_b) in enumerate(batches):
        # 5. Set near/far bounds
        if mesh is not None:
            depth_norm = depth_b.reshape(-1, 1).astype(np.float32)
            near = depth_norm - epsilon
            far = depth_norm + epsilon
        else:
            # Compute near/far via sphere intersection [G]
            near, far = 0.0, 10.0

        # 6. Call renderer
        render_out = renderer(
            view_dir=rays_d_b,
            cos_anneal_ratio=cos_anneal_ratio,
            background_rgb=background_rgb,
            use_deform=use_deform,
            query_delta=query_delta,
            hull=hull,
            deltas=deltas,
            vis_coord_ind=vis_coord_ind,
            near=near,
            far=far
        )

        # 7. Accumulate
        color_fine = render_out['color_fine'].numpy()
        weights_sum = render_out['weights'].sum(axis=-1, keepdims=True).numpy()
        out_rgb_fine.append(np.concatenate([color_fine, weights_sum], axis=-1))

    # 8. Post-processing
    result = np.concatenate(out_rgb_fine, axis=0)
    result = result.reshape(H, W, 4)
    result = result * 256
    result = np.clip(result, 0, 255).astype(np.uint8)
    return result
```
## Operating characteristics

## Background
This method is used within the inference pipeline of the NeRF-Editing framework for rendering images from trained implicit fields at new camera poses [S1, unofficial]. It leverages mesh geometry to guide the rendering process [S1, unofficial].
## Sources
[S1] IGLICT/NeRF-Editing, https://github.com/IGLICT/NeRF-Editing, fetched 2026-12-26 (unofficial)
