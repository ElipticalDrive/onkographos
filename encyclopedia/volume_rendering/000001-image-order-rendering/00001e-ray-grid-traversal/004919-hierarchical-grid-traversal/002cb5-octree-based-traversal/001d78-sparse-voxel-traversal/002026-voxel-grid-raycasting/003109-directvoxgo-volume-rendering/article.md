# DirectVoxGO Volume Rendering

Also called: DirectVoxGO, Voxel Grid Neural Rendering

## Overview
DirectVoxGO is a volume rendering method that accelerates neural radiance field training and inference by sampling points directly on a structured voxel grid rather than uniformly along rays [S1, unofficial]. It solves the problem of inefficient ray marching in sparse scenes by using a mask cache to skip free space and a direct lookup of density and color features from the voxel grid [S1, unofficial]. It sets itself apart from standard NeRF by replacing uniform sampling with grid-based point selection and using a voxel grid with a mask cache for acceleration, whereas standard NeRF samples points uniformly along rays without spatial acceleration [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origins `rays_o` ([N, 3]), ray directions `rays_d` ([N, 3]), view directions `viewdirs` ([N, 3]), near/far distances, and rendering parameters [S1, unofficial].
*   **Outputs:** Rendered RGB images `rgb_marched` ([N, 3]), accumulated transmittance `alphainv_last` ([N]), and intermediate weights `weights` ([M]) [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D tensor storing density and color features, defined by `xyz_min` and `xyz_max` bounding boxes and a resolution `num_voxels` [S1, unofficial].
*   **Mask Cache:** A binary tensor indicating which voxels contain geometry (true) or are free space (false) [S1, unofficial].
*   **Ray Points:** `ray_pts` ([M, 3]) stores the 3D coordinates of sampled points. `ray_id` ([M]) maps each point to its originating ray. `step_id` ([M]) maps each point to its step index along the ray [S1, unofficial].

**Parameters:**
*   `stepsize`: Number of voxels per sample step [S1, unofficial].
*   `fast_color_thres`: Threshold for filtering points based on alpha or weight values; if > 0, enables optimization [S1, unofficial].
*   `voxel_size_ratio`: Ratio used to compute interval for density-to-alpha conversion [S1, unofficial].
*   `rgbnet_direct`: Boolean flag determining if the RGB network outputs direct RGB or residual features [S1, unofficial].

**Steps:**

1.  **Ray Setup:** Compute ray origins and directions from camera parameters. If NDC (Normalized Device Coordinates) is enabled, transform rays to NDC space [S1, unofficial].
    *   Ray direction computation (for `inverse_y=False`, `flip_y=False`, `mode='center'`):
        $$ \text{dirs} = \left[ \frac{i - K_{0,2}}{K_{0,0}}, \frac{j - K_{1,2}}{K_{1,1}}, 1 \right] $$
    *   NDC ray transformation:
        $$ o_0 = -\frac{1}{W/(2 \cdot \text{focal})} \frac{o_x}{o_z}, \quad d_0 = -\frac{1}{W/(2 \cdot \text{focal})} \left(\frac{d_x}{d_z} - \frac{o_x}{o_z}\right) $$

2.  **Sample Points:** Calculate step distance `stepdist = stepsize * voxel_size`. Sample points along rays within the bounding box `[xyz_min, xyz_max]`. Filter points outside the bounding box [S1, unofficial].
    *   Input: `rays_o`, `rays_d`, `near`, `far`, `stepdist`.
    *   Output: `ray_pts`, `ray_id`, `step_id`, `mask_outbbox`.

3.  **Free Space Culling:** Query the mask cache for the sampled points. Filter out points where the mask is false (free space) [S1, unofficial].

4.  **Density Query:** Query the voxel grid for density values at the remaining points [S1, unofficial].

5.  **Alpha Conversion:** Convert density to alpha using the `Raw2Alpha` function:
    $$ \alpha = 1 - (1 + \exp(\text{density} + \text{shift}))^{-\text{interval}} $$
    where `interval = stepsize * voxel_size_ratio` [S1, unofficial].

6.  **First Color Threshold:** If `fast_color_thres > 0`, filter points where `alpha > fast_color_thres` [S1, unofficial].

7.  **Weight Computation:** Compute accumulated transmittance and weights using `Alphas2Weights.apply(alpha, ray_id, N)`. This function performs a segmented sum over rays to compute weights and the final transmittance `alphainv_last` [S1, unofficial].

8.  **Second Color Threshold:** If `fast_color_thres > 0`, filter points where `weights > fast_color_thres` [S1, unofficial].

9.  **Color Query:** Query the voxel grid for color features `k0` at the remaining points [S1, unofficial].

10. **RGB Computation:**
    *   If `rgbnet is None`: `rgb = sigmoid(k0)` [S1, unofficial].
    *   If `rgbnet is not None`:
        *   If `rgbnet_direct`: `rgb_feat = k0`.
        *   Else: `k0_view = k0[:, 3:]`, `k0_diffuse = k0[:, :3]`.
        *   Compute view direction embeddings: `viewdirs_emb = (viewdirs.unsqueeze(-1) * viewfreq).flatten(-2)`, then concatenate with sin/cos of viewdirs [S1, unofficial].
        *   `rgb_feat = cat([k0_view, viewdirs_emb], -1)` [S1, unofficial].
        *   `rgb_logit = rgbnet(rgb_feat)`.
        *   If `rgbnet_direct`: `rgb = sigmoid(rgb_logit)` [S1, unofficial].
        *   Else: `rgb = sigmoid(rgb_logit + k0_diffuse)` [S1, unofficial].

11. **Accumulation:** Accumulate RGB using segmented sum:
    $$ \text{rgb\_marched} = \sum_{i \in \text{ray}} \text{weights}_i \cdot \text{rgb}_i $$
    Add background color: `rgb_marched += alphainv_last * bg` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_pts_on_rays(rays_o, rays_d, xyz_min, xyz_max, near, far, stepdist):
    ray_pts, ray_id, step_id = [], [], []
    for i, (o, d) in enumerate(zip(rays_o, rays_d)):
        t1 = [(xyz_min[j] - o[j]) / d[j] if d[j] != 0 else float('inf') for j in range(3)]
        t2 = [(xyz_max[j] - o[j]) / d[j] if d[j] != 0 else float('inf') for j in range(3)]
        t_near = max(min(t1[j], t2[j]) for j in range(3))
        t_far = min(max(t1[j], t2[j]) for j in range(3))
        t_near = max(t_near, near)
        t_far = min(t_far, far)
        if t_near >= t_far:
            continue
        num_steps = int((t_far - t_near) / stepdist) + 1
        for s in range(num_steps):
            t = t_near + s * stepdist
            pts = [o[j] + t * d[j] for j in range(3)]
            ray_pts.append(pts)
            ray_id.append(i)
            step_id.append(s)
    return ray_pts, ray_id, step_id

def alphas2weights(alpha, ray_id, N):
    weights = [0.0] * len(alpha)
    alphainv_last = [0.0] * N
    ray_points = [[] for _ in range(N)]
    for idx, rid in enumerate(ray_id):
        ray_points[rid].append(idx)
    for r in range(N):
        T = 1.0
        for idx in ray_points[r]:
            a = alpha[idx]
            weights[idx] = T * a
            T *= (1.0 - a)
        alphainv_last[r] = 1.0 - T
    return weights, alphainv_last

def render_directvoxgo(rays_o, rays_d, viewdirs, model, render_kwargs):
    far = 1e9  # Prevent premature ray termination [S1, unofficial]
    stepdist = render_kwargs['stepsize'] * model.voxel_size
    ray_pts, ray_id, step_id = sample_pts_on_rays(
        rays_o, rays_d, model.xyz_min, model.xyz_max,
        render_kwargs['near'], far, stepdist
    )
    M = len(ray_pts)

    if model.mask_cache is not None:
        mask = model.mask_cache(ray_pts)
        ray_pts = [ray_pts[i] for i in range(M) if mask[i]]
        ray_id = [ray_id[i] for i in range(M) if mask[i]]
        step_id = [step_id[i] for i in range(M) if mask[i]]
        M = len(ray_pts)

    density = model.density(ray_pts)
    interval = render_kwargs['stepsize'] * model.voxel_size_ratio
    alpha = [1.0 - (1.0 + math.exp(d + model.shift)) ** (-interval) for d in density]

    if model.fast_color_thres > 0:
        mask = [a > model.fast_color_thres for a in alpha]
        ray_pts = [ray_pts[i] for i in range(M) if mask[i]]
        ray_id = [ray_id[i] for i in range(M) if mask[i]]
        step_id = [step_id[i] for i in range(M) if mask[i]]
        density = [density[i] for i in range(M) if mask[i]]
        alpha = [alpha[i] for i in range(M) if mask[i]]
        M = len(ray_pts)

    weights, alphainv_last = alphas2weights(alpha, ray_id, len(rays_o))

    if model.fast_color_thres > 0:
        mask = [w > model.fast_color_thres for w in weights]
        weights = [weights[i] for i in range(M) if mask[i]]
        alpha = [alpha[i] for i in range(M) if mask[i]]
        ray_pts = [ray_pts[i] for i in range(M) if mask[i]]
        ray_id = [ray_id[i] for i in range(M) if mask[i]]
        step_id = [step_id[i] for i in range(M) if mask[i]]
        M = len(ray_pts)

    k0 = model.k0(ray_pts)
    if model.rgbnet is None:
        rgb = [math.sigmoid(k) for k in k0]
    else:
        if model.rgbnet_direct:
            k0_view = k0
        else:
            k0_view = [k[3:] for k in k0]
            k0_diffuse = [k[:3] for k in k0]
        viewdirs_norm = [v / math.sqrt(sum(x*x for x in v)) for v in viewdirs]  # Normalize view directions [G]
        viewdirs_emb = []
        for v in viewdirs_norm:
            emb = [v[j] * model.viewfreq for j in range(3)]
            emb += [math.sin(x) for x in emb] + [math.cos(x) for x in emb]
            viewdirs_emb.append(v + emb)
        viewdirs_emb_flat = [viewdirs_emb[rid] for rid in ray_id]
        rgb_feat = [k0_view[i] + viewdirs_emb_flat[i] for i in range(M)]
        rgb_logit = model.rgbnet(rgb_feat)
        if model.rgbnet_direct:
            rgb = [math.sigmoid(r) for r in rgb_logit]
        else:
            rgb = [math.sigmoid(rgb_logit[i] + k0_diffuse[i]) for i in range(M)]

    rgb_marched = [0.0] * len(rays_o)
    for i in range(M):
        rgb_marched[ray_id[i]] += weights[i] * rgb[i]
    for i in range(len(rays_o)):
        rgb_marched[i] += alphainv_last[i] * render_kwargs['bg']
    return rgb_marched, alphainv_last
```

**Edge Cases and Pitfalls:**
*   **Far Distance:** The `far` distance can be too small, causing rays to stop prematurely when hitting the scene bounding box. The code sets `far = 1e9` to prevent this [S1, unofficial].
*   **View Directions:** View directions are passed as input and must be normalized for view-dependent color computation [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is implemented in the DirectVoxGO repository [S1, unofficial]. It builds on the idea of using voxel grids for neural rendering, aiming to improve efficiency over standard NeRF by leveraging spatial acceleration structures [S1, unofficial].

## Sources
[S1] DirectVoxGO, https://github.com/sunset1995/DirectVoxGO, fetched 2026-10-26 (unofficial)
