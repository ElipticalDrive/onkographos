# Batched Ray Rendering

Also called: Chunked Rendering, Memory-Efficient Rendering, NeRF Ray Rendering Pipeline

## Overview
Batched Ray Rendering is a memory-management strategy for object-order volume rendering that prevents GPU Out-Of-Memory (OOM) errors by processing large batches of rays in fixed-size subsets [S1, S2, unofficial]. It solves the problem where the VRAM required to hold intermediate tensors for a full image or large batch exceeds hardware limits [S1, S2, unofficial]. Unlike standard batch rendering, which processes the entire ray bundle in a single forward pass, this method iterates over subsets, concatenating results to maintain full-resolution output [S1, S2, unofficial].

## How it works
The method decomposes the rendering of an entire image (or large ray batch) into sequential mini-batches [S3, unofficial]. Each mini-batch is processed through a neural field (coarse and optionally fine networks) using standard volume rendering accumulation, and the results are concatenated along the batch dimension to form the final image [S3, unofficial].

### Inputs and Outputs
**Inputs:**
*   `rays_o`: Ray origins, shape $(B, 3)$, float32 [S3, unofficial].
*   `rays_d`: Ray directions, shape $(B, 3)$, float32 [S3, unofficial].
*   `near`: Near plane distance, scalar or shape $(B, 1)$, float32 [S3, unofficial].
*   `far`: Far plane distance, scalar or shape $(B, 1)$, float32 [S3, unofficial].
*   `viewdirs` (optional): View directions, shape $(B, 3)$, float32. Used if `use_viewdirs` is true [S3, unofficial].
*   `chunk`: Integer, size of the mini-batch. Default: $1024 \times 32 = 32768$ [S3, unofficial].
*   `N_samples`: Integer, number of samples per ray for the coarse pass [S3, unofficial].
*   `N_importance`: Integer, number of additional samples for the fine pass. If 0, hierarchical sampling is skipped [S3, unofficial].
*   `lindisp`: Boolean. If false, samples are linear in depth. If true, samples are linear in disparity (inverse depth). Default: false [S3, unofficial].
*   `perturb`: Float. Amount of noise added for stratified sampling. Default: 0.0 (often overridden to 1.0 during training) [S3, unofficial].
*   `network_fn`: Function to query the coarse neural network [S3, unofficial].
*   `network_query_fn`: Function wrapping `network_fn` to handle positional encoding and query logic [S3, unofficial].
*   `network_fine` (optional): Function to query the fine neural network. If None, `network_fn` is reused [S3, unofficial].
*   `raw_noise_std`: Float. Standard deviation for noise added to raw sigma values [S3, unofficial].

**Outputs:**
*   `rgb_map`: Rendered color, shape $(B, 3)$ [S3, unofficial].
*   `disp_map`: Disparity map, shape $(B, 1)$ [S3, unofficial].
*   `acc_map`: Accumulated opacity/transmittance, shape $(B, 1)$ [S3, unofficial].
*   Optional: `raw` (fine), `rgb0`, `disp0`, `acc0` (coarse), `z_std` [S3, unofficial].

### Data Structures
The core data structure is the `ray_batch` tensor passed to `render_rays` [S3, unofficial]. It is formed by concatenating ray components along the last dimension [S3, unofficial].
*   **Base Ray Tensor**: Shape $(N_{rays}, 7)$ or $(N_{rays}, 10)$ if view directions are included.
    *   Columns 0-2: `rays_o` (origin x, y, z) [S3, unofficial].
    *   Columns 3-5: `rays_d` (direction x, y, z) [S3, unofficial].
    *   Columns 6: `near` [S3, unofficial].
    *   Column 7: `far` [S3, unofficial].
    *   Columns 8-10 (if `use_viewdirs`): `viewdirs` (x, y, z) [S3, unofficial].
    *   *Note*: The source describes a shape of $(B, 11)$ when including viewdirs, implying specific padding or concatenation order: `rays_o` (3) + `rays_d` (3) + `near` (1) + `far` (1) + `viewdirs` (3) = 11 [S3, unofficial].

### Algorithm Steps

1.  **Preparation**:
    *   Reshape `rays_o` and `rays_d` to $[-1, 3]$ and cast to float32 [S3, unofficial].
    *   Broadcast `near` and `far` to match the shape of `rays_d[..., :1]` (i.e., shape $(B, 1)$) [S3, unofficial].
    *   Concatenate `rays_o`, `rays_d`, `near`, and `far` along the last dimension to form the base ray tensor [S3, unofficial].
    *   If `use_viewdirs` is true, concatenate `viewdirs` to the ray tensor [S3, unofficial].

2.  **Batching Loop (`batchify_rays`)**:
    *   Initialize an empty dictionary `all_ret` to store results for each output key [S3, unofficial].
    *   Iterate through the ray tensor in chunks of size `chunk` (default 32768) [S3, unofficial].
    *   For each chunk `rays_flat[i:i+chunk]`, call `render_rays` [S3, unofficial].
    *   For each key `k` in the returned dictionary `ret`:
        *   If `k` is not in `all_ret`, initialize `all_ret[k]` as an empty list [S3, unofficial].
        *   Append `ret[k]` to `all_ret[k]` [S3, unofficial].
    *   Concatenate all lists in `all_ret` along dimension 0 (the batch dimension) to form the final output tensors [S3, unofficial].

3.  **Ray Rendering (`render_rays`)**:
    *   Unpack `rays_o`, `rays_d`, `viewdirs`, `near`, and `far` from `ray_batch` [S3, unofficial].
    *   Generate `t_vals` as a linear space from 0.0 to 1.0 with `N_samples` steps [S3, unofficial].
    *   Compute `z_vals` (sample depths):
        *   If `lindisp` is false: $z_{\text{vals}} = \text{near} \times (1. - t_{\text{vals}}) + \text{far} \times t_{\text{vals}}$ [S3, unofficial].
        *   If `lindisp` is true: $z_{\text{vals}} = 1. / (1./\text{near} \times (1. - t_{\text{vals}}) + 1./\text{far} \times t_{\text{vals}})$ [S3, unofficial].
    *   Expand `z_vals` to shape $[N_{\text{rays}}, N_{\text{samples}}]$ to apply to all rays in the batch [S3, unofficial].
    *   **Stratified Sampling** (if `perturb > 0.`):
        *   Calculate midpoints $mids = 0.5 \times (z_{\text{vals}}[..., 1:] + z_{\text{vals}}[..., :-1])$ [S3, unofficial].
        *   Calculate upper bounds: $upper = \text{concat}(mids, z_{\text{vals}}[..., -1:])$ [S3, unofficial].
        *   Calculate lower bounds: $lower = \text{concat}(z_{\text{vals}}[..., :1], mids)$ [S3, unofficial].
        *   Generate random noise $t_{\text{rand}}$ with shape $[N_{\text{rays}}, N_{\text{samples}}]$ [S3, unofficial].
        *   Update $z_{\text{vals}} = lower + (upper - lower) \times t_{\text{rand}}$ [S3, unofficial].
        *   *Pitfall*: This implementation deviates from theory by making the first and last bins half the size of others to fit $N$ samples into $[0,1]$, whereas theory assumes equal bin lengths [S3, unofficial].
    *   Compute point positions: $pts = rays_o[..., \text{None}, :] + rays_d[..., \text{None}, :] \times z_{\text{vals}}[..., :, \text{None}]$ [S3, unofficial].
    *   Query network: `raw` = `network_query_fn(pts, viewdirs, network_fn)` [S3, unofficial].
    *   Process raw output: `rgb_map`, `disp_map`, `acc_map`, `weights`, `depth_map` = `raw2outputs(raw, z_vals, rays_d, raw_noise_std, ...)` [S3, unofficial].
    *   **Hierarchical Sampling** (if `N_importance > 0`):
        *   Store coarse outputs with `_0` suffix (e.g., `rgb_map_0`) [S3, unofficial].
        *   Calculate midpoints of coarse samples: $z_{\text{vals\_mid}} = 0.5 \times (z_{\text{vals}}[..., 1:] + z_{\text{vals}}[..., :-1])$ [S3, unofficial].
        *   Sample fine depths: $z_{\text{samples}} = \text{sample\_pdf}(z_{\text{vals\_mid}}, weights[..., 1:-1], N_{\text{importance}}, \dots)$ [S3, unofficial].
        *   Detach $z_{\text{samples}}$ from the computation graph to break gradient flow from the fine pass to the coarse pass: $z_{\text{samples}} = z_{\text{samples}}.\text{detach}()$ [S3, unofficial].
        *   Concatenate coarse $z_{\text{vals}}$ and fine $z_{\text{samples}}$, then sort them to form the final $z_{\text{vals}}$ [S3, unofficial].
        *   Recompute $pts$ using the new sorted $z_{\text{vals}}$ [S3, unofficial].
        *   Query the fine network (or coarse if `network_fine` is None): `raw` = `network_query_fn(pts, viewdirs, network_fine)` [S3, unofficial].
        *   Process fine raw output: `rgb_map`, `disp_map`, `acc_map`, `weights`, `depth_map` = `raw2outputs(raw, z_vals, rays_d, ...)` [S3, unofficial].
    *   Return results, including coarse outputs if `N_importance > 0` and raw output if `retraw` is true [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def linspace(start, stop, steps):
    if steps == 1: return [start]
    return [start + i * (stop - start) / (steps - 1) for i in range(steps)]

def batchify_rays(rays_flat, chunk=32768, **kwargs):
    all_ret = {}
    N = len(rays_flat)
    for i in range(0, N, chunk):
        ray_batch = rays_flat[i : i + chunk]
        ret = render_rays(ray_batch, **kwargs)
        for k in ret:
            if k not in all_ret: all_ret[k] = []
            all_ret[k].append(ret[k])
    final_ret = {k: [item for sublist in all_ret[k] for item in sublist] for k in all_ret}
    return final_ret

def render_rays(ray_batch, network_fn, network_query_fn, N_samples, retraw=False, lindisp=False, perturb=0.0, N_importance=0, network_fine=None, white_bkgd=False, raw_noise_std=0.0, verbose=False):
    N_rays = len(ray_batch)
    rays_o = [ray[:3] for ray in ray_batch]
    rays_d = [ray[3:6] for ray in ray_batch]
    viewdirs = [ray[-3:] if len(ray) > 8 else None for ray in ray_batch]
    if viewdirs and all(v is None for v in viewdirs): viewdirs = None
    bounds = [ray[6:8] for ray in ray_batch]
    near = [b[0] for b in bounds]
    far = [b[1] for b in bounds]

    t_vals = linspace(0.0, 1.0, N_samples)
    if not lindisp:
        z_vals = [[n * (1.0 - t) + f * t for t in t_vals] for n, f in zip(near, far)]
    else:
        z_vals = [[1.0 / (1.0/n * (1.0 - t) + 1.0/f * t) for t in t_vals] for n, f in zip(near, far)]
    z_vals = [row[:] for _ in range(N_rays) for row in z_vals]

    if perturb > 0.0:
        mids = [[0.5 * (z_vals[i][j+1] + z_vals[i][j]) for j in range(N_samples-1)] for i in range(N_rays)]
        upper = [m + [z_vals[i][-1]] for i, m in enumerate(mids)]
        lower = [[z_vals[i][0]] + m for i, m in enumerate(mids)]
        t_rand = [[random.random() for _ in range(N_samples)] for _ in range(N_rays)]
        z_vals = [[lower[i][j] + (upper[i][j] - lower[i][j]) * t_rand[i][j] for j in range(N_samples)] for i in range(N_rays)]

    pts = [[[rays_o[i][k] + rays_d[i][k] * z_vals[i][j] for k in range(3)] for j in range(N_samples)] for i in range(N_rays)]
    raw = network_query_fn(pts, viewdirs, network_fn)
    rgb_map, disp_map, acc_map, weights, depth_map = raw2outputs(raw, z_vals, rays_d, raw_noise_std, white_bkgd)

    if N_importance > 0:
        rgb_map_0, disp_map_0, acc_map_0 = rgb_map, disp_map, acc_map
        z_vals_mid = [[0.5 * (z_vals[i][j+1] + z_vals[i][j]) for j in range(N_samples-1)] for i in range(N_rays)]
        z_samples = sample_pdf(z_vals_mid, [w[1:-1] for w in weights], N_importance, det=(perturb==0.0))
        z_samples = [row[:] for row in z_samples]
        z_vals = [sorted(z + s) for z, s in zip(z_vals, z_samples)]
        pts = [[[rays_o[i][k] + rays_d[i][k] * z_vals[i][j] for k in range(3)] for j in range(len(z_vals[i]))] for i in range(N_rays)]
        run_fn = network_fn if network_fine is None else network_fine
        raw = network_query_fn(pts, viewdirs, run_fn)
        rgb_map, disp_map, acc_map, weights, depth_map = raw2outputs(raw, z_vals, rays_d, raw_noise_std, white_bkgd)

    ret = {'rgb_map': rgb_map, 'disp_map': disp_map, 'acc_map': acc_map}
    if N_importance > 0:
        ret['rgb0'] = rgb_map_0
        ret['disp0'] = disp_map_0
        ret['acc0'] = acc_map_0
        ret['z_std'] = [math.sqrt(sum((x - sum(row)/len(row))**2 for x in row)/len(row)) for row in z_vals]
    if retraw: ret['raw'] = raw
    return ret

def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0.0, white_bkgd=False, pytest=False):
    rgb = [[raw[i][j][:3] for j in range(len(raw[i]))] for i in range(len(raw))]
    sigma = [[raw[i][j][3] for j in range(len(raw[i]))] for i in range(len(raw))]
    noise = [[random.gauss(0, raw_noise_std) for _ in row] for row in sigma]
    sigma = [[sigma[i][j] + noise[i][j] for j in range(len(sigma[i]))] for i in range(len(sigma))]
    deltas = [[z_vals[i][j+1] - z_vals[i][j] for j in range(len(z_vals[i])-1)] for i in range(len(z_vals))]
    delta_inf = [1e10] * len(deltas)
    deltas = [d + [di] for d, di in zip(deltas, delta_inf)]
    alpha = [1.0 - math.exp(-sigma[i][j] * deltas[i][j]) for i in range(len(sigma)) for j in range(len(sigma[i]))]
    alpha = [[alpha[i*len(sigma[i])+j] for j in range(len(sigma[i]))] for i in range(len(sigma))]
    T = [[math.prod([1.0 - alpha[i][k] for k in range(j+1)]) for j in range(len(alpha[i]))] for i in range(len(alpha))]
    T = [[[1.0] + T[i][:-1]] for i in range(len(T))]
    weights = [[alpha[i][j] * T[i][j] for j in range(len(alpha[i]))] for i in range(len(alpha))]
    rgb_map = [[sum(weights[i][j] * rgb[i][j][k] for j in range(len(weights[i]))) for k in range(3)] for i in range(len(weights))]
    depth_map = [sum(weights[i][j] * z_vals[i][j] for j in range(len(weights[i]))) for i in range(len(weights))]
    disp_map = [1.0 / max(d, 1e-10) for d in depth_map]
    acc_map = [sum(weights[i]) for i in range(len(weights))]
    return rgb_map, disp_map, acc_map, weights, depth_map

def sample_pdf(bins, weights, N_importance, det=False, pytest=False):
    weights = [[w + 1e-5 for w in row] for row in weights]
    pdf = [[w / sum(row) for w in row] for row in weights]
    cdf = [[sum(pdf[i][:j+1]) for j in range(len(pdf[i]))] for i in range(len(pdf))]
    cdf = [[[0.0] + cdf[i]] for i in range(len(cdf))]
    if det:
        u = [linspace(0.0, 1.0, N_importance) for _ in range(len(cdf))]
    else:
        u = [random.sample([x/N_importance for x in range(N_importance)], N_importance) for _ in range(len(cdf))]
    import bisect
    inds = [[bisect.bisect_right(row, val) for row, val in zip(cdf[i], u[i])] for i in range(len(cdf))]
    below = [[max(0, ind-1) for ind in row] for row in inds]
    above = [[min(len(cdf[0])-1, ind) for ind in row] for row in inds]
    cdf_g = [[cdf[i][b][0] if b==a else cdf[i][b][1] for b, a in zip(row_b, row_a)] for i, row_b, row_a in enumerate(zip(below, above))]
    bins_g = [[bins[i][b] if b==a else bins[i][a] for b, a in zip(row_b, row_a)] for i, row_b, row_a in enumerate(zip(below, above))]
    denom = [cdf_g[i][j+1] - cdf_g[i][j] for i in range(len(cdf_g)) for j in range(len(cdf_g[i])-1)]
    denom = [1.0 if d < 1e-5 else d for d in denom]
    t = [(u[i][j] - cdf_g[i][j]) / denom[i*len(cdf_g[i])+j] for i in range(len(u)) for j in range(len(u[i]))]
    samples = [[bins_g[i][j] + t[i*len(bins_g[i])+j] * (bins_g[i][j+1] - bins_g[i][j]) for j in range(len(bins_g[i]))] for i in range(len(bins_g))]
    return samples
```

### Edge Cases and Pitfalls
*   **Stratified Sampling Deviation**: The implementation uses half-sized bins at the boundaries to fit $N$ samples into $[0,1]$, which deviates from the theoretical assumption of equal bin lengths [S3, unofficial].
*   **Gradient Flow**: In hierarchical sampling, fine samples $z_{\text{samples}}$ must be detached from the computation graph (`z_samples.detach()`) to prevent gradients from flowing back through the fine pass to the coarse pass [S3, unofficial].
*   **Numerical Stability**: NaN or Inf values in outputs should be checked, especially during debugging [S3, unofficial].
*   **View Directions**: If `use_viewdirs` is false, `viewdirs` should be None or not concatenated, and the network query function must handle this [S3, unofficial].

## Subtopics

### [Chunked Trilinear Volume Rendering](2557-chunked-trilinear-volume-rendering.md)
Chunked Trilinear Volume Rendering is a batched ray rendering technique that processes rays in fixed-size chunks to manage memory usage during neural field evaluation. It solves out-of-memory errors when rendering high-resolution views by iterating over subsets of rays, forwarding them through a neural field, and concatenating the results.

### [Chunked Ray Rendering](2764-chunked-ray-rendering.md)
Chunked Ray Rendering is a memory-management strategy for object-order volume rendering that prevents GPU Out-Of-Memory (OOM) errors by processing large batches of rays in fixed-size subsets. It solves the problem where the VRAM required to hold intermediate tensors for a full image or large batch exceeds hardware limits. Unlike standard batch rendering, which processes the entire ray bundle in a single forward pass, this method iterates over subsets, concatenating results to maintain full-resolution output.

### [Hybrid Splatting/Raycasting with Smooth Transition](14147-hybrid-splatting-raycasting-with-smooth-transition.md)
This method renders volumetric datasets as a collection of overlapping 3D detailed kernels, combining GPU-accelerated splatting for coarse structure with raycasting for local detail. It solves the trade-off between the speed of splatting and the accuracy of raycasting by using a hierarchical representation where each node contains a 3D texture. Unlike pure splatting, it enhances each footprint with raycasted details along the kernel's extent, and unlike pure raycasting, it batches these operations per fragment.

## Operating characteristics
*   **Time Complexity**: $O(N_{rays} \times N_{samples} \times C)$, where $C$ is the cost of the neural network query per sample. The batching does not change the asymptotic complexity but adds overhead from loop iterations and concatenation [G].
*   **Memory Complexity**: $O(chunk \times N_{samples} \times \text{output\_size})$. The memory usage is bounded by the chunk size, allowing rendering of arbitrarily large images given sufficient compute time [G].
*   **Measured Performance**: Default chunk size is $1024 \times 32 = 32768$ rays [S3, unofficial]. This value balances GPU occupancy and memory constraints [G].
*   **Strengths**: Prevents OOM errors on standard hardware; enables rendering of high-resolution images and large batches; simple to implement as a wrapper around existing ray rendering functions [G].
*   **Limitations**: Adds overhead from loop management and tensor concatenation; does not optimize the underlying ray marching or network query efficiency [G].
*   **When to Use**: When rendering large images or batches that exceed GPU memory limits for intermediate tensors [G].
*   **When Not to Use**: When memory is sufficient for full-batch rendering, as batching adds overhead [G].

## Background
Batched Ray Rendering is a pipeline that renders rays by batching them to avoid Out-Of-Memory (OOM) errors, processing them through a coarse network, performing hierarchical sampling, and processing them through a fine network [S3, unofficial]. It is a core component of the NeRF (Neural Radiance Fields) rendering pipeline, enabling the training and inference of large-scale neural radiance fields on consumer hardware [S3, unofficial].

## Sources
[S1] yashbhalgat/HashNeRF-pytorch, https://github.com/yashbhalgat/HashNeRF-pytorch, fetched 2026-10-26 (unofficial)
[S2] dgsmith7/nerf-mlp, https://github.com/dgsmith7/nerf-mlp, fetched 2026-10-27 (unofficial)
[S3] NeRF: A Volume Rendering Perspective | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/nerf_rendering.html, fetched 2026-10-29 (unofficial)
[S4] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
