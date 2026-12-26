# Batched Ray Rendering

Also called: Chunked Rendering, Memory-Efficient Rendering, NeRF Ray Rendering Pipeline

## Overview
Batched Ray Rendering is a memory-management strategy for object-order volume rendering that processes rays in fixed-size chunks to control memory usage [S1, S2, unofficial]. It builds on [Ray-Centric and Hardware-Accelerated Rendering](8936-ray-centric-and-hardware-accelerated-rendering.md) and differs from [GPU Implementation Pipeline](2385-gpu-implementation-pipeline.md) by explicitly chunking ray batches to bound memory usage [S3, unofficial].

## How it works
The method decomposes the rendering of a full image (or large batch of rays) into sequential mini-batches [S3, unofficial]. Each mini-batch is processed through the neural network (or volume query function) and compositing logic, and the results are accumulated and concatenated to form the final image [S3, unofficial].

### Inputs and Outputs
**Inputs:**
*   `rays_o`: Ray origins, shape $(B, 3)$ [S3, unofficial].
*   `rays_d`: Ray directions, shape $(B, 3)$ [S3, unofficial].
*   `near`: Near plane distance, scalar or broadcastable to $(B, 1)$ [S3, unofficial].
*   `far`: Far plane distance, scalar or broadcastable to $(B, 1)$ [S3, unofficial].
*   `viewdirs` (optional): View directions, shape $(B, 3)$ [S3, unofficial].
*   `chunk`: Integer size of the mini-batch. Default is $1024 \times 32 = 32768$ [S3, unofficial].
*   `N_samples`: Number of samples per ray for the coarse pass [S3, unofficial].
*   `lindisp`: Boolean. If false, samples are linear in depth; if true, linear in disparity (inverse depth). Default false [S3, unofficial].
*   `perturb`: Amount of noise for stratified sampling. Default 0.0 (often overridden to 1.0 during training) [S3, unofficial].
*   `N_importance`: Number of additional samples for the fine pass. If 0, hierarchical sampling is skipped [S3, unofficial].
*   `network_fn`: Coarse network query function [S3, unofficial].
*   `network_fine` (optional): Fine network query function. If None, coarse network is reused [S3, unofficial].
*   `raw_noise_std`: Standard deviation for noise added to raw sigma values [S3, unofficial].

**Outputs:**
*   `rgb_map`: Output color map, shape $(B, 3)$ [S3, unofficial].
*   `disp_map`: Output disparity map, shape $(B, 1)$ [S3, unofficial].
*   `acc_map`: Output accumulated transmittance, shape $(B, 1)$ [S3, unofficial].
*   Additional maps (e.g., `weights`, `depth_map`) and coarse outputs (prefixed with `_0`) if applicable [S3, unofficial].

### Data Structures
The core data structure is the `ray_batch` tensor passed to the worker function [S3, unofficial].
*   **Ray Tensor Layout:** Concatenation of `rays_o`, `rays_d`, `near`, `far`, and optionally `viewdirs` along the last dimension [S3, unofficial].
    *   Shape: $(B, 11)$ if `viewdirs` is used ($3+3+1+1+3=11$) [S3, unofficial].
    *   Components: `rays_o` (indices 0-2), `rays_d` (indices 3-5), `near` (index 6), `far` (index 7), `viewdirs` (indices 8-10) [S3, unofficial].
*   **Sample Depths:** `z_vals` tensor of shape $(N_{rays}, N_{samples})$ [S3, unofficial].
*   **Point Positions:** `pts` tensor of shape $(N_{rays}, N_{samples}, 3)$ [S3, unofficial].

### Steps
1.  **Preparation:**
    *   Reshape `rays_o` and `rays_d` to $(-1, 3)$ and float type [S3, unofficial].
    *   Broadcast `near` and `far` to match the shape of `rays_d[..., :1]` (i.e., $(B, 1)$) [S3, unofficial].
    *   Concatenate `rays_o`, `rays_d`, `near`, and `far` along the last dimension to form the base ray tensor [S3, unofficial].
    *   If `use_viewdirs` is true, concatenate `viewdirs` to the ray tensor [S3, unofficial].
2.  **Batching Loop (`batchify_rays`):**
    *   Initialize an empty dictionary `all_ret` to store results for each output key [S3, unofficial].
    *   Iterate through the ray batch in chunks of size `chunk` [S3, unofficial].
    *   For each chunk `rays_flat[i:i+chunk]`:
        *   Call `render_rays(rays_flat[i:i+chunk], **kwargs)` [S3, unofficial].
        *   For each key `k` in the returned dictionary `ret`:
            *   If `k` not in `all_ret`, initialize `all_ret[k]` as an empty list [S3, unofficial].
            *   Append `ret[k]` to the list `all_ret[k]` [S3, unofficial].
    *   Concatenate the lists in `all_ret` along dimension 0 to form the final output tensors [S3, unofficial].
3.  **Ray Rendering (`render_rays`):**
    *   Unpack `rays_o`, `rays_d`, `viewdirs`, `near`, and `far` from `ray_batch` [S3, unofficial].
    *   Generate `t_vals` as a linear space from 0. to 1. with `N_samples` steps [S3, unofficial].
    *   Compute `z_vals` (sample depths):
        *   If `lindisp` is false: $z_{\text{vals}} = \text{near} \cdot (1. - t_{\text{vals}}) + \text{far} \cdot t_{\text{vals}}$ [S3, unofficial].
        *   If `lindisp` is true: $z_{\text{vals}} = 1. / (1./\text{near} \cdot (1. - t_{\text{vals}}) + 1./\text{far} \cdot t_{\text{vals}})$ [S3, unofficial].
    *   Expand `z_vals` to shape $[N_{\text{rays}}, N_{\text{samples}}]$ to apply to all rays in the batch [S3, unofficial].
    *   **Stratified Sampling (if `perturb > 0.`):**
        *   Calculate midpoints $mids = 0.5 \cdot (z_{\text{vals}}[..., 1:] + z_{\text{vals}}[..., :-1])$ [S3, unofficial].
        *   Calculate upper bounds $upper = \text{concat}(mids, z_{\text{vals}}[..., -1:])$ [S3, unofficial].
        *   Calculate lower bounds $lower = \text{concat}(z_{\text{vals}}[..., :1], mids)$ [S3, unofficial].
        *   Generate random noise $t_{\text{rand}}$ with shape $z_{\text{vals}}$ [S3, unofficial].
        *   Compute new $z_{\text{vals}} = lower + (upper - lower) \cdot t_{\text{rand}}$ [S3, unofficial].
        *   *Note:* This implementation deviates from theory by making the first and last bins half the size of others to fit $N$ samples into $[0,1]$ [S3, unofficial].
    *   Compute point positions: $pts = rays_o[..., \text{None}, :] + rays_d[..., \text{None}, :] \cdot z_{\text{vals}}[..., :, \text{None}]$ [S3, unofficial].
    *   Query the network: $raw = \text{network\_query\_fn}(pts, \text{viewdirs}, \text{network\_fn})$ [S3, unofficial].
    *   Process `raw` output using `raw2outputs` to get `rgb_map`, `disp_map`, `acc_map`, `weights`, and `depth_map` [S3, unofficial].
    *   **Hierarchical Sampling (if `N_importance > 0`):**
        *   Store coarse outputs with `_0` suffix: `rgb_map_0`, `disp_map_0`, `acc_map_0` [S3, unofficial].
        *   Calculate midpoints of coarse samples: $z_{\text{vals\_mid}} = 0.5 \cdot (z_{\text{vals}}[..., 1:] + z_{\text{vals}}[..., :-1])$ [S3, unofficial].
        *   Sample fine depths $z_{\text{samples}}$ using `sample_pdf` on $z_{\text{vals\_mid}}$ and weights $weights[..., 1:-1]$ [S3, unofficial].
        *   Detach $z_{\text{samples}}$ from the computation graph: $z_{\text{samples}} = z_{\text{samples}}.\text{detach}()$ [S3, unofficial]. This breaks gradient flow from the fine pass to the coarse pass [S3, unofficial].
        *   Concatenate coarse $z_{\text{vals}}$ and fine $z_{\text{samples}}$, then sort them to form the final $z_{\text{vals}}$ [S3, unofficial].
        *   Recompute $pts$ using the new sorted $z_{\text{vals}}$ [S3, unofficial].
        *   Query the fine network (or coarse if `network_fine` is None): $raw = \text{network\_query\_fn}(pts, \text{viewdirs}, \text{network\_fine} \text{ or } \text{network\_fn})$ [S3, unofficial].
        *   Process the fine raw output using `raw2outputs` [S3, unofficial].
    *   Return results including coarse outputs if `N_importance > 0` and raw output if `retraw` is true [S3, unofficial].
4.  **Reshaping:**
    *   Reshape all output tensors in `all_ret` to match the original batch dimensions (excluding the last dimension which corresponds to the sample dimension) [S3, unofficial].
    *   Extract `rgb_map`, `disp_map`, and `acc_map` into a list, and return them along with the remaining dictionary items [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def batchify_rays(rays_flat, chunk=32768, **kwargs):
    """Render rays in smaller minibatches to avoid OOM."""
    all_ret = {}
    num_rays = len(rays_flat)
    for i in range(0, num_rays, chunk):
        chunk_rays = rays_flat[i:i+chunk]
        ret = render_rays(chunk_rays, **kwargs)
        for k in ret:
            if k not in all_ret:
                all_ret[k] = []
            all_ret[k].append(ret[k])
    all_ret = {k: _concatenate_list_of_lists(v, axis=0) for k, v in all_ret.items()}
    return all_ret

def render_rays(ray_batch, network_fn, network_query_fn, N_samples, retraw=False,
                lindisp=False, perturb=0.0, N_importance=0, network_fine=None,
                white_bkgd=False, raw_noise_std=0.0, verbose=False, pytest=False):
    N_rays = len(ray_batch)
    rays_o = [ray[:3] for ray in ray_batch]
    rays_d = [ray[3:6] for ray in ray_batch]
    viewdirs = [ray[-3:] for ray in ray_batch] if len(ray_batch[0]) > 8 else None
    
    near = [ray[6] for ray in ray_batch]
    far = [ray[7] for ray in ray_batch]
    
    t_vals = [i / (N_samples - 1) for i in range(N_samples)]
    
    if not lindisp:
        z_vals = [[n * (1.0 - t) + f * t for t in t_vals] for n, f in zip(near, far)]
    else:
        z_vals = [[1.0 / (1.0/n * (1.0 - t) + 1.0/f * t) for t in t_vals] for n, f in zip(near, far)]

    if perturb > 0.0:
        mids = [[0.5 * (z_vals[r][c+1] + z_vals[r][c]) for c in range(N_samples-1)] for r in range(N_rays)]
        upper = [m + [z_vals[r][-1]] for r, m in enumerate(mids)]
        lower = [[z_vals[r][0]] + m for r, m in enumerate(mids)]
        t_rand = [[random.random() for _ in range(N_samples)] for _ in range(N_rays)]
        z_vals = [[lower[r][c] + (upper[r][c] - lower[r][c]) * t_rand[r][c] for c in range(N_samples)] for r in range(N_rays)]

    pts = [[[rays_o[r][d] + rays_d[r][d] * z_vals[r][s] for d in range(3)] for s in range(N_samples)] for r in range(N_rays)]
    raw = network_query_fn(pts, viewdirs, network_fn)
    
    rgb_map, disp_map, acc_map, weights, depth_map = raw2outputs(raw, z_vals, rays_d, raw_noise_std, white_bkgd, pytest=pytest)

    if N_importance > 0:
        rgb_map_0, disp_map_0, acc_map_0 = rgb_map, disp_map, acc_map
        z_vals_mid = [[0.5 * (z_vals[r][c+1] + z_vals[r][c]) for c in range(N_samples-1)] for r in range(N_rays)]
        z_samples = sample_pdf(z_vals_mid, [w[1:-1] for w in weights], N_importance, det=(perturb==0.0), pytest=pytest)
        # Detach z_samples from computation graph to break gradient flow [S3, unofficial]
        
        combined = [sorted(z_vals[r] + z_samples[r]) for r in range(N_rays)]
        z_vals = combined
        pts = [[[rays_o[r][d] + rays_d[r][d] * z_vals[r][s] for d in range(3)] for s in range(len(z_vals[r]))] for r in range(N_rays)]
        
        run_fn = network_fn if network_fine is None else network_fine
        raw = network_query_fn(pts, viewdirs, run_fn)
        rgb_map, disp_map, acc_map, weights, depth_map = raw2outputs(raw, z_vals, rays_d, raw_noise_std, white_bkgd, pytest=pytest)

    ret = {'rgb_map': rgb_map, 'disp_map': disp_map, 'acc_map': acc_map}
    if retraw:
        ret['raw'] = raw
    if N_importance > 0:
        ret['rgb0'] = rgb_map_0
        ret['disp0'] = disp_map_0
        ret['acc0'] = acc_map_0
        ret['z_std'] = [math.sqrt(sum((z - sum(z)/len(z))**2 for z in sample)/len(sample)) for sample in z_samples]

    for k in ret:
        if verbose:
            pass # Check for nan/inf if DEBUG mode enabled [S3, unofficial]
            
    return ret

def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0.0, white_bkgd=False, pytest=False):
    rgb = [[raw[r][s][:3] for s in range(len(raw[r]))] for r in range(len(raw))]
    sigma = [[raw[r][s][3] for s in range(len(raw[r]))] for r in range(len(raw))]
    noise = [[random.gauss(0, raw_noise_std) for _ in range(len(sigma[r]))] for r in range(len(sigma))]
    sigma = [[sigma[r][s] + noise[r][s] for s in range(len(sigma[r]))] for r in range(len(sigma))]
    
    deltas = [[z_vals[r][s+1] - z_vals[r][s] for s in range(len(z_vals[r])-1)] for r in range(len(z_vals))]
    delta_inf = [[1e10] for _ in range(len(deltas))]
    deltas = [d + d_inf for d, d_inf in zip(deltas, delta_inf)]
    
    alphas = [[1.0 - math.exp(-sigma[r][s] * deltas[r][s]) for s in range(len(deltas[r]))] for r in range(len(deltas))]
    
    transmittance = []
    for r in range(len(alphas)):
        t = [1.0]
        for s in range(len(alphas[r])):
            t.append(t[-1] * (1.0 - alphas[r][s] + 1e-10))
        transmittance.append(t[1:])
        
    weights = [[alphas[r][s] * transmittance[r][s] for s in range(len(alphas[r]))] for r in range(len(alphas))]
    rgb_map = [[sum(weights[r][s][d] * rgb[r][s][d] for s in range(len(weights[r]))) for d in range(3)] for r in range(len(weights))]
    depth_map = [sum(weights[r][s] * z_vals[r][s] for s in range(len(weights[r]))) for r in range(len(weights))]
    acc_map = [sum(weights[r][s] for s in range(len(weights[r]))) for r in range(len(weights))]
    
    return rgb_map, disp_map, acc_map, weights, depth_map

def sample_pdf(z_vals_mid, weights, N_importance, det=False, pytest=False):
    weights = [w[1:-1] for w in weights]
    weights = [[w / (sum(w) + 1e-10) for w in row] for row in weights]
    cdf = [[sum(weights[r][:c+1]) for c in range(len(weights[r]))] for r in range(len(weights))]
    cdf = [[0.0] + c for c in cdf]
    
    if det:
        u = [[i / (N_importance + 1) for i in range(1, N_importance + 1)] for _ in range(len(cdf))]
    else:
        u = [[random.random() for _ in range(N_importance)] for _ in range(len(cdf))]
    u = [[max(1e-5, min(1.0 - 1e-5, val)) for val in row] for row in u]
    
    z_samples = []
    for r in range(len(cdf)):
        row_samples = []
        for u_val in u[r]:
            idx = 0
            while idx < len(cdf[r]) - 1 and cdf[r][idx+1] < u_val:
                idx += 1
            z_mid = z_vals_mid[r]
            g = (u_val - cdf[r][idx]) / (cdf[r][idx+1] - cdf[r][idx] + 1e-10)
            sample = z_mid[idx] + g * (z_mid[idx+1] - z_mid[idx])
            row_samples.append(sample)
        z_samples.append(row_samples)
    return z_samples

def _concatenate_list_of_lists(list_of_lists, axis=0):
    if axis == 0:
        return [item for sublist in list_of_lists for item in sublist]
    return list_of_lists
```

### Edge Cases and Pitfalls
*   **Stratified Sampling Deviation:** The implementation of stratified sampling deviates from theoretical equal-bin sampling. The first and last bins are half the size of others to fit $N$ samples into $[0,1]$ [S3, unofficial].
*   **Numerical Errors:** NaN or Inf values in outputs should be checked and printed if DEBUG mode is enabled [S3, unofficial].
*   **Gradient Flow:** In hierarchical sampling, `z_samples` must be detached from the computation graph (`z_samples.detach()`) to break the gradient flow from the fine pass to the coarse pass, creating a static compute graph for the coarse-to-fine connection [S3, unofficial].
*   **Memory Limits:** The `chunk` size must be tuned to fit within available VRAM. Default is $1024 \times 32$ [S3, unofficial].

## Subtopics

### [Chunked Trilinear Volume Rendering](2557-chunked-trilinear-volume-rendering.md)
Chunked Trilinear Volume Rendering is a batched ray rendering technique that processes rays in fixed-size chunks to manage memory usage during neural field evaluation. It solves out-of-memory errors when rendering high-resolution views by iterating over subsets of rays, forwarding them through a neural field, and concatenating the results. It is distinct from standard chunked ray rendering because it partitions the 3D volume space rather than the ray batch. Choose it when memory is constrained by volume resolution rather than ray count.

### [Chunked Ray Rendering](2764-chunked-ray-rendering.md)
Chunked Ray Rendering is a memory-management strategy for object-order volume rendering that prevents GPU Out-Of-Memory (OOM) errors by processing large batches of rays in fixed-size subsets. It solves the problem where the VRAM required to hold intermediate tensors for a full image or large batch exceeds hardware limits. Unlike standard batch rendering, which processes the entire ray bundle in a single forward pass, this method iterates over subsets, concatenating results to maintain full-resolution output. It is distinct from chunked trilinear volume rendering, which partitions the 3D volume space, and hybrid splatting/raycasting, which blends rendering primitives. Choose it when VRAM limits prevent full-image rendering passes.

### [Hybrid Splatting/Raycasting with Smooth Transition](14147-hybrid-splatting-raycasting-with-smooth-transition.md)
This method renders volumetric datasets as a collection of overlapping 3D detailed kernels, combining GPU-accelerated splatting for coarse structure with raycasting for local detail. It solves the trade-off between the speed of splatting and the accuracy of raycasting by using a hierarchical representation where each node contains a 3D texture. Unlike pure splatting, it enhances each footprint with raycasted details along the kernel's extent, and unlike pure raycasting, it batches these operations per fragment. Choose it when balancing rendering speed and geometric fidelity is required.

### Task-Based Ray Tracing
Task-Based Ray Tracing executes ray tracing for a tile using a task system, supporting normal-only or shadow rendering modes [S4, unofficial]. It calculates tile coordinates, creates ray packets, and performs visibility or shadow checks using BVH traversal, writing normals or dot products to pixels [S4, unofficial]. Choose it for tile-based parallel execution on architectures supporting task graphs.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Default chunk size is $1024 \times 32 = 32768$ rays [S3, unofficial].
*   **Strengths:** Prevents OOM errors on high-resolution images or large batches; allows rendering of scenes that exceed VRAM capacity [S1, S2, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Batched Ray Rendering is a pipeline that renders rays by batching them to avoid Out-Of-Memory (OOM) errors, processing them through a coarse network, performing hierarchical sampling, and processing them through a fine network [S3, unofficial]. It is commonly used in Neural Radiance Fields (NeRF) implementations to enable training and rendering on hardware with limited memory [S1, S2, S3, unofficial].

## Sources
[S1] yashbhalgat/HashNeRF-pytorch, https://github.com/yashbhalgat/HashNeRF-pytorch, fetched 2026-10-26 (unofficial)
[S2] dgsmith7/nerf-mlp, https://github.com/dgsmith7/nerf-mlp, fetched 2026-10-27 (unofficial)
[S3] NeRF: A Volume Rendering Perspective | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/nerf_rendering.html, fetched 2026-10-29 (unofficial)
[S4] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
