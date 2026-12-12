# Adaptive Sampling with Uniform Fallback


## Overview
This method generates sample points along rays using an adaptive estimator, then detects rays that receive too few samples and replaces their sparse adaptive sets with a dense uniform distribution [S1, unofficial]. It builds on [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) by guaranteeing a minimum sample density per ray through uniform fallback [G].

## How it works
**Inputs:**
- Ray origins $\mathbf{o}$ and directions $\mathbf{d}$ for $N_v$ rays [S1, unofficial].
- Axis-Aligned Bounding Box (AABB) of the volume [S1, unofficial].
- Adaptive sampling estimator interface [G].
- Parameters: `step_size` (base resolution for adaptive), `enable_fallback` (boolean), `fallback_when_samples` (integer threshold $K_{min}$), `fallback_samples` (integer $K_{fb}$ for uniform fallback) [S1, unofficial].

**Outputs:**
- Tensor of sample start times $t_s$ and end times $t_e$ for all samples [S1, unofficial].
- Tensor of ray indices mapping each sample to its parent ray [S1, unofficial].
- Boolean tensor indicating valid rays [S1, unofficial].

**Data Structures:**
- `ray_idx`: 1D integer tensor of shape $(N_{samples})$ [S1, unofficial].
- `t_s`, `t_e`: 1D float tensors of shape $(N_{samples})$ [S1, unofficial].
- `valid`: 1D boolean tensor of shape $(N_v)$ [S1, unofficial].

**Steps:**

1. **Ray-AABB Intersection:** Compute $t_{near}$ and $t_{far}$ for each ray against the volume AABB [S1, unofficial]. Filter rays where $t_{far} > t_{near}$ [S1, unofficial]. Let $N_{valid}$ be the count of such rays [S1, unofficial]. If $N_{valid} = 0$, return empty tensors for $t_s, t_e, ray\_idx, valid$ [S1, unofficial].

2. **Adaptive Sampling:** Call the adaptive estimator with valid ray origins, directions, $t_{near}$, $t_{far}$, and `step_size` [S1, unofficial]. This returns `ray_idx_ad`, `t_s_ad`, and `t_e_ad` [S1, unofficial]. Convert `ray_idx_ad` to `torch.long` [S1, unofficial].

3. **Fallback Detection:** If `enable_fallback` is True, count samples per ray using `torch.bincount(ray_idx_ad, minlength=N_v)` [S1, unofficial]. Identify rays with counts $< K_{min}$ as `low_ids` [S1, unofficial]. For rays in `low_ids`, compute uniform samples: $\Delta t = \frac{t_{far,i} - t_{near,i}}{K_{fb}}$, $t_{s,fb} = t_{near,i} + k \cdot \Delta t$, $t_{e,fb} = t_{s,fb} + \Delta t$ for $k = 0, \dots, K_{fb}-1$, and clamp the final $t_{e,fb}$ to $t_{far,i}$ [S1, unofficial]. Construct `ray_idx_fb` entries for these samples, all set to $i$ [S1, unofficial].

4. **Concatenation:** Combine adaptive and fallback samples by concatenating $t_s$, $t_e$, and $ray\_idx$ tensors [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_samples(rays_o, rays_d, t_near, t_far, step_size, 
                     enable_fallback, fallback_when_samples, fallback_samples):
    # Step 1: Ray-AABB Intersection
    valid_mask = t_far > t_near
    rays_o_valid = rays_o[valid_mask]
    rays_d_valid = rays_d[valid_mask]
    t_near_valid = t_near[valid_mask]
    t_far_valid = t_far[valid_mask]
    Nv = rays_o_valid.size(0)

    if Nv == 0:
        return torch.empty(0), torch.empty(0), torch.empty(0, dtype=torch.long), valid_mask

    # Step 2: Adaptive Sampling
    # Calls the adaptive sampling estimator [G]
    ray_idx_ad, t_s_ad, t_e_ad = adaptive_sampler(rays_o_valid, rays_d_valid, t_near_valid, t_far_valid, step_size)
    ray_idx_ad = ray_idx_ad.long()

    # Step 3: Fallback Detection
    t_s_fb_list = []
    t_e_fb_list = []
    ray_idx_fb_list = []

    if enable_fallback:
        sample_counts = torch.bincount(ray_idx_ad, minlength=Nv)
        low_ids = torch.where(sample_counts < fallback_when_samples)[0]

        if len(low_ids) > 0:
            t0s = t_near_valid[low_ids]
            t1s = t_far_valid[low_ids]
            dt = (t1s - t0s) / fallback_samples

            k = torch.arange(fallback_samples, device=rays_o_valid.device)
            t_s_fb = t0s[:, None] + k * dt
            t_e_fb = t_s_fb + dt
            t_e_fb[:, -1] = t1s

            ray_idx_fb = low_ids[:, None].repeat(1, fallback_samples).flatten()
            t_s_fb = t_s_fb.flatten()
            t_e_fb = t_e_fb.flatten()

            t_s_fb_list.append(t_s_fb)
            t_e_fb_list.append(t_e_fb)
            ray_idx_fb_list.append(ray_idx_fb)

    # Step 4: Concatenation
    if t_s_fb_list:
        t_s_fb = torch.cat(t_s_fb_list)
        t_e_fb = torch.cat(t_e_fb_list)
        ray_idx_fb = torch.cat(ray_idx_fb_list)
        t_s = torch.cat([t_s_ad, t_s_fb])
        t_e = torch.cat([t_e_ad, t_e_fb])
        ray_idx = torch.cat([ray_idx_ad, ray_idx_fb])
    else:
        t_s = t_s_ad
        t_e = t_e_ad
        ray_idx = ray_idx_ad

    return t_s, t_e, ray_idx, valid_mask
```

**Edge Cases:**
- **No Valid Rays:** Handled by returning empty tensors immediately [S1, unofficial].
- **Precision:** Clamping the final $t_e$ to $t_{far}$ prevents gaps or overlaps at the volume boundary due to floating-point drift [G].
- **Degenerate Rays:** Rays with $t_{near} = t_{far}$ (tangent or outside) are filtered out in Step 1 [S1, unofficial].

## Subtopics

### [Density Grid Sampler (JNeRF)](15611-density-grid-sampler-jnerf.md)
The Density Grid Sampler accelerates ray marching in NeRF by using a 3D density grid to skip empty space, combined with cascaded grids and non-uniform sampling. It builds on [Adaptive Sampling with Uniform Fallback](4816-adaptive-sampling-with-uniform-fallback.md) by replacing uniform sampling with adaptive steps guided by the occupancy grid.

## Operating characteristics
Time and memory complexity are not given in the sources. Measured performance with specific hardware, resolution, and scenes is not given in the sources. Scaling behavior is not given in the sources. Strengths include guaranteeing minimum sample density to prevent artifacts where adaptive estimators fail [G]. Limitations include potential computational overhead if many rays trigger fallback, effectively degrading to uniform sampling for those rays [G]. It is recommended when visual fidelity is critical and adaptive methods are known to produce sparse samples in certain regions [G].

## Background
This method is described in the CoroNeRF_public repository [S1, unofficial], which implements adaptive sampling via nerfacc with a uniform fallback mechanism [S1, unofficial].

## Sources
[S1] AlanHsu314/CoroNeRF_public, https://github.com/AlanHsu314/CoroNeRF_public, fetched 2026-10-27 (unofficial)
