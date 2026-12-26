# Batch Stratified Sampling

Also called: StratifiedSampler, Uniform Stratified Sampling

## Overview
Batch Stratified Sampling generates $N_c$ evenly-spaced depth bins in the interval $[near, far]$ and perturbs sample positions within each bin to reduce aliasing artifacts during volume rendering [S1, unofficial]. It divides the parameter space into strata and places one sample per stratum to reduce variance compared to pure random sampling [S2, unofficial]. It explicitly batches the computation of bin boundaries and random perturbations for multiple rays simultaneously, optimizing for GPU throughput [G].

## How it works
**Inputs:**
- `ray_o`: Tensor of shape `(*, 3)`, ray origins.
- `ray_d`: Tensor of shape `(*, 3)`, ray directions.
- `near`: Tensor of shape `(*)`, near clipping plane distances.
- `far`: Tensor of shape `(*)`, far clipping plane distances.
- `N_c`: Integer, number of depth bins (strata) per ray.

**Outputs:**
- `t_vals`: Tensor of shape `(*, N_c)`, sampled depth parameters along each ray.
- `pts`: Tensor of shape `(*, N_c, 3)`, 3D coordinates of the samples.
- `dirs`: Tensor of shape `(*, N_c, 3)`, ray directions repeated for each sample.

**Data Structures:**
- `t_vals`: Float tensor storing the depth parameter $t$ for each sample.
- `pts`: Float tensor storing Cartesian coordinates $(x, y, z)$ for each sample.
- `dirs`: Float tensor storing the ray direction vector $(d_x, d_y, d_z)$ for each sample.

**Steps:**
1. **Create Normalized Boundaries:** Compute evenly spaced depth values in the normalized interval $[0, 1]$:
   $$ t_{\text{norm}} = \text{linspace}(0, 1, N_c + 1) $$
   This creates $N_c + 1$ boundaries defining $N_c$ intervals [S4, unofficial].
2. **Expand to Batch Dimensions:** Expand $t_{\text{norm}}$ to shape `(*, N_c + 1)` to match ray batch dimensions [S1, unofficial].
3. **Compute Midpoints:** Calculate midpoints between adjacent boundaries:
   $$ m = 0.5 \times (t_{\text{norm}}[:, 1:] + t_{\text{norm}}[:, :-1]) $$
   Shape: `(*, N_c - 1)` [S3, unofficial].
4. **Construct Lower Bounds:** Concatenate the first boundary with the midpoints:
   $$ l_{\text{norm}} = \text{concat}([t_{\text{norm}}[:, :1], m]) $$
   Shape: `(*, N_c)` [S1, unofficial].
5. **Construct Upper Bounds:** Concatenate the midpoints with the last boundary:
   $$ u_{\text{norm}} = \text{concat}([m, t_{\text{norm}}[:, -1:]]) $$
   Shape: `(*, N_c)` [S1, unofficial].
6. **Interpolate to Depth Space:** Map normalized boundaries to actual depth ranges:
   $$ B = \text{near} \times (1.0 - t_{\text{norm}}) + \text{far} \times t_{\text{norm}} $$
   Shape: `(*, N_c + 1)` [S4, unofficial].
7. **Extract Depth Intervals:** Slice the interpolated boundaries:
   $$ l = B[:, :-1], \quad u = B[:, 1:] $$
   Shape: `(*, N_c)` [S4, unofficial].
8. **Sample Within Bins:** Generate random uniform values $r \sim \mathcal{U}(0, 1)$ with shape `(*, N_c)`. Compute samples:
   $$ t = l + (u - l) \times r $$
   If randomization is disabled, use midpoints $0.5 \times (l + u)$ instead [S4, unofficial].
9. **Compute 3D Points:** Transform depth parameters to Cartesian coordinates:
   $$ \text{pts} = \text{ray\_o} + \text{ray\_d} \times t $$
   Shape: `(*, N_c, 3)` [S1, unofficial].
10. **Compute Ray Directions:** Expand ray directions to match sample dimensions:
    $$ \text{dirs} = \text{ray\_d} \text{ expanded to } (*, N_c, 3) $$
    Shape: `(*, N_c, 3)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def batch_stratified_sampling(ray_o, ray_d, near, far, N_c, randomize=True):
    """
    Batch stratified sampling for volume rendering.
    
    Args:
        ray_o: Tensor [num_rays, 3], ray origins.
        ray_d: Tensor [num_rays, 3], ray directions.
        near: Tensor [num_rays], near clipping distances.
        far: Tensor [num_rays], far clipping distances.
        N_c: int, number of depth bins per ray.
        randomize: bool, if True, sample uniformly within strata; if False, use midpoints.
        
    Returns:
        pts: Tensor [num_rays, N_c, 3], sample positions.
        dirs: Tensor [num_rays, N_c, 3], ray directions.
    """
    # Step 1-2: Create normalized boundaries and expand to batch dimensions
    t_norm = torch.linspace(0, 1, N_c + 1, device=near.device)
    t_norm = t_norm.unsqueeze(0).expand(near.shape[0], -1)
    
    # Step 3: Compute midpoints
    mids = 0.5 * (t_norm[:, 1:] + t_norm[:, :-1])
    
    # Step 4-5: Construct lower and upper normalized bounds
    lower_norm = torch.cat([t_norm[:, :1], mids], dim=-1)
    upper_norm = torch.cat([mids, t_norm[:, -1:]], dim=-1)
    
    # Step 6-7: Interpolate to depth space and extract intervals
    bins = near[:, None] * (1.0 - t_norm) + far[:, None] * t_norm
    lower_depth = bins[:, :-1]
    upper_depth = bins[:, 1:]
    
    # Step 8: Sample within bins
    if randomize:
        u = torch.rand_like(lower_depth)
        t_samples = lower_depth + (upper_depth - lower_depth) * u
    else:
        t_samples = 0.5 * (lower_depth + upper_depth)
        
    # Step 9: Compute 3D points
    pts = ray_o[:, None, :] + ray_d[:, None, :] * t_samples[:, :, None]
    
    # Step 10: Compute ray directions
    dirs = ray_d[:, None, :].expand_as(pts)
    
    return pts, dirs
```

**Parameters:**
- `N_c`: Number of depth bins per ray. Typical value: 64 for coarse pass, 128 for fine pass in hierarchical schemes [S1, unofficial].
- `randomize`: Boolean flag enabling jittering within strata. Default value is `true` [S2, unofficial].

**Edge Cases and Pitfalls:**
- If $N_c = 1$, the midpoint logic produces empty arrays; ensure $N_c \ge 2$ for stratified sampling to be meaningful [G].
- Precision issues may arise if `near` and `far` differ by several orders of magnitude; normalization to $[0, 1]$ mitigates this [G].

## Subtopics

### [Jittered Sampling](2870-jittered-sampling.md)
Jittered Sampling generates a regular grid of samples per pixel with independent uniform random offsets within each grid cell to reduce aliasing while maintaining stratification. It enhances supersampling by introducing random offsets to ray origins within the pixel grid, distributing samples more evenly and reducing patterned artifacts compared to uniform grids. Choose this when pixel-level stratification is required rather than depth stratification.

### Adaptive Stratified Sampling
Adaptive Stratified Sampling partitions the unit interval into $c$ strata based on non-zero bins of a predicted distribution, allocating samples unevenly based on predicted probability mass to handle multimodal distributions [S5]. It allocates $\lfloor s/c \rfloor$ samples to each stratum and distributes the remainder $s \mod c$ to bins with maximal predicted probability $\hat{p}_i$ [S5]. It clips the distance $\delta_i$ between adjacent intra-stratum samples to the bin width to prevent outsized contributions from endpoints [S5]. Choose this when the scene has highly variable opacity or density, requiring more samples in complex regions. Typical sample budget $s$ is 17.6 samples per ray at high resolutions (16 for 90% of pixels, 32 for 10%) [S5]. Pitfall: If $s < c$, the method is biased, but implementations ensure $s \ge c$ via regularization [S5].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** In hierarchical NeRF training, using $N_c=64$ coarse and $N_f=128$ fine samples per ray, mixed precision on CUDA is used to accelerate training [S1, unofficial]. Rendering from cached triplanes runs at 4.5 FPS on a single A100 GPU with <15GB VRAM, using 29.6 samples per ray at high resolutions [S5].
- **Strengths:** Reduces aliasing artifacts compared to uniform random sampling. Efficiently parallelizable on GPUs [G].
- **Limitations:** May still exhibit banding artifacts if $N_c$ is too low. Does not adapt to scene complexity without additional mechanisms (e.g., Adaptive Stratified Sampling) [S5].
- **When to Use:** Standard volume rendering where uniform sampling is insufficient but adaptive sampling is too expensive [G].
- **When Not to Use:** When the scene has highly variable density requiring adaptive sampling, or when memory is extremely constrained [G].

## Background
Batch Stratified Sampling is a fundamental technique in volume rendering and Monte Carlo integration, derived from the broader class of stratified sampling methods [G]. It is commonly used in NeRF (Neural Radiance Fields) training and rendering pipelines to ensure uniform coverage of the ray segment between near and far planes [S1, unofficial]. Adaptive variants have been proposed in recent GAN-based rendering methods to handle complex distributions [S5].

## Sources
[S1] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S2] brianrli/pbrt-photon-beams, https://github.com/brianrli/pbrt-photon-beams, fetched 2026-10-27 (unofficial)
[S3] megvii-research/cv-master-ex, https://github.com/megvii-research/cv-master-ex, fetched 2026-10-27 (unofficial)
[S4] InanXR/FLASH, https://github.com/InanXR/FLASH, fetched 2026-10-27 (unofficial)
[S5] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26
