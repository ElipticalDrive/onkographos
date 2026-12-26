# Uniform Ray Sampling

Also called: Fixed-step Ray Sampling, Regular Sampling, Uniform Distance Sampling, Uniform Point Sampling, Uniform Point Sampling along Rays, Uniform Sampling

## Overview
Uniform Ray Sampling generates a fixed number of sample points at equal intervals along a camera ray between a near and far depth bound to discretize the volume for rendering [S1, S6, S8, S10, unofficial]. It serves as the baseline sampling strategy when no transmittance estimator is available, assuming every point along the ray contributes equally to the final rendering [S3]. It is distinguished from its siblings by its deterministic, fixed-step nature, which guarantees even spacing but offers the lowest efficiency compared to spatial skipping or PDF-based methods [S3].

## How it works
**Inputs:**
*   Ray origins $\mathbf{o} \in \mathbb{R}^3$ with shape `[num_rays, 3]` [S18, unofficial].
*   Ray directions $\mathbf{d} \in \mathbb{R}^3$ with shape `[num_rays, 3]`, typically unit-norm [S18, unofficial].
*   Near depth $t_n$ (or `min_depth`) [S7][S9, unofficial].
*   Far depth $t_f$ (or `max_depth`) [S7][S9, unofficial].
*   Number of samples $N_s$ (or `n_pts_per_ray`) [S8, S9, unofficial].
*   Optional: `perturb` flag or noise tensor for stratification [S14, S19, unofficial].

**Outputs:**
*   Sample points $\mathbf{x}$ with shape `[num_rays, num_samples, 3]` [S18, unofficial].
*   Sample lengths/deltas $\Delta t$ with shape `[num_rays, num_samples, 1]` [S8, S16, unofficial].

**Data Structures:**
*   `ray_bundle`: A container holding origins, directions, and the resulting `sample_points` and `sample_lengths` tensors [S7][S8, unofficial].
*   `t_vals`: A 1D tensor of linearly spaced values in $[0, 1]$ or $[t_n, t_f]$ [S11, S14, unofficial].

**Steps:**
1.  **Generate Depth Parameters:** Create $N_s$ evenly spaced values $t_i$ between $t_n$ and $t_f$.
    $$ t_i = t_n + i \cdot \frac{t_f - t_n}{N_s}, \quad i = 0, \dots, N_s-1 \quad [S12] $$
    Alternatively, using normalized parameters $u_i \in [0, 1]$:
    $$ t_i = t_n + (t_f - t_n) u_i \quad [S3] $$
    If stratified sampling is enabled, $u_i$ is perturbed by uniform noise within the interval width $\frac{t_f - t_n}{N_s}$ to break symmetry [S14, S19, unofficial].
2.  **Compute 3D Coordinates:** For each ray $j$, compute the 3D position $\mathbf{x}_{j,i}$ by scaling the ray direction by the depth parameter and adding the origin:
    $$ \mathbf{x}_{j,i} = \mathbf{o}_j + t_i \mathbf{d}_j \quad [S12][S18, unofficial] $$
    In batched operations, this is performed via broadcasting: `sample_points = origins.unsqueeze(1) + directions.unsqueeze(1) * z_vals.unsqueeze(0).unsqueeze(-1)` [S19, unofficial].
3.  **Compute Segment Lengths:** Calculate the distance between consecutive samples for transmittance integration. For uniform sampling, the delta $\Delta t_i$ is constant (except potentially at boundaries):
    $$ \Delta t_i = t_{i+1} - t_i = \frac{t_f - t_n}{N_s} \quad [S16, unofficial] $$
    If noise is added, deltas are computed as the difference between consecutive noisy depths [S16, unofficial]. The final delta is padded with a large value (e.g., $10^{10}$) to prevent division by zero during transmittance calculation [S16, unofficial]. Additionally, a small value ($10^{-10}$) is added to the exponent in the alpha formula to prevent numerical instability [S16, unofficial].
4.  **Store Results:** Pack $\mathbf{x}$ and $\Delta t$ into the output structure (e.g., `ray_bundle`) [S7][S8, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def uniform_ray_sampling(ray_origins, ray_directions, near, far, num_samples, perturb=0.0):
    """
    Generate uniform samples along rays.
    
    Args:
        ray_origins: Tensor of shape (num_rays, 3)
        ray_directions: Tensor of shape (num_rays, 3), unit-norm
        near: Float, near plane distance
        far: Float, far plane distance
        num_samples: Int, number of samples per ray
        perturb: Float, magnitude of random noise for stratification
        
    Returns:
        sample_points: Tensor of shape (num_rays, num_samples, 3)
        sample_lengths: Tensor of shape (num_rays, num_samples, 1)
    """
    # Step 1: Generate linearly spaced t-values in [0, 1]
    t_vals = torch.linspace(0.0, 1.0, num_samples, device=ray_origins.device)
    # Map to depth range [near, far]
    z_vals = near * (1.0 - t_vals) + far * t_vals
    
    # Step 2: Optional Stratification/Perturbation
    if perturb > 0.0:
        z_vals_mid = 0.5 * (z_vals[:-1] + z_vals[1:])
        upper = torch.cat([z_vals_mid, z_vals[-1:]], dim=-1)
        lower = torch.cat([z_vals[:1], z_vals_mid], dim=-1)
        rand_noise = perturb * torch.rand(z_vals.shape, device=ray_origins.device)
        z_vals = lower + (upper - lower) * rand_noise
        
    # Step 3: Compute 3D coordinates
    sample_points = ray_origins.unsqueeze(1) + ray_directions.unsqueeze(1) * z_vals.unsqueeze(0).unsqueeze(-1)
    
    # Step 4: Compute sample lengths (deltas)
    deltas = z_vals[1:] - z_vals[:-1]
    # Pad with a large value for the last sample to prevent division by zero in transmittance
    sample_lengths = torch.cat([deltas, torch.full((1,), 1e10, device=ray_origins.device)], dim=0)
    
    # Expand to batch dimension
    sample_lengths = sample_lengths.unsqueeze(0).unsqueeze(0).expand(ray_origins.shape[0], -1, 1)
    return sample_points, sample_lengths
```

**Parameters:**
*   `num_samples` ($N_s$): Typically 64 for coarse NeRF rendering [S19, S20, unofficial].
*   `near`, `far`: Defined by the scene's bounding box or camera clipping planes [S19, unofficial].
*   `perturb`: Randomization factor. 0 for deterministic, >0 for stratified [S19, unofficial].

**Edge Cases:**
*   **Large Step Size:** If the step size $\Delta t$ is too large relative to the grid resolution, features are missed, causing banding artifacts [S17, book]. Mitigation involves adding a small random offset to the ray origin [S17, book].
*   **Zero Ray Direction:** If ray directions are zero (degenerate), they should be replaced with a small epsilon (e.g., $10^{-6}$) to avoid division by zero or NaNs [S19, unofficial].

## Subtopics

### [Evenly Spaced Sampling with Preprocessed Rays and Depth Indicators](2335-evenly-spaced-sampling-with-preprocessed-rays-and-depth-indi.md)
This method ensures even spacing along rays within a voxel cell by using preprocessed ray data and a 4-bit depth-sampling indicator stored in the pixel opacity. It solves the problem of efficiently computing sampling coordinates for trilinear interpolation and evaluating the Riemann sum in front-to-back order. It differs from [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by relying on a shared set of preprocessed rays and a stateful depth indicator to maintain sampling continuity across cells.

### [Uniform NDC Point Sampling](2395-uniform-ndc-point-sampling.md)
Uniform NDC Point Sampling generates a fixed number of points uniformly distributed along each ray in Normalized Device Coordinates (NDC) space, mapping the ray parameter $t$ from $0$ to $1$. Unlike standard uniform sampling which depends on scene bounding boxes or depth ranges, this method assumes a canonical camera frame, making it suitable for neural rendering pipelines that require consistent positional encoding inputs regardless of scene scale. It sets itself apart from [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by decoupling sample density from physical depth, and from [Non-linear (Logarithmic) Sampling](5814-non-linear-logarithmic-sampling.md) by providing a linear sampling curve in NDC space that corresponds to a $1/x$ disparity distribution in original space.

### [Local Sampling](5532-local-sampling.md)
Local Sampling is a ray sampling strategy that concentrates evaluation points around a known surface representation (e.g., a depth texture) to minimize empty-space evaluations in volume rendering. It distinguishes itself from sibling methods like [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by leveraging geometric priors to achieve high quality with significantly fewer samples, though it relies on the availability of ground truth depth during training.

### [Non-linear (Logarithmic) Sampling](5814-non-linear-logarithmic-sampling.md)
Non-linear (Logarithmic) Sampling is a sample placement strategy that distributes points along a view ray using a logarithmic function to concentrate density near the camera while maintaining coverage over large depth ranges. It addresses the limitation of uniform sampling in large scenes, where linear spacing causes excessive evaluations in the distance or insufficient resolution near the viewer.

### [Pixel-guided ray sampling](7551-pixel-guided-ray-sampling.md)
Pixel-guided ray sampling is a non-uniform sampling strategy that calculates a prior probability distribution based on the color variation (standard deviation) within pixel neighborhoods to identify high-information regions and sample rays accordingly. It addresses the inefficiency of uniform sampling by targeting areas with high color variance, assuming they contain richer texture or density details.

### [Context-based Probability Ray Sampling](7561-context-based-probability-ray-sampling.md)
Context-based Probability Ray Sampling is a non-uniform ray sampling strategy that allocates more rays to image regions with high visual complexity (edges, texture) and fewer rays to trivial regions (uniform backgrounds). It differs from [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by sampling more rays in areas with large probability (complex shapes/colors) and fewer rays in trivial areas (white background, walls, floors) rather than uniformly.

### [Stratified Sampling](17389-stratified-sampling.md)
Stratified Sampling approximates the continuous volume rendering integral by dividing the ray segment $[t_n, t_f]$ into $N$ equal parts and drawing one uniform random sample within each part, rather than sampling uniformly across the entire interval. This approach reduces variance in volume rendering integration compared to pure uniform sampling. It differs from its sibling [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by guaranteeing exactly one sample per sub-interval, yielding a more robust volume integral estimate [G].

### Forward Sampling Inside Surface
Samples points forward along the ray from the surface to get SDF values inside the object, used when latent space is not pretrained [S4, unofficial]. It asserts `num_forward_sampling > 0`, computes grid offsets, and queries the SDF decoder at `valid_zdepth + grid` points [S4, unofficial].

### Camera Ray Sampling for Translucent Materials
When a camera ray reaches translucent material, this method samples the ray with a small number of samples (as low as one) [S21]. It computes $k_{max}$ sample points $P_k$ at depths $d_k$ using the formula:
$$ d_k = -\frac{1}{\sigma_t} \log \left( 1 - \frac{|k(1 - e^{-\sigma_t d_{\max}})|}{k_{\max}} \right) $$
where $\sigma_t$ is the extinction coefficient [S21]. This ensures exactly $k_{max}$ samples are placed, preventing undersampling of small objects [S21].

### Uniform Ray and Point Sampling Strategy
Selects $N_\theta$ azimuthal and $N_\phi$ elevational directions to uniformly cover the sphere, then evenly places $N_r$ points between near and far bounds for each direction, querying the network at $N_\theta \times N_\phi \times N_r$ points [S22].

## Operating characteristics
**Time Complexity:** $O(N \cdot N_s)$, where $N$ is the number of rays and $N_s$ is the number of samples per ray [S17, book]. The cost is linear with respect to the number of samples.

**Memory Complexity:** $O(N \cdot N_s \cdot 3)$ for storing sample points [S18, unofficial].

**Performance:**
*   On an RTX PRO 6000 Blackwell, sampling 1M rays on the dragon dataset (fp32, cone=0) takes ~2.79ms [S2, unofficial].
*   On the wdas_cloud dataset (2.6 GB fog), it takes ~16.39ms for 1M rays [S2, unofficial].
*   Step size significantly impacts performance: a 0.1 step size takes nearly 10 times as long as a 1.0 step size, which takes twice as long as a 2.0 step size (for 1-unit grid spacing) [S17, book].

**Strengths:**
*   Simplest to implement [S3].
*   Guaranteed even spacing, which is accurate for regular grids [S1, unofficial].
*   Deterministic (unless perturbed) [S15, unofficial].

**Limitations:**
*   Lowest efficiency in most cases compared to spatial skipping or PDF-based methods because it samples empty space uniformly [S3].
*   High computational cost due to the maximum number of interpolations required per sample point (7 interpolations in 3D) [S1, unofficial].
*   Susceptible to aliasing artifacts (banding) if the step size is too large or fixed without perturbation [S17, book].

**When to Use:**
*   As a baseline for comparison [S3].
*   When no transmittance estimator is available [S3].
*   In coarse stages of NeRF training where speed is prioritized over accuracy [S3].

**When Not to Use:**
*   In large, sparse scenes where spatial skipping is more efficient [S3].
*   When high-frequency details require adaptive sampling [S1, unofficial].

## Background
Uniform Ray Sampling is the foundational sampling technique for direct volume rendering and neural radiance fields (NeRF). It was used as the default raymarching strategy in the original NeRF paper [S12][S19, unofficial]. The method assumes a constant probability density function (PDF) along the ray, leading to a linearly decaying transmittance $T(t) = 1 - \frac{t - t_n}{t_f - t_n}$ [S3]. It is widely used in academic implementations and libraries such as NerfAcc [S3] and various PyTorch3D-based NeRF tutorials [S6, unofficial][S7][S8, S9, S10, unofficial].

## Sources
[S1] Approaches to Ray Traversal for Direct Volume Rendering: Student Q&A and Exam Preparation, https://www.youtube.com/watch?v=Gwh395J4MeM, fetched 2026-10-25 (unofficial)
[S2] `ray_implicit_intersection` improvements, https://github.com/openvdb/fvdb-core/pull/663, fetched 2026-10-25 (unofficial)
[S3] NerfAcc: Efficient Sampling Accelerates NeRFs, https://doi.org/10.1109/iccv51070.2023.01699, fetched 2026-10-26
[S4] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S5] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S6] omkarchittar/Neural_Radiance_Fields, https://github.com/omkarchittar/Neural_Radiance_Fields, fetched 2026-10-26 (unofficial)
[S7] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S8] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S9] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S10] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
[S11] albertgassol1/vf-nerf, https://github.com/albertgassol1/vf-nerf, fetched 2026-10-26 (unofficial)
[S12] DONeRF: Towards Real‐Time Rendering of Compact Neural Radiance Fields using Depth Oracle Networks, https://doi.org/10.1111/cgf.14340, fetched 2026-10-26
[S13] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S14] suvadityamuk/NeRF-Experiments, https://github.com/suvadityamuk/NeRF-Experiments, fetched 2026-10-27 (unofficial)
[S15] facebookresearch/NSVF, https://github.com/facebookresearch/NSVF, fetched 2026-10-27 (unofficial)
[S16] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
[S17] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S18] 7.6. Neural Radiance Fields for Drones, https://www.roboticsbook.org/S76_drone_learning.html, fetched 2026-10-29 (unofficial)
[S19] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S20] Neural Human Performer: Learning Generalizable Radiance Fields for Human Performance Rendering, https://doi.org/10.48550/arxiv.2109.07448, fetched 2026-10-30 (unofficial)
[S21] Point-Based Rendering for Homogeneous Participating Media with Refractive Boundaries, https://doi.org/10.1109/TVCG.2017.2768525, fetched 2026-10-26
[S22] Acoustic Volume Rendering for Neural Impulse Response Fields, https://doi.org/10.52202/079017-1417, fetched 2026-10-26
