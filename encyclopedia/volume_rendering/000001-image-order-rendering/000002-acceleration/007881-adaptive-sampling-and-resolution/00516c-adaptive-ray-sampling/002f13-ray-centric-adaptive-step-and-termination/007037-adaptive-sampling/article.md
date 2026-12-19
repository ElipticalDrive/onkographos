# Adaptive Sampling

Also called: Adaptive Sampling Rate, Adaptive Sampling Strategy, Adaptive allocation of samples

## Overview
Adaptive sampling is a volume rendering optimization that dynamically adjusts the sampling density along rays to allocate computational resources based on local data significance, providing higher quality in non-homogeneous regions while reducing cost in homogeneous or empty areas [S1, unofficial][S2, unofficial][S10]. Unlike uniform sampling, which treats all regions equally, adaptive sampling varies step sizes or sample counts based on metrics such as opacity, gradient magnitude, or variance [S12, unofficial][S10]. It sets itself apart from its siblings by serving as the foundational strategy for varying sampling rates, upon which specific implementations like sparse grids, error-based stopping, and silhouette-aware discrete rates are built [S1, unofficial][S11][S13].

## How it works
Adaptive sampling modifies the ray marching loop defined in [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) [S3, unofficial]. The core mechanism involves evaluating a metric at or between samples to determine the next step size or whether to terminate or continue sampling [S10][S12, unofficial].

### Inputs and Outputs
*   **Inputs:** Scalar field $V$, transfer function $T(s, \Delta t)$, ray origin $O$, ray direction $D$, volume bounds, and adaptive parameters (min/max step sizes, thresholds) [S10][S12, unofficial].
*   **Outputs:** Final pixel color $C$ and accumulated opacity $A$ [G].

### Data Structures
*   **Ray State:** Current position $t$, accumulated color $C$, accumulated opacity $A$, current step size $\Delta t$ [G].
*   **Metrics:** Local gradient magnitude $|\nabla s|$, local opacity $\alpha$, or variance $\sigma^2$ [S10][S12, unofficial].

### Algorithm Steps
1.  **Initialize:** Set $C = (0,0,0)$, $A = 0$, $t = t_{start}$ [G].
2.  **Sample:** Evaluate scalar value $s = V(O + tD)$ [S10].
3.  **Transfer:** Compute opacity $\alpha$ and color contribution $c$ using $T(s, \Delta t)$ [S10].
4.  **Composite:** Update $C$ and $A$:
    $$ C_{new} = C_{old} + (1 - A_{old}) c $$
    $$ A_{new} = A_{old} + (1 - A_{old}) \alpha $$
    [S10]
5.  **Adapt:** Calculate metric $M$ (e.g., $|\nabla s|$ or accumulated opacity change) [S10][S12, unofficial]. Update $\Delta t$:
    *   If $M$ indicates low detail/opacity (e.g., $|\nabla s| < \epsilon_{grad}$ or $\alpha < \epsilon_{op}$), increase $\Delta t$ (coarsen) [S10].
    *   If $M$ indicates high detail (e.g., $|\nabla s| > \epsilon_{grad}$), decrease $\Delta t$ (refine) [S10].
    *   Bound $\Delta t$ such that $\Delta t_{min} \le \Delta t \le \Delta t_{max}$ [S10][S12, unofficial].
6.  **Terminate:** If $A \ge 1 - \epsilon$ (Early Ray Termination) or $t > t_{exit}$, stop [S10].
7.  **Advance:** $t \leftarrow t + \Delta t$ [G]. Repeat from Step 2.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_sampling(ray_origin, ray_direction, volume, transfer_function, params):
    # Initialization
    t = ray_origin
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    step_size = params.base_step_size
    
    # Compute ray-volume intersection bounds
    def ray_box_intersection(origin, direction, bounds):
        t_min = [(bounds.min[i] - origin[i]) / direction[i] for i in range(3)]
        t_max = [(bounds.max[i] - origin[i]) / direction[i] for i in range(3)]
        t_near = max(min(t_min), 0.0)
        t_far = min(max(t_max))
        if t_near > t_far:
            return None, None
        return t_near, t_far

    t_min, t_max = ray_box_intersection(ray_origin, ray_direction, volume.bounds)
    if t_min is None:
        return accumulated_color
    
    while t < t_max and accumulated_opacity < 1.0 - params.epsilon_ert:
        # 1. Sample
        scalar_value = volume.sample(t)
        
        # 2. Transfer
        alpha, color_contrib = transfer_function(scalar_value, step_size)
        
        # 3. Composite
        weight = (1.0 - accumulated_opacity) * alpha
        accumulated_color = [accumulated_color[i] + weight * color_contrib[i] for i in range(3)]
        accumulated_opacity += weight
        
        # 4. Adapt Step Size
        grad_mag = volume.compute_gradient_magnitude(t)
        
        if grad_mag > params.gradient_threshold:
            step_size = max(params.min_step_size, step_size * params.refine_factor)
        else:
            step_size = min(params.max_step_size, step_size * params.coarsen_factor)
            
        # 5. Advance
        t += step_size
        
    return accumulated_color
```

### Parameters
*   **Base Step Size ($\Delta t_0$):** Initial sampling interval, often related to voxel size [S11].
*   **Min/Max Step Size ($\Delta t_{min}, \Delta t_{max}$):** Bounds to prevent aliasing or excessive skipping [S10].
*   **Gradient Threshold:** Value distinguishing high-detail from low-detail regions [S10][S12, unofficial].
*   **Epsilon ($\epsilon$):** Threshold for Early Ray Termination, typically $0.01$ to $0.05$ [S10].

### Edge Cases and Pitfalls
*   **Brightness Consistency:** Variable step sizes change the integration interval, requiring transfer functions or pre-integration tables to maintain brightness consistency [G].
*   **GPU Divergence:** Fully continuous adaptive step sizes cause thread divergence in SIMD architectures. Mitigation strategies include using discrete step sizes (e.g., two rates) [S11] or varying the sampling rate on a per-macrocell basis [S15].
*   **Missed Intersections:** Large steps may skip thin structures. Guaranteed intersections for thin sheets require bounding the gradient length $L$, with step size $h = |f - \rho|/L$ [S11].

## Subtopics

### [Adaptive Sampling (Sparse Grid)](1656-adaptive-sampling-sparse-grid.md)
Adaptive Sampling (Sparse Grid) exploits coherence by casting a sparse grid of rays and adaptively increasing rays in high-complexity regions. It sets itself apart by iteratively refining images rather than modifying voxel data structures, and is chosen when projection coherence can be exploited.

### [Adaptive Sampling with Relative Standard Error](4545-adaptive-sampling-with-relative-standard-error.md)
This strategy tracks per-pixel luminance squares to estimate relative standard error, stopping converged pixels and skipping noisy neighborhoods. It differs by using statistical error metrics rather than geometric proximity to determine sampling rates, and is chosen for image-order convergence control.

### [Adaptive Sampling in Volume Rendering](5700-adaptive-sampling-in-volume-rendering.md)
This technique enumerates non-empty leaves in front-to-back order and chooses step sizes matching local voxel density. It sets itself apart by explicitly tying step sizes to octree levels and using 2D transfer functions indexed by these levels, and is chosen for hierarchical data structures.

### [Bricked Multi-Resolution Single-Pass Ray-Casting](13222-bricked-multi-resolution-single-pass-ray-casting.md)
This GPU-based technique combines hierarchical bricking with adaptive sampling to render large-scale multi-resolution volumes. It sets itself apart by executing a single-pass fragment program with adaptive object-space and image-space sampling, and is chosen for large datasets requiring memory management.

### Adaptive Sampling for Silhouettes
Uses two discrete sampling rates (base $r_0$ and max $r_1 = n r_0$) to improve intersection detection near silhouettes without diverging parallel execution pipelines [S11]. Intersection is detected when sample value $f < \rho$ (isosurface) [S11]. To guarantee intersection for thin sheets, the gradient length $L$ must be bounded, with step size $h = |f - \rho|/L$ [S11]. The rate switches from $r_0$ to $r_1$ when $|f - \rho| < \delta$ [S11]. Typical values: $n=8$, $\delta$ depends on data type (constant for distance fields, data-dependent for CT) [S11].

### Adaptive Sampling with Opacity Correction
Adapts sampling frequency to the finest level cell size while keeping total samples tractable, specifically tailored for AMR (Adaptive Mesh Refinement) data to avoid under/over-sampling issues common in generic adaptive samplers [S23].

### Adaptive Slicing with Slant Limiting
Adjusts sampling rate close to voxel size to improve rendering time [S24]. Handles grazing view angles by limiting slant $k$ to $k_M = 2h$ to prevent infinity [S24].

## Operating characteristics
*   **Time Complexity:** Can achieve logarithmic time complexity for low-opacity uniform fog or hit-and-stop high-opacity cases [S3, unofficial]. Generally reduces ray traversal time by up to 70% in adaptive depth sampling scenarios [S12, unofficial].
*   **Memory Complexity:** Similar to uniform sampling, but may require additional storage for metrics (gradients, variance) if computed on-the-fly or precomputed [S15].
*   **Performance:** Achieves speed-ups of 2.6-2.8 compared to full density sampling [S6, unofficial]. On the Asian Dragon dataset (512x256x256), adaptive sampling with bricking achieves 80-85% of the performance of rendering without bricking and without adaptive sampling [S11].
*   **Strengths:** Significant performance gains in datasets with large empty or homogeneous regions [S7, S12, unofficial]. Preserves visual quality in high-detail areas [S10].
*   **Limitations:** Poor thread coherence on GPUs if fully adaptive [S15]. Requires careful tuning of thresholds and bounds to avoid artifacts [S10, S11].

## Background
Adaptive sampling was introduced by Hanrahan et al. in 1992 [S2, unofficial]. It has since become a standard technique in volume ray casting to optimize computational efficiency [S10]. It is applied in medical imaging (CT scans), scientific visualization, and real-time rendering of clouds and atmospheres [S10][S16, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering Volume Rendering. Lecture 21. Acknowledgements. These slides are collected from many sources. A particularly valuable source is the IEEE Visualization conference tutorials. Sources fr, https://www.slideserve.com/hayes-levine/volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-25 (unofficial)
[S3] Any fast voxel rendering algorithms? - GameDev.net, https://gamedev.net/forums/topic/597410-any-fast-voxel-rendering-algorithms/4785388/, fetched 2026-10-26 (unofficial)
[S5] GPU-based Compressive Volume Rendering, https://doi.org/10.11575/prism/5366, fetched 2026-10-26 (unofficial)
[S6] GPU-Based Volume Ray-Casting with Advanced Illumination, https://doi.org/10.2312/egt.20091069, fetched 2026-10-26 (unofficial)
[S7] Volume Raycasting mit OpenCL, https://arxiv.org/abs/1609.01317v1, fetched 2026-10-26 (unofficial)
[S10] Volume ray casting — Grokipedia, https://grokipedia.com/page/Volume_ray_casting, fetched 2026-10-26
[S11] PDF Real-Time Ray-Casting and Advanced Shading of Discrete Isosurfaces, https://cgl.ethz.ch/people/archive/siggc/publications/eg05.pdf, fetched 2026-10-26
[S12] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S13] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26
[S15] Volume Ray Casting with Peak Finding and Differential ..., https://www.sci.utah.edu/~knolla/avrc.pdf, fetched 2026-10-27
[S16] erickTornero/realtime-volumetric-cloudscapes, https://github.com/erickTornero/realtime-volumetric-cloudscapes, fetched 2026-10-27 (unofficial)
[S17] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S23] PDF Ray Tracing Structured AMR Data Using ExaBricks, https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf, fetched 2026-10-30
[S24] Rendering Forest Scenes in Real-Time, https://doi.org/10.2312/egwr/egsr04/093-102, fetched 2026-10-26
