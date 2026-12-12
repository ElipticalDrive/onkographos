# Stochastic Jittering

Also called: Jittered Ray Sampling, Ray Jittering, Stochastic Sample Jittering

## Overview
Stochastic jittering is a sampling technique in direct volume ray casting that offsets sample positions along a ray to break up quantization errors caused by constant step sizes [S1, unofficial][S7, unofficial]. It solves the "banding" or "wood-grain" artifacts that arise when equidistant sampling aligns regularly with volume structures or slice boundaries [S1, unofficial][S6][S11, unofficial]. Unlike [Uniform Ray Sampling](1261-uniform-ray-sampling.md) which uses fixed intervals, or [Slab-based Ray Sampling](2853-slab-based-ray-sampling.md) which adapts to data density, stochastic jittering introduces controlled noise to transform visible discrete bands into less noticeable high-frequency noise [S2, unofficial][S7, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, base step size $\Delta x_0$, and a jitter texture (or random number generator).
- Output: A sequence of sample positions $\mathbf{s}_n$ along the ray that are perturbed from their equidistant locations.

**Data Structures:**
- **Jitter Texture:** A 2D texture storing pre-computed noise values.
  - Dimensions: $N \times N$ (e.g., $64 \times 64$) [S6].
  - Format: Single channel (e.g., Red) containing values in $[0, 1]$ [S5, unofficial].
  - Filtering: `GL_NEAREST` (or equivalent) to preserve sharp noise patterns without interpolation [S4, unofficial].
  - Wrapping: `GL_REPEAT` to allow seamless tiling [S4, unofficial].
  - Source: Blue noise textures are preferred as they are intrinsically tileable and easier to blur out than white noise [S8, unofficial].

**Parameters:**
- **MaxNoiseFactor ($f_{max}$):** Controls the maximum magnitude of the jitter offset. Typical value: $0.75$ [S6].
- **JitterTexSize ($N$):** Dimensions of the jitter lookup texture. Typical value: $64$ [S6].
- **Step Size ($\Delta x_0$):** The base distance between samples in the absence of jitter [S5, unofficial].

**Numbered Steps:**
1. **Initialize Ray:** Determine the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ for the current pixel.
2. **Iterate Samples:** For each sample index $n = 0, 1, \dots, N_{steps}$:
   a. **Compute Base Position:** Calculate the equidistant position along the ray:
      $$ t_n = t_{start} + n \cdot \Delta x_0 $$
      where $t_{start}$ is the entry point into the volume [S7, unofficial].
   b. **Fetch Jitter Value:**
      - If using a texture: Compute texture coordinates based on pixel coordinates $(u, v)$. Fetch the value $j \in [0, 1]$ from the jitter texture [S5, unofficial].
      - If using random generation: Generate a uniform random number $j \in [0, 1]$ [S7, unofficial].
   c. **Apply Offset:** Perturb the step index by the jitter value scaled by `MaxNoiseFactor`:
      $$ t'_n = t_{start} + (n + j \cdot f_{max}) \cdot \Delta x_0 $$
      This ensures the sample falls within the segment boundaries, offset from the center [S1, unofficial][S7, unofficial].
   d. **Sample Volume:** Evaluate the volume data at position $\mathbf{s}_n = \mathbf{o} + t'_n \mathbf{d}$ [S7, unofficial].
   e. **Opacity Correction (Optional but Recommended):** If the effective sampling distance changes significantly due to jitter, correct the opacity $\alpha$ of the sample to maintain energy conservation [S11, unofficial].
      $$ \alpha_{corrected} = 1 - (1 - \alpha_{equidistant})^{\frac{\Delta x}{\Delta x_0}} $$
      where $\alpha_{equidistant}$ is the opacity calculated under the original equidistant sampling distance $\Delta x_0$, and $\Delta x$ is the new effective sampling distance [S11, unofficial].
3. **Composite:** Accumulate color and opacity using front-to-back or back-to-front compositing [S11, unofficial].

**Pseudocode:**
```python
def stochastic_jittered_ray_cast(ray_origin, ray_direction, volume_data, step_size, max_noise_factor, jitter_texture, pixel_coords):
    """
    Casts a ray through a volume using stochastic jittering.
    
    Args:
        ray_origin: vec3, origin of the ray.
        ray_direction: vec3, normalized direction of the ray.
        volume_data: function, samples the volume at a 3D position.
        step_size: float, base distance between samples (Delta x_0).
        max_noise_factor: float, maximum jitter magnitude (f_max).
        jitter_texture: function, samples the 2D jitter texture at (u, v).
        pixel_coords: vec2, normalized pixel coordinates for jitter texture lookup.
        
    Returns:
        color: vec3, accumulated color.
        opacity: float, accumulated opacity.
    """
    t = ray_origin
    accumulated_color = vec3(0.0)
    accumulated_opacity = 0.0
    transmission = 1.0
    
    # Determine entry and exit points (simplified)
    t_start = get_entry_point(ray_origin, ray_direction, volume_bounds)
    t_end = get_exit_point(ray_origin, ray_direction, volume_bounds)
    
    if t_start is None or t_end is None:
        return vec3(0.0), 0.0

    num_steps = int((t_end - t_start) / step_size)
    
    for n in range(num_steps):
        # 1. Fetch jitter value
        # Using texture lookup as per [S5, unofficial][S4, unofficial]
        jitter_val = jitter_texture(pixel_coords)
        
        # 2. Compute perturbed step position
        # Formula: t = t_start + step_size * (n + rand())
        # Scaled by max_noise_factor as per [S6]
        t_current = t_start + step_size * (n + jitter_val * max_noise_factor)
        
        # 3. Sample position in 3D space
        sample_pos = ray_origin + t_current * ray_direction
        
        # 4. Sample volume data
        # Returns color (c) and opacity (alpha) at sample_pos
        c, alpha_raw = volume_data(sample_pos)
        
        # 5. Opacity Correction (if implemented)
        # As per [S11, unofficial], correct alpha based on effective step size
        # Note: In standard jittering, the step size is effectively constant 
        # but the sample is offset. If the jitter implies a variable integration 
        # length, correction is needed. For simple offset jitter, 
        # alpha_raw is often used directly if the transfer function 
        # accounts for the density. However, [S11, unofficial] suggests 
        # correcting for the new sampling distance Delta x.
        # Assuming Delta x is approximately step_size for small jitter:
        # alpha_corrected = 1 - (1 - alpha_raw)^(step_size / step_size) = alpha_raw
        # If jitter significantly alters the integration path length per sample,
        # apply correction. Here we assume standard application where 
        # jitter breaks regularity but step size remains the primary discretization unit.
        alpha = alpha_raw 
        
        # 6. Composite
        # Front-to-back compositing
        alpha_weighted = alpha * transmission
        accumulated_color += c * alpha_weighted
        accumulated_opacity += alpha_weighted
        transmission *= (1.0 - alpha)
        
        # Break if fully opaque
        if transmission < 0.001:
            break
            
    return accumulated_color, accumulated_opacity
```

**Edge Cases and Pitfalls:**
- **Noise vs. Banding:** Stochastic jittering replaces visible banding artifacts with high-frequency noise [S1, unofficial][S7, unofficial]. This noise may require further reduction techniques such as temporal accumulation or quasi-Monte Carlo methods [S1, unofficial][S7, unofficial].
- **Isosurface Errors:** Without refinement, isosurface rendering errors are inevitable if sample distance is not reduced; jittering makes these artifacts less visible but does not eliminate them [S6].
- **High Sampling Rates:** The benefit of ray jittering vanishes with higher sampling rates [S3, unofficial]. It is most effective at low sampling rates (e.g., 0.25, 0.5) where it increases the range of intensity samples taken into account [S3, unofficial].
- **Opacity Correction:** Using uncorrected opacity with jittered samples can lead to incorrect compositing results if the effective path length per sample changes significantly [S11, unofficial].

## Subtopics

### [Slice Artifact Reduction](1628-slice-artifact-reduction.md)
Slice Artifact Reduction mitigates "wood grain" or staircase artifacts by perturbing the ray origin along the view direction. It sets itself apart from [Ray Direction Jitter](14475-ray-direction-jitter.md) by perturbing the origin rather than the angle, and from [Temporal Filtering and Jittering](2762-temporal-filtering-and-jittering.md) by relying on spatial jittering.

### [Temporal Filtering and Jittering](2762-temporal-filtering-and-jittering.md)
This technique smooths noise and improves perceived volume resolution by combining sub-voxel depth jittering with temporal reprojection. It distinguishes itself from static spatial filters by leveraging camera motion vectors to blend frames.

### [Random Jitter with Reprojection](2782-random-jitter-with-reprojection.md)
A method to reduce banding artifacts by introducing stochastic jitter during ray marching and reducing noise via temporal accumulation. It leverages temporal coherence by projecting a pseudo-hit position from the current frame into the previous frame's screen space.

### [Ray Casting with Jittered Sampling](4151-ray-casting-with-jittered-sampling.md)
A direct volume rendering technique that perturbs sample positions with a pre-computed jitter texture to break up regular grid patterns. Unlike stochastic methods using runtime random numbers, it uses deterministic offsets stored in a 2D texture [G].

### [Ray Direction Jitter](14475-ray-direction-jitter.md)
Improves the generalizability of learned rendering models by applying sub-pixel noise to ray directions, preventing overfitting to specific training viewing directions.

### Low-Resolution Stochastic Sampling
An extension where sampling occurs at a lower resolution to reduce texture bandwidth requirements, combined with varying the sample pattern with stochastic sampling to reduce regular pattern artifacts [S9, book].

### Variable Sample Distance / Random Offset
A strategy to break the stripe pattern of onion ring artifacts by varying sample locations of rays in adjacent pixels, either by using variable sample distances or a random offset at the beginning of each ray [S10, unofficial].

### Stochastic Jittering with Opacity Correction
A technique to reduce "wood-grain artifacts" by jittering sample positions and correcting the opacity of discretely sampled points to account for the new sampling distance $\Delta x$ using the formula $\alpha_{corrected} = 1 - (1 - \alpha_{equidistant})^{\Delta x / \Delta x_0}$ [S11, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ per ray, where $N$ is the number of samples. The jitter lookup adds a constant time overhead per sample [S4, unofficial].
- **Memory Complexity:** $O(N^2)$ for the jitter texture, where $N$ is the texture dimension (e.g., $64 \times 64$) [S6].
- **Performance:** Provides a slight improvement for low sampling rates (0.25, 0.5) but the benefit vanishes with higher sampling rates [S3, unofficial].
- **Strengths:** Effectively reduces visible banding and wood-grain artifacts in undersampled volumes [S1, unofficial][S8, unofficial].
- **Limitations:** Introduces noise that may require temporal accumulation or additional filtering to reduce [S1, unofficial][S7, unofficial]. Not effective at high sampling rates [S3, unofficial].
- **When to Use:** When rendering volumes with low sample counts or when banding artifacts are prominent due to equidistant sampling [S1, unofficial][S8, unofficial].
- **When Not to Use:** When high sampling rates are feasible, as the benefit is negligible [S3, unofficial].

## Background
Stochastic jittering in volume rendering originated as a method to mitigate quantization errors from regular sampling patterns. It is implemented in libraries such as VTK (Visualization Toolkit) under the nomenclature "Noise" [S6]. The technique is widely used in real-time volume rendering to improve visual quality at low sample counts [S8, unofficial]. Pre-computed blue noise textures are commonly used for this purpose [S8, unofficial].

## Sources
[S1] "Volume Rendering for Developers" Group Read Part 1 [2023-03-30], https://www.youtube.com/watch?v=mZzMVD4LQvk, fetched 2026-10-26 (unofficial)
[S2] Volume rendering: progressive multiscale loading, sorted compositing, lighting and more from a histotomography fork (2.8 TB volume @ 16bits) - what, if anything, would be worth upstreaming?, https://github.com/google/neuroglancer/issues/1134, fetched 2026-10-26 (unofficial)
[S3] Deep Direct Volume Rendering: Learning Visual Feature Mappings From Exemplary Images, https://doi.org/10.48550/arxiv.2106.05429, fetched 2026-10-26 (unofficial)
[S4] jose-villegas/VolumeRendering, https://github.com/jose-villegas/VolumeRendering, fetched 2026-10-27 (unofficial)
[S5] apecoraro/VoxVizThesis, https://github.com/apecoraro/VoxVizThesis, fetched 2026-10-27 (unofficial)
[S6] Adding Refined Isosurface Rendering and Shadow Mapping to vtkGPUVolumeRayCastMapper, https://insight-journal.org/pdfs/880.pdf, fetched 2026-10-27
[S7] Ray Marching: Getting it Right!, https://www.scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers//ray-marching-get-it-right.html, fetched 2026-10-28 (unofficial)
[S8] Efficient volumetric clouds - Resources - three.js forum, https://discourse.threejs.org/t/efficient-volumetric-clouds/66067, fetched 2026-10-29 (unofficial)
[S9] Volumetric Light Scattering as a Post-Process, https://developer.nvidia.com/gpugems/gpugems3/part-ii-light-and-shadows/chapter-13-volumetric-light-scattering-post-process, fetched 2026-10-27 (book)
[S10] Common Artifacts in Volume Rendering, https://doi.org/10.48550/arxiv.2109.13704, fetched 2026-10-26 (unofficial)
[S11] Volume Rendering of Human Hand Anatomy, https://arxiv.org/abs/2411.18630v1, fetched 2026-10-26 (unofficial)
