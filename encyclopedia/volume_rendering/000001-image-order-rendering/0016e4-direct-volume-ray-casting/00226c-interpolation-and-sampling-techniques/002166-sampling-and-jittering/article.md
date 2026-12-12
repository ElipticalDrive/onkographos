# Sampling and Jittering

Also called: Jittered Ray Casting, Jittered Sampling Volume Rendering, Volume Ray Casting with Jittered Sampling and Front-to-Back Blending

## Overview
Sampling and Jittering is a direct volume ray casting technique that casts rays from the camera through the volume, samples voxel data with jittered step offsets to reduce banding, and composites the result using front-to-back alpha blending [S1, unofficial]. It solves the "banding" or "wood-grain" artifacts that arise when equidistant sampling aligns regularly with volume structures or slice boundaries [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position ($\mathbf{o}$), ray direction ($\mathbf{d}$), volume bounding box ($\mathbf{V}_{min}, \mathbf{V}_{max}$), voxel texture sampler ($V_{tex}$), jitter texture sampler ($J_{tex}$), maximum samples ($N_{max}$), step size ($\Delta t$), and lighting parameters [S1, unofficial].
*   **Outputs:** Final fragment color ($C_{frag}$) and opacity ($\alpha_{frag}$) [S1, unofficial].

**Data Structures:**
*   **Jitter Texture:** A 2D texture of size $J_{size} \times J_{size}$ [S1, unofficial]. Each texel stores a single floating-point value in the red channel representing a jitter offset multiplier [S1, unofficial].
*   **Voxel Texture:** A 3D texture storing scalar density/alpha and RGB color values [S1, unofficial].

**Parameters:**
*   $N_{max}$: Maximum number of samples per ray [S1, unofficial].
*   $\Delta t$: Base distance between consecutive sample points [S1, unofficial].
*   $J_{size}$: Width/height of the jitter texture [S1, unofficial].
*   $\mathbf{V}_{min}, \mathbf{V}_{max}$: Minimum and maximum bounding box coordinates of the volume in world space [S1, unofficial].
*   $\mathbf{o}$: Camera position in world space [S1, unofficial].
*   $\mathbf{l}$: Light position in world space [S1, unofficial].
*   $k_{ambient} = (0.05, 0.05, 0.05)$: Ambient lighting factor [S1, unofficial].
*   $k_{diffuse} = (1.0, 1.0, 1.0)$: Diffuse lighting factor [S1, unofficial].
*   $k_{specular} = (1.0, 1.0, 1.0)$: Specular lighting factor [S1, unofficial].
*   $k_{shininess} = 100.0$: Specular shininess exponent [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    Initialize destination color $C_{dst} = (0.0, 0.0, 0.0, 0.0)$ [S1, unofficial].
    Calculate ray direction: $\mathbf{d} = \text{normalize}(\mathbf{p}_{frag} - \mathbf{o})$, where $\mathbf{p}_{frag}$ is the fragment position in world/camera space [S1, unofficial].
    Calculate base ray step vector: $\mathbf{s} = \mathbf{d} \cdot \Delta t$ [S1, unofficial].

2.  **Jitter Offset Application:**
    Determine the jitter index from fragment coordinates: $idx = (\text{fragment\_coord} \pmod{J_{size}})$ [S1, unofficial].
    Fetch jitter value $j$ from $J_{tex}$ at $idx$ (red channel) [S1, unofficial].
    Apply jitter to the ray position: $\mathbf{p}_{curr} = \mathbf{p}_{near} + \mathbf{s} \cdot j$, where $\mathbf{p}_{near}$ is the near plane intersection with the volume bounding box [G].

3.  **Ray Marching Loop:**
    For $i = 0$ to $N_{max} - 1$:
    
    a. **Boundary Check:**
       Determine if $\mathbf{p}_{curr}$ is inside the volume. Using the bounding box $\mathbf{V}_{min}$ and $\mathbf{V}_{max}$:
       Let $\mathbf{t}_1 = \text{sign}(\mathbf{p}_{curr} - \mathbf{V}_{min})$ and $\mathbf{t}_2 = \text{sign}(\mathbf{V}_{max} - \mathbf{p}_{curr})$ [S1, unofficial].
       If $\mathbf{t}_1 \cdot \mathbf{t}_2 \ge 3.0$, the point is inside [S1, unofficial]. Otherwise, break the loop [S1, unofficial].
       
    b. **Voxel Sampling:**
       Sample the voxel texture at $\mathbf{p}_{curr}$: $src = V_{tex}(\mathbf{p}_{curr})$ [S1, unofficial].
       Let $src.a$ be the alpha (density) and $src.rgb$ be the color [S1, unofficial].

    c. **Lighting (Optional):**
       If `ComputeLighting` is true:
       i. Estimate gradient normal $\mathbf{n}$ using central differences on the alpha channel $a$ of the voxel texture [S1, unofficial].
          Use offsets $ivec4(1, 0, 0, -1)$ and permutations $(yxz, yzx, wyz, ywz, yzw)$ to sample neighbors [S1, unofficial].
          $\mathbf{n} = \text{normalize}(sample_2 - sample_1)$ [S1, unofficial].
          If $\mathbf{n}$ is NaN (e.g., if $sample_1 == sample_2$), skip shading and set $\mathbf{n} = (0,0,1)$ or similar default [S1, unofficial].
       ii. Calculate vectors: $\mathbf{v} = \text{normalize}(\mathbf{o} - \mathbf{p}_{curr})$ (to camera), $\mathbf{l}_{dir} = \text{normalize}(\mathbf{l} - \mathbf{p}_{curr})$ (to light) [S1, unofficial].
       iii. Apply Phong shading:
            $$ \mathbf{h} = \text{normalize}(\mathbf{l}_{dir} + \mathbf{v}) $$
            $$ C_{lit} = k_{ambient} \cdot src.rgb + \max(\mathbf{l}_{dir} \cdot \mathbf{n}, 0) \cdot k_{diffuse} \cdot src.rgb + \max(\mathbf{h} \cdot \mathbf{n}, 0)^{k_{shininess}} \cdot k_{specular} \cdot src.rgb $$
            Use $C_{lit}.rgb$ as the source color for compositing [S1, unofficial].

    d. **Front-to-Back Blending:**
       Composite the sample into the destination:
       $$ C_{dst} = (1.0 - C_{dst}.a) \cdot src + C_{dst} $$
       (Note: $src$ here refers to the color and alpha contribution. The source code [S1, unofficial] simplifies this to `dst = (1.0 - dst.a) * src + dst`, implying `src` contains the pre-multiplied color or the implementation assumes specific texture filtering/encoding).

    e. **Early Ray Termination:**
       If $C_{dst}.a > 0.95$, break the loop [S1, unofficial].

    f. **Advance Ray:**
       $\mathbf{p}_{curr} = \mathbf{p}_{curr} + \mathbf{s}$ [S1, unofficial].

4.  **Output:**
    Output $C_{dst}$ as `FragColor` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_jittered_volume(fragment_coord, camera_pos, light_pos, 
                           voxel_sampler, jitter_sampler, 
                           vol_min, vol_max, 
                           num_samples, ray_step_size, jitter_tex_size,
                           compute_lighting, k_ambient, k_diffuse, k_specular, k_shininess):
    
    # 1. Initialization
    dst_color = vec4(0.0, 0.0, 0.0, 0.0)
    
    # Calculate ray direction from fragment position
    ray_dir = normalize(fragment_coord - camera_pos)
    ray_step = ray_dir * ray_step_size
    
    # [G] Calculate near plane intersection with volume bounding box
    # Standard ray-box intersection finds t_near; p_near = camera_pos + ray_dir * t_near
    ray_position = camera_pos + ray_dir * max(0.0, t_near)
    
    # 2. Apply Jitter Offset
    # Get 2D texture coordinate from fragment coordinates modulo JitterTexSize
    jitter_idx = vec2(fragment_coord.x, fragment_coord.y) % jitter_tex_size
    jitter_value = jitter_sampler(jitter_idx).r
    ray_position = ray_position + ray_step * jitter_value
    
    # 3. Ray Marching Loop
    for i in range(num_samples):
        # a. Boundary Check
        # Check if point is inside volume bounds
        # sign function returns -1, 0, or 1
        t1 = sign(ray_position - vol_min)
        t2 = sign(vol_max - ray_position)
        
        # If dot product >= 3.0, all components are 1, meaning inside
        if dot(t1, t2) < 3.0:
            break
            
        # b. Sample Voxel Data
        src = voxel_sampler(ray_position)
        src_alpha = src.a
        src_color = src.rgb
        
        # c. Lighting (Optional)
        if compute_lighting:
            # Estimate gradient normal using central differences on alpha channel
            # Offsets: ivec4(1, 0, 0, -1) and permutations (yxz, yzx, wyz, ywz, yzw)
            # [S1, unofficial] specifies exact permutations for neighbor sampling
            sample1 = voxel_sampler(ray_position + vec3(-1, 0, 0)) 
            sample2 = voxel_sampler(ray_position + vec3(1, 0, 0))  
            normal = normalize(sample2.a - sample1.a) 
            if isnan(normal):
                normal = vec3(0.0, 0.0, 1.0) 
            
            to_camera = normalize(camera_pos - ray_position)
            to_light = normalize(light_pos - ray_position)
            
            # Phong Shading
            halfway = normalize(to_light + to_camera)
            diffuse_light = max(dot(to_light, normal), 0.0)
            
            diffuse = vec3(0.0)
            specular = vec3(0.0)
            
            if diffuse_light > 0.0:
                diffuse = k_diffuse * src_color * diffuse_light
                specular_light = pow(max(dot(halfway, normal), 0.0), k_shininess)
                specular = k_specular * src_color * specular_light
            
            ambient = k_ambient * src_color
            src_color = ambient + diffuse + specular
            
        # d. Front-to-Back Blending
        # dst = (1.0 - dst.a) * src + dst
        # Assumes src is pre-multiplied or follows the simplified encoding from [S1, unofficial]
        dst_color = (1.0 - dst_color.a) * vec4(src_color, src_alpha) + dst_color
        
        # e. Early Ray Termination
        if dst_color.a > 0.95:
            break
            
        # f. Advance Ray
        ray_position = ray_position + ray_step
        
    return dst_color
```

## Subtopics

### [Stochastic Jittering](924-stochastic-jittering.md)
Stochastic jittering is a sampling technique in direct volume ray casting that offsets sample positions along a ray to break up quantization errors caused by constant step sizes. It solves the "banding" or "wood-grain" artifacts that arise when equidistant sampling aligns regularly with volume structures or slice boundaries. Unlike [Uniform Ray Sampling](1261-uniform-ray-sampling.md) which uses fixed intervals, or [Slab-based Ray Sampling](2853-slab-based-ray-sampling.md) which adapts to data density, stochastic jittering introduces controlled noise to transform visible discrete bands into less noticeable high-frequency noise.

### [Hierarchical Sampling (Inverse CDF Sampling)](973-hierarchical-sampling-inverse-cdf-sampling.md)
Hierarchical sampling (Inverse CDF Sampling) is a technique in direct volume ray casting that refines coarse sample positions by generating fine-grained depth samples concentrated in regions of high density or opacity. It solves the problem of inefficient uniform sampling by using the probability distribution derived from coarse rendering weights to guide importance sampling, thereby placing more samples where the scene contributes most to the final image. Unlike [Uniform Ray Sampling](1261-uniform-ray-sampling.md) which distributes samples evenly, or [Stochastic Jittering](924-stochastic-jittering.md) which adds noise to uniform grids, this method explicitly models the scene's density to adaptively refine the sampling distribution. It builds on [Sampling and Jittering](2516-sampling-and-jittering.md) by introducing a two-stage process: an initial coarse pass followed by an importance-sampled fine pass.

### [Uniform Ray Sampling](1261-uniform-ray-sampling.md)
Uniform Ray Sampling generates a fixed number of sample points at equal intervals along a camera ray between a near and far depth bound to discretize the volume for rendering. It serves as the baseline sampling strategy when no transmittance estimator is available, assuming every point along the ray contributes equally to the final rendering. It is distinguished from its siblings by its deterministic, fixed-step nature, which guarantees even spacing but offers the lowest efficiency compared to spatial skipping or PDF-based methods.

### [Slab-based Ray Sampling](2853-slab-based-ray-sampling.md)
Slab-based ray sampling is an image-order caching mechanism for direct volume ray casting that groups rays into rectangular screen regions to form stacked slabs, storing voxel samples in shared memory to optimize neighborhood access for lighting and compositing. Unlike object-order bricking, which struggles with GPU hardware mapping due to per-brick lists, this method leverages the regular structure of rays within a slab to reduce memory bandwidth and latency when calculating gradients or performing ambient occlusion. It is distinct from sibling methods like [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by explicitly managing spatial locality in shared memory across multiple rays, and from [Stochastic Jittering](924-stochastic-jittering.md) by prioritizing deterministic cache coherence over variance reduction.

### [Supersampling](3493-supersampling.md)
Supersampling is an image-order technique that mitigates aliasing artifacts, such as jagged edges and moiré patterns, by casting multiple rays per pixel at offset sub-pixel coordinates and averaging the resulting color values. It sets itself apart from nearest alternatives by explicitly distributing sample origins within the pixel footprint to approximate the integral over the pixel area, rather than relying on post-processing convolution or adaptive depth-variance heuristics.

### [Importance Sampling for SPH Rendering](3624-importance-sampling-for-sph-rendering.md)
Importance Sampling for SPH Rendering is a technique to increase rendering performance by reducing the number of particles used during rendering, using a non-uniform sampling strategy based on data importance and view-dependent criteria. It solves the problem of high computational cost when rendering large, unstructured Smoothed Particle Hydrodynamics (SPH) datasets by ensuring that particles in complex regions (e.g., phase interfaces, vortices) are sampled more densely than those in homogeneous areas. It differs from [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by avoiding equal-time high-error trade-offs.

### [Epipolar Sampling](3899-epipolar-sampling.md)
Epipolar sampling is a technique proposed by Engelhardt to place samples in screen space for inscattering calculation. It exploits the observation that inscattered light varies smoothly along rays emanating radially from the light source's projection on the screen, while varying abruptly across depth discontinuities. The method reduces computational cost by performing expensive ray marching only at sparse points along these lines and interpolating the rest. It is also adapted for multi-view feature aggregation, enabling cross-view feature sampling without full 3D volume rendering.

### [Warp-based Sampling](4298-warp-based-sampling.md)
Warp-based Sampling is a GPU optimization strategy for direct volume ray casting that improves texture cache performance by reorganizing thread warps to align sampling directions with the volume's memory strides. Unlike standard sampling where a warp processes a block of pixels, Warp Marching assigns a single warp to a single ray, marching through the volume in chunks equal to the warp size. This approach minimizes memory stride within the atomic scheduling unit (the warp), making it particularly effective for rendering large dynamic volumes at low resolutions where view-independent performance is critical.

### [Hierarchical Sampling](4865-hierarchical-sampling.md)
Hierarchical sampling is a two-stage importance sampling strategy used in neural volume rendering to efficiently determine evaluation points along a ray. It addresses the point-sampling bottleneck by using a coarse network to estimate geometry and density, which then guides the placement of fine samples in regions of high opacity or color change. It sets itself apart from uniform sampling by concentrating computational effort on visually significant areas, and from standard inverse-CDF sampling by explicitly decoupling density estimation (coarse) from high-fidelity prediction (fine) into two jointly trained networks.

### Resampling Techniques
Resampling techniques align geometry and color between scenes along corresponding rays [S2]. Uniform sampling points are sampled evenly along the ray, which can lead to misalignment [S2]. Strategy 2 validates points only if density exceeds a threshold in both scenes, without resampling [S2]. Density-based resampling adjusts points based on density peaks in both scenes to align initial object intersections, ensuring improved color-geometry consistency [S2].

### Consistent Ray Sampling
Consistent ray sampling ensures that ray sample intervals are consistent across all subvolumes to allow correct reconstruction of the original volume and prevent feature loss or enhancement [S3]. The starting sample location for each subvolume is calculated such that the distance between the first sample of the new subvolume and the last sample of the previous subvolume equals the predetermined interval [S3]. Incorrect calculation of sample locations causes small features in the data to be lost or enhanced erroneously [S3].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot R)$, where $N$ is the number of samples per ray and $R$ is the number of rays (pixels) [S1, unofficial]. The jitter lookup is $O(1)$ [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per ray for the marching state, plus $O(J_{size}^2)$ for the jitter texture [S1, unofficial].
*   **Measured Performance:** Performance depends heavily on the volume size and the efficiency of the texture sampler [S1, unofficial]. Early ray termination (at $\alpha > 0.95$) significantly reduces average sample count in opaque regions [S1, unofficial].
*   **Strengths:** Effectively reduces banding artifacts caused by uniform sampling [S1, unofficial]. Simple to implement [S1, unofficial]. Supports lighting calculations (Phong shading) [S1, unofficial].
*   **Limitations:** Introduces noise (variance) which may require temporal accumulation or spatial filtering for smooth results [S1, unofficial]. Early ray termination can miss faint structures behind dense ones [S1, unofficial]. Gradient calculation can result in NaN if sample values are identical, requiring guards [S1, unofficial].
*   **When to use:** When visual quality (reduction of banding) is prioritized over strict determinism or noise-free rendering, and when simple lighting models are sufficient [S1, unofficial].
*   **When not to use:** When deterministic results are required (e.g., scientific visualization requiring exact reproducibility without temporal accumulation), or when high-frequency noise is unacceptable without post-processing [S1, unofficial].

## Background
The method originates from early direct volume ray casting implementations, such as those found in the VoxViz project [S1, unofficial]. It builds upon the principles of uniform ray sampling but introduces jittering to mitigate aliasing artifacts specific to the discrete nature of voxel data [S1, unofficial]. The technique is widely used in real-time volume rendering applications where visual smoothness is critical [S1, unofficial].

## Sources
[S1] apecoraro/VoxVizThesis, https://github.com/apecoraro/VoxVizThesis, fetched 2026-10-27 (unofficial)
[S2] Generalized TensoRF: Efficient Multi-Scene Radiance Fields and View-Consistent 3D Editing, https://doi.org/10.1145/3722564.3728385, fetched 2026-10-29
[S3] A data distributed, parallel algorithm for ray-traced volume ..., https://www.cs.ucdavis.edu/~ma/papers/PRS93.pdf, fetched 2026-10-27
