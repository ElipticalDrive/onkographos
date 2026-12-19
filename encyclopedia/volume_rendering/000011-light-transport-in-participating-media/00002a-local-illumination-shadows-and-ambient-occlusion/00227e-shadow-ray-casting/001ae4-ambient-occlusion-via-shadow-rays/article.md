# Ambient Occlusion via Shadow Rays

Also called: Ray-traced AO, Shadow Ray Ambient Occlusion

## Overview
Ambient Occlusion via Shadow Rays approximates the lack of secondary (reflected) light by integrating visibility over the hemisphere surrounding a surface point [S1, unofficial]. It differs from full global illumination by ignoring inter-reflections, computing only the geometric occlusion of the local environment [S1, unofficial]. Unlike screen-space approximations which rely on depth buffers and heuristics, this method uses explicit ray tracing to determine visibility, providing physically plausible results at the cost of higher computational complexity [S3, unofficial]. It evaluates the hemisphere integral of visibility weighted by the cosine of the incident angle [S1, unofficial].

## How it works
**Inputs:** Surface position $\mathbf{p}$, surface normal $\mathbf{n}$, scene geometry (represented as a ray-intersectable structure such as a Signed Distance Field, Sparse Voxel Octree, or Triangle Mesh), and sampling parameters (number of rays $N_R$, maximum distance $d_{max}$) [G].
**Outputs:** Ambient occlusion factor $A(\mathbf{p}) \in [0, 1]$, where 1 is fully open and 0 is fully occluded [S1, unofficial].

**Data Structures:**
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [G].
*   **Intersection Result:** Contains distance $t$ to the first hit [G]. If no hit occurs within $d_{max}$, $t = d_{max}$ (or infinity) [G].

**Formulas:**
The ambient occlusion $A(\mathbf{p})$ is defined as the integral over the hemisphere $\Omega$ oriented by $\mathbf{n}$ [S1, unofficial]:
$$ A(\mathbf{p}) = \frac{1}{\pi} \int_{\Omega} V(\mathbf{p}, \omega) \cos \theta \, d\omega $$
where $V(\mathbf{p}, \omega)$ is the binary visibility function (1 when the path is clear, 0 when blocked) [S1, unofficial], and $\theta$ is the angle between $\mathbf{n}$ and direction $\omega$.

In discrete implementations, this integral is approximated by Monte Carlo integration using shadow rays [S2, unofficial]. The visibility is often modulated by a distance-based falloff function $\rho(d)$ to limit the occlusion radius, leading to the more general "obscurance" formulation [S1, unofficial]:
$$ O(\mathbf{p}) = \frac{1}{\pi} \int_{\Omega} \rho(d(\mathbf{p}, \omega)) \cos \theta \, d\omega $$
where $d(\mathbf{p}, \omega)$ is the distance to the first intersection [S1, unofficial].

**Steps:**
1.  **Tangent Basis Construction:** Construct an orthonormal basis $(\mathbf{t}_0, \mathbf{t}_1, \mathbf{n})$ at $\mathbf{p}$ to transform hemisphere samples to world space [S6, unofficial].
2.  **Sampling:** Generate $N_R$ random directions $\omega_i$ uniformly or cosine-weighted over the hemisphere $\Omega$ [S2, unofficial].
3.  **Ray Casting:** For each direction $\omega_i$, cast a shadow ray from $\mathbf{p} + \epsilon \mathbf{d}$ or $\mathbf{p} + \epsilon \mathbf{n}$ in direction $\omega_i$, where $\epsilon$ is a small offset to prevent self-intersection [G].
4.  **Visibility Test:** Intersect the ray with the scene geometry.
    *   If an intersection is found at distance $t < d_{max}$, the direction is occluded ($V=0$).
    *   If no intersection is found or $t \ge d_{max}$, the direction is open ($V=1$) [S1, unofficial].
    *   *Optimization:* In sparse voxel structures, traversal can terminate early if a node subtends a solid angle below a threshold, effectively using a lower LOD for distant occluders [S5].
5.  **Accumulation:** Sum the visibility contributions weighted by $\cos \theta$ and the falloff function $\rho(t)$ [S1, unofficial].
6.  **Normalization:** Divide by the number of samples (or the integral of the cosine weight) to obtain the final factor [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_ambient_occlusion(p, n, scene, num_rays=64, max_dist=1.0):
    # 1. Construct tangent basis [S6, unofficial]
    if abs(n.z) > 0.5:
        t0 = normalize(vec3(0.0, 1.0, 0.0) - n * dot(n, vec3(0.0, 1.0, 0.0)))
    else:
        t0 = normalize(vec3(1.0, 0.0, 0.0) - n * dot(n, vec3(1.0, 0.0, 0.0)))
    t1 = cross(n, t0)
    
    occlusion_sum = 0.0
    
    # 2. Sample hemisphere and cast rays
    for i in range(num_rays):
        # Cosine-weighted hemisphere sampling [G]
        u1 = random_float()
        u2 = random_float()
        r = sqrt(u1)
        theta = 2.0 * pi * u2
        local_dir = vec3(r * cos(theta), r * sin(theta), sqrt(1.0 - u1))
        
        # Transform to world space
        dir_world = t0 * local_dir.x + t1 * local_dir.y + n * local_dir.z
        
        # 3. Cast shadow ray with small offset to avoid self-intersection [G]
        ray_origin = p + n * 0.001
        ray_direction = normalize(dir_world)
        
        # 4. Intersect with scene geometry
        hit_dist = scene.ray_intersect(ray_origin, ray_direction, max_dist)
        
        # 5. Evaluate visibility: V=1 if open, V=0 if blocked [S1, unofficial]
        if hit_dist < max_dist:
            visibility = 0.0
        else:
            visibility = 1.0
            
        occlusion_sum += visibility
        
    # 6. Normalize: A(p) = (1/N) * sum(V) for cosine-weighted sampling [S1, unofficial]
    ao_factor = occlusion_sum / num_rays
    return clamp(ao_factor, 0.0, 1.0)
```

**Parameters:**
*   `num_rays`: Number of shadow rays per pixel/surface. Typical values are 1–2 for real-time hardware ray tracing (requiring denoising) [S3, unofficial]. High-quality implementations shoot 64 shadow rays per pixel [S5].
*   `max_dist`: Maximum distance for occlusion. Beyond this, $\rho(d)=1$ [S1, unofficial].
*   `ambientExponent`: In some implementations, the hit distance $t$ is raised to a power to control falloff sharpness (e.g., 1.3) [S6, unofficial].
*   `ambientColor`: Color of the ambient light (e.g., `vec3(1.0)`) [S6, unofficial].
*   `constantColor`: Constant ambient color to prevent total darkness (e.g., `vec3(0.003)`) [S6, unofficial].

**Edge Cases:**
*   **Self-Intersection:** Rays originating exactly at $\mathbf{p}$ may hit the surface itself. An offset $\epsilon$ along the normal or sampled direction is required [G].
*   **Noise:** Low sample counts (1–2 rays) produce significant noise. Denoising algorithms (spatial/temporal convolutional or deep learning) are often required [S3, unofficial].
*   **Sparse Volumes:** In volumetric data, density thresholds must be defined to determine if a sample point contributes to occlusion [S4, unofficial]. Some implementations accumulate density-weighted attenuation within a threshold range using the formula $\text{clamp}(2 \cdot \exp(\frac{-7.0}{N_R N_S} \sum I_{ij} \cdot \mathbb{I}(I_{ij} \in [T_{min}, T_{max}])), 0, 1)$ [S4, unofficial].

## Subtopics

### [Evans Ambient Occlusion](1083-evans-ambient-occlusion.md)
Evans Ambient Occlusion approximates ambient occlusion by sampling a Signed Distance Field (SDF) along the surface normal to estimate sky visibility. It measures occlusion by comparing the distance field value at sampled points against the actual distance traveled from the surface. It is chosen when an SDF is available and hardware ray tracing is not, offering a fast approximation. Link: [Evans Ambient Occlusion](1083-evans-ambient-occlusion.md).

### [Incremental Local Ambient Occlusion](1089-incremental-local-ambient-occlusion.md)
Incremental Local Ambient Occlusion (LAO) computes ambient lighting by integrating attenuated transfer function density over a local spherical neighborhood around each voxel, rather than using a constant ambient factor. It updates the occlusion result incrementally, processing one ray direction per frame and storing the result in an ambient light texture using OpenGL blend operations, allowing for user interaction during computation. It is chosen for direct volume rendering where local context is needed without global shadowing artifacts. Link: [Incremental Local Ambient Occlusion](1089-incremental-local-ambient-occlusion.md).

### [Solid Angle Early Termination for Ambient Occlusion](1146-solid-angle-early-termination-for-ambient-occlusion.md)
Solid Angle Early Termination for Ambient Occlusion accelerates shadow ray traversal in sparse voxel structures by stopping traversal when a node subtends a solid angle below a specified threshold. It effectively uses a lower level-of-detail representation for distant points. It is chosen when rendering large sparse voxel DAGs or SVOs to reduce traversal cost. Link: [Solid Angle Early Termination for Ambient Occlusion](1146-solid-angle-early-termination-for-ambient-occlusion.md).

### [Zhukov Ambient Occlusion](2245-zhukov-ambient-occlusion.md)
Zhukov Ambient Occlusion is an empirical local illumination model that simulates indirect lighting by computing the geometric obscurance of a surface point. It differs from radiosity by measuring the degree of occlusion rather than secondary reflection intensity, making it computationally cheaper. It builds on Ambient Occlusion via Shadow Rays by approximating the hemisphere integral of visibility weighted by the cosine of the incident angle. It is chosen for precomputed lighting in static scenes. Link: [Zhukov Ambient Occlusion](2245-zhukov-ambient-occlusion.md).

### [Spatially Cached Raytraced Ambient Occlusion](4106-spatially-cached-raytraced-ambient-occlusion.md)
Spatially Cached Raytraced Ambient Occlusion (SC-RTAO) stores accumulated occlusion values in spatial cells within a hashmap. Since ambient occlusion is view-independent, these values can be accumulated into a cell without reprojection when the camera moves, reducing redundant ray tracing for static geometry across frames. It is chosen for dynamic scenes with static geometry to cache RTAO results. Link: [Spatially Cached Raytraced Ambient Occlusion](4106-spatially-cached-raytraced-ambient-occlusion.md).

### Ambient Occlusion Field
Ambient Occlusion Field is a storage and reconstruction method where the reciprocal of a quadratic polynomial encodes how ambient occlusion changes with distance [S3, unofficial]. Coefficients are stored in a cube map [S3, unofficial]. It requires reconstructing the ambient occlusion factor at runtime, which incurs a performance penalty [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N_R \cdot T)$, where $N_R$ is the number of shadow rays and $T$ is the cost of ray-scene intersection [G]. For sparse voxel structures, $T$ can be reduced with early termination [S5].
*   **Memory Complexity:** $O(1)$ per pixel for the computation, plus storage for the scene representation [G]. Caching variants require $O(N_{cells})$ memory [G].
*   **Performance:** Hardware-accelerated ray tracing allows 1–2 samples per pixel with denoising, achieving real-time performance on modern GPUs [S3, unofficial]. High-quality implementations shoot 64 shadow rays per pixel [S5].
*   **Strengths:** Physically plausible results; view-independent (can be precomputed); handles complex geometry correctly [G].
*   **Limitations:** Noisy with low samples; computationally expensive compared to screen-space methods; does not account for indirect illumination (color bleeding) [G].
*   **When to use:** High-quality offline rendering, precomputed lighting for static scenes, or real-time rendering with hardware ray tracing and denoising [G].
*   **When not to use:** Real-time rendering on hardware without RT cores, or when indirect illumination (color bleeding) is required [G].

## Background
Ambient Occlusion was introduced by Zhukov et al. [Zhukov 1998] and Iones [2003] as "obscurances," an efficient technique for perceptually similar results to global illumination with lower cost [S1, unofficial]. It was detailed by Landis [2002] for adding realism to models and extended to ray tracing by Méndez et al. [2003b] [S1, unofficial]. The method measures the part of the hemisphere obscured by neighboring surfaces, expressing the lack of secondary reflected light rays [S1, unofficial]. With the introduction of hardware-accelerated ray tracing (DXR, Vulkan RT), Ray-traced Ambient Occlusion (RTAO) became feasible, allowing the original formulation to be implemented without approximations [S3, unofficial].

## Sources
[S1] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S2] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S3] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S4] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
[S5] (PDF) High resolution sparse voxel DAGs - ResearchGate, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
[S6] TTFH/Voxel-Render, https://github.com/TTFH/Voxel-Render, fetched 2026-10-27 (unofficial)
