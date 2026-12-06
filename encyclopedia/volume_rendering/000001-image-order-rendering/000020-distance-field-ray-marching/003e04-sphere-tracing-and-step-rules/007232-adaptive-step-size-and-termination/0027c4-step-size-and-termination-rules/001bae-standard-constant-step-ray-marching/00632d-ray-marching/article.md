# Ray Marching

Also called: Accumulation-Ray Marching, Differential-Ray Stepping, Radiance Absorption-Ray Stepping, Ray-marching-Ray Stepping

## Overview
Ray marching is an iterative ray intersection and integration technique that advances a ray from its origin through a scene by taking discrete steps, sampling a scene representation (such as a Signed Distance Field, neural network, or voxel grid) at each position to determine the next step size or accumulate radiance [S4, unofficial][S6, unofficial][S13, unofficial]. It solves the problem of finding intersections or evaluating volumes when the underlying geometry or density function is too complex for analytical solutions or when the representation is implicit [S4, unofficial][S16, unofficial]. Unlike traditional ray tracing which computes exact intersections, ray marching replaces rasterization or direct ray-object intersection tests with a loop of position updates and function evaluations, making it suitable for implicit surfaces, fractals, and neural rendering tasks like NeRF [S6, unofficial][S17, unofficial].

## How it works
Ray marching operates by iteratively advancing a ray along its direction vector, querying a scene function at the current position, and updating the ray's position based on the query result. The method is broadly applicable to both surface rendering (using SDFs) and volume rendering (using density/opacity fields).

### Inputs and Outputs
*   **Inputs:**
    *   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [S15, unofficial][S18, unofficial].
    *   Scene representation function $S(\mathbf{p})$ or $V(\mathbf{p})$. For SDFs, this returns the signed distance to the nearest surface [S10, unofficial][S23, unofficial]. For volumes, this may return density $\sigma_t$ or color/opacity [S20, unofficial].
    *   Maximum travel distance $T_{max}$ [S10, unofficial][S15, unofficial].
    *   Maximum number of iterations $N_{max}$ [S10, unofficial][S15, unofficial].
    *   Hit threshold $\epsilon$ (or $T_{surf}$) [S10, unofficial][S15, unofficial].
    *   Step size $\Delta t$ (if fixed) or step rule [S16, unofficial].
*   **Outputs:**
    *   Intersection point $\mathbf{p}$ and/or accumulated color/opacity [S15, unofficial][S18, unofficial].
    *   Boolean hit status [S10, unofficial].

### Data Structures
*   **Ray State:** A structure or tuple containing origin $\mathbf{o}$, direction $\mathbf{d}$, current distance traveled $t$, and current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [S15, unofficial][S18, unofficial].
*   **Scene Function:** A callable that takes a 3D point $\mathbf{p}$ and returns a scalar value. For SDFs, the value is the distance; for volumes, it may be density or a tuple of density and color [S6, unofficial][S20, unofficial].

### Algorithm Steps
The core loop advances the ray until a surface is hit, the maximum distance is exceeded, or the maximum step count is reached.

1.  **Initialization:**
    *   Set current distance $t = 0$ [S14, unofficial][S15, unofficial].
    *   Set iteration counter $i = 0$ [S10, unofficial][S15, unofficial].
    *   Set hit flag to false [S10, unofficial].

2.  **Iteration Loop:**
    While $i < N_{max}$ and $t < T_{max}$:
    a.  **Compute Position:** Calculate current point $\mathbf{p} = \mathbf{o} + t \cdot \mathbf{d}$ [S15, unofficial][S18, unofficial].
    b.  **Query Scene:** Evaluate the scene function at $\mathbf{p}$ to get distance $d = S(\mathbf{p})$ [S15, unofficial][S18, unofficial].
        *   *Note:* For SDFs, $d$ is the distance to the nearest surface. For volumes, $d$ might be related to density or transmittance [S6, unofficial][S20, unofficial].
    c.  **Check Hit:** If $d \le \epsilon$ (or $d \le T_{surf}$), the ray has hit the surface [S15, unofficial][S18, unofficial].
        *   Set hit flag to true.
        *   Break loop.
    d.  **Advance Ray:**
        *   *SDF/Sphere Tracing:* Advance by the distance returned by the SDF to guarantee no surface is missed: $t \leftarrow t + d$ [S1, unofficial][S16, unofficial][S18, unofficial].
        *   *Fixed Step:* Advance by a constant $\Delta t$: $t \leftarrow t + \Delta t$ [S16, unofficial][S18, unofficial].
        *   *Volume Integration:* Advance by $\Delta s$ (uniform or adaptive) [S20, unofficial].
    e.  **Increment Counter:** $i \leftarrow i + 1$ [S14, unofficial][S15, unofficial].

3.  **Post-Processing:**
    *   If hit: Compute shading (normals, lighting) at $\mathbf{p}$ [S18, unofficial].
    *   If not hit: Return background color or accumulated volume color [S18, unofficial][S20, unofficial].

### Formulas
*   **Position Update (General):**
    $$ \mathbf{p}_{n+1} = \mathbf{p}_n + \Delta t \cdot \mathbf{d} $$
    where $\Delta t$ is the step size [S16, unofficial].

*   **Sphere Tracing Update (SDF):**
    $$ \mathbf{p}_{n+1} = \mathbf{p}_n + S(\mathbf{p}_n) \cdot \mathbf{d} $$
    This ensures the ray jumps exactly to the edge of the largest sphere centered at $\mathbf{p}_n$ that fits inside the free space [S16, unofficial].

*   **SDF Evaluation (Sphere Example):**
    $$ S(\mathbf{x}) = \|\mathbf{x} - \mathbf{c}\| - r $$
    where $\mathbf{x}$ is the point, $\mathbf{c}$ is the center, and $r$ is the radius [S6, unofficial][S17, unofficial].

*   **Volume Transmittance Update:**
    $$ T \leftarrow T \cdot \exp(-\sigma_t(\mathbf{x}_i) \cdot \Delta s) $$
    where $\sigma_t$ is the extinction coefficient and $\Delta s$ is the step size [S20, unofficial].

### Parameters
*   **MAX_ITERS / N_max:** Maximum number of steps. Typical values: 100 [S15, unofficial], 1000 [S10, unofficial].
*   **MAX_DIST / T_max:** Maximum ray travel distance. Typical values: 100.0 [S15, unofficial], 1000.0 [S10, unofficial].
*   **EPSILON / T_surf:** Hit threshold. Typical values: $10^{-2}$ [S10, unofficial], 0.01 [S15, unofficial], 0.001 [S17, unofficial].
*   **Step Size:** Can be fixed (e.g., derived from scene scale) or adaptive (SDF value) [S16, unofficial].

### Edge Cases and Pitfalls
*   **Stepping Over Geometry:** If a fixed step size is too large, the ray may jump from outside to outside without detecting an intersection, missing small objects [S13, unofficial][S21, unofficial].
*   **SDF Conservatism:** Sphere tracing requires the SDF to be conservative (never overestimate distance). An optimistic SDF can cause the ray to step past geometry [S16, unofficial].
*   **Precision Issues:** Insufficient floating-point precision can lead to holes or incorrect intersections, especially with complex SDF combinations or sharp displacements [S17, unofficial][S25].
*   **Sparse Data:** Standard SDF stepping performs poorly on sparse or non-regular grids because it requires dense storage to maintain distance accuracy [S1, unofficial].
*   **Bias in Volumes:** Assuming constant extinction along a step leads to bias characterized by Jensen's inequality: $\exp(\mathbb{E}[-\tau]) \le \mathbb{E}[\exp(-\tau)]$ [S24].
*   **Termination:** If the ray exceeds $T_{max}$ or $N_{max}$ without hitting, it is treated as a miss/background [S15, unofficial][S23, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march(ray_origin, ray_direction, scene_func, max_dist, max_iters, epsilon):
    """
    Iteratively marches a ray to find an intersection or evaluate a volume.
    
    Args:
        ray_origin (vec3): The starting point of the ray.
        ray_direction (vec3): The normalized direction of the ray.
        scene_func (function): A function that takes a point (vec3) and returns 
                               a scalar distance (for SDF) or density/value (for volume).
        max_dist (float): Maximum distance the ray can travel.
        max_iters (int): Maximum number of steps.
        epsilon (float): Threshold to consider a hit.
        
    Returns:
        tuple: (hit: bool, distance: float, point: vec3, value: float)
    """
    t = 0.0
    point = ray_origin
    
    for i in range(max_iters):
        # Check if we have exceeded maximum distance
        if t > max_dist:
            return (False, t, point, 0.0)
        
        # Query the scene at the current point
        # For SDF: returns distance to nearest surface
        # For Volume: returns density or other property
        value = scene_func(point)
        
        # Check for hit (for SDF, value <= epsilon means we are on or inside surface)
        if value <= epsilon:
            return (True, t, point, value)
        
        # Advance the ray
        # Strategy 1: Sphere Tracing (Adaptive Step)
        # Advance by the distance returned by the SDF to ensure safety
        # step_size = value
        
        # Strategy 2: Fixed Step (Common for volumes or unknown surfaces)
        # step_size = fixed_step_size
        
        # Using adaptive step for SDF-based ray marching as per standard definition
        step_size = value
        
        # Update position
        t += step_size
        point = ray_origin + ray_direction * t
        
    # If loop completes without hit
    return (False, t, point, 0.0)
```

## Subtopics

### [Dimensionless Scattering Length Ray Marching](24378-dimensionless-scattering-length-ray-marching.md)
A variant where the dimensionless scattering length $\ell$ is the independent variable, decoupling spatial structure from integration. Chosen for highly scattering media or when phase functions require angular expansions.

### [Sphere Tracing and Step Rules](52-name.md)
A specific ray marching technique using SDFs to take maximal safe steps. It is a subset of ray marching focused on implicit surface intersection.

### [Adaptive Step Size and Termination](1080-standard-constant-step-ray-marching.md)
Focuses on dynamic step sizing based on scene properties (like SDF values) rather than fixed increments, improving efficiency.

### [Step Size and Termination Rules](2331-step-size-selection.md)
Discusses criteria for determining step sizes and when to terminate the march, balancing accuracy and performance.

### [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md)
The parent method using fixed intervals. It is simpler but less efficient than adaptive methods, often used for basic volume rendering or when SDFs are not available.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps $N$. $O(N)$, where $N$ depends on scene complexity and step size [S17, unofficial].
*   **Memory Complexity:** Low. Requires storage for the ray state and the scene representation (e.g., SDF function or voxel grid) [S1, unofficial].
*   **Performance:** On an RTX 8000 GPU at 1024 spp, RM on a room scene took 11.0 ± 0.5 ms. On a GTX 980 Ti at 256 spp, it took 10.3 ± 0.2 ms [S12].
*   **Strengths:**
    *   Handles complex implicit surfaces and fractals without explicit geometry [S4, unofficial][S13, unofficial].
    *   Suitable for neural rendering (NeRF) where the scene is a neural network [S5][S6, unofficial].
    *   Simple to implement and parallelize on GPUs [S11][S17, unofficial].
*   **Limitations:**
    *   Inefficient for sparse scenes if using dense SDFs [S1, unofficial].
    *   Fixed step sizes can miss small objects or require many steps for accuracy [S13, unofficial][S21, unofficial].
    *   Performance degrades with high sample counts for volume rendering compared to distance sampling methods at low samples [S12].
*   **When to Use:** Procedural graphics, implicit surfaces, neural rendering, volumetric data where analytical intersections are impossible [S4, unofficial][S6, unofficial][S13, unofficial].
*   **When Not to Use:** Scenes with large empty spaces where acceleration structures (BVH) are more efficient, or when high precision is required for very thin features with fixed steps [S1, unofficial][S21, unofficial].

## Background
Ray marching originated in the context of per-pixel displacement mapping and relief mapping, where it was used to render non-height-field surface details [S4, unofficial]. It gained significant traction in the demoscene for 4k procedural graphics and intros, where compact code and procedural geometry are valued [S13, unofficial]. It is also a core technique in modern neural rendering, such as Neural Radiance Fields (NeRF), where it solves the volume rendering equation by sampling neural networks [S5][S6, unofficial]. The method is closely related to sphere tracing, introduced by John Hart, which uses SDFs for efficient space leaping [S4, unofficial].

## Sources
[S1] VOXEL Rendering And Traversal Algorithms | Devlog #7, https://www.youtube.com/watch?v=NzVOPyWvBcw, fetched 2026-10-25 (unofficial)
[S2] Rendering with mental ray, https://archive.org/details/renderingwithmen0000drie, fetched 2026-10-25 (book)
[S3] Volume Rendering Volume Rendering. Lecture 21. Acknowledgements. These slides are collected from many sources. A particularly valuable source is the IEEE Visualization conference tutorials. Sources fr, https://www.slideserve.com/hayes-levine/volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-25 (unofficial)
[S4] What Is Ray Marching?, https://computergraphics.stackexchange.com/questions/161/what-is-ray-marching-is-sphere-tracing-the-same-thing, fetched 2026-10-26 (unofficial)
[S5] Jrender: An efficient differentiable rendering library based on Jittor, https://doi.org/10.1016/j.gmod.2023.101202, fetched 2026-10-27
[S6] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S7] NeRF Explained Simply | The 5D Function & Volumetric Rendering, https://www.youtube.com/watch?v=BL-KcFm4Wms, fetched 2026-10-27 (unofficial)
[S8] CSE-333-Computer-Graphics-2020/VolumeRayCasting, https://github.com/CSE-333-Computer-Graphics-2020/VolumeRayCasting, fetched 2026-10-26 (unofficial)
[S9] Sculpting procedural noise: real-time rendering of interstellar dust clouds and solar flares, https://openalex.org/W4293584834, fetched 2026-10-26 (unofficial)
[S10] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S11] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S12] Collimated Whole Volume Light Scattering in Homogeneous Finite Media, https://doi.org/10.1109/tvcg.2021.3135764, fetched 2026-10-27
[S13] http://www.hugi.scene.org/online/hugi37/hugi%2037%20-%20coding%20adok%20on%20ray%20casting,%20ray%20tracing,%20ray%20marching%20and%20the%20like.htm, http://www.hugi.scene.org/online/hugi37/hugi%2037%20-%20coding%20adok%20on%20ray%20casting,%20ray%20tracing,%20ray%20marching%20and%20the%20like.htm, fetched 2026-10-26 (unofficial)
[S14] Csabix/Interactive-SDF-Renderer, https://github.com/Csabix/Interactive-SDF-Renderer, fetched 2026-10-27 (unofficial)
[S15] Painting with Math: A Gentle Study of Raymarching, https://blog.maximeheckel.com/posts/painting-with-math-a-gentle-study-of-raymarching/, fetched 2026-10-27 (unofficial)
[S16] ray marching vs ray tracing, https://tutorials.tektite.studio/ray-marching/ray-marching-vs-ray-tracing/, fetched 2026-10-27 (unofficial)
[S17] What is Ray Marching and how does it work? Ray Marching is one of the most flexible visualization techniques, allowing you to create complex 3D scenes without polygons. Instead of searching for exact , https://serverspace.us/support/help/what-is-ray-marching-and-how-does-it-work/, fetched 2026-10-27 (unofficial)
[S18] Ray Marching with Three.js Guide, https://www.scribd.com/document/882338593/Ray-Marching-in-Three-js, fetched 2026-10-28 (unofficial)
[S19] Volume ray casting - HandWiki, https://handwiki.org/wiki/Volume_ray_casting, fetched 2026-10-29
[S20] Optimizing Ray-Marching using CUDA for Volumetric Rendering, https://stephenlee129.github.io/volumetric-ray-marching/, fetched 2026-10-29 (unofficial)
[S21] Participating media, https://imaging.cs.cmu.edu/15-468/2024_spring/lectures/lecture_12.pdf, fetched 2026-10-29 (unofficial)
[S22] What is Ray Marching? Is Sphere Tracing the same thing?, https://computergraphics.stackexchange.com/questions/161, fetched 2026-10-29 (unofficial)
[S23] PDF Generating Signed Distance Fields from Triangle Meshes using Vulkan ..., https://williamwhitehouse.dev/assets/projects/2023/sdf-gen/gen-sdf-from-meshes-using-vulkan-compute-report.pdf, fetched 2026-10-30 (unofficial)
[S24] PDF Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes, https://media.disneyanimation.com/uploads/production/publication_asset/158/asset/SpectralAndDecompositionTracking.pdf, fetched 2026-10-30
[S25] 3D Shaders - Drambo Visual, https://www.beepstreet.com/drambo-visual/3d-shaders.html, fetched 2026-10-30
