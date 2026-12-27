# Ray Marching and Discretization

Also called: Front-to-Back Accumulation, Ray Marching (Core Algorithm), Ray Marching for Volume Rendering, Volume Ray Marching (Basic)

## Overview
Ray marching and discretization is the fundamental iterative algorithm for solving the volume rendering equation in image-order rendering [S1][S6, S8, unofficial]. It approximates the continuous integral of light emission and attenuation along a ray by sampling the volume at discrete intervals and compositing the results using front-to-back alpha blending [S6, S9, unofficial]. Unlike methods that rely on explicit geometric primitives or acceleration structures for sparse data, this approach uniformly or adaptively steps through the volume domain, making it the core engine for direct volume ray casting, Neural Radiance Fields (NeRF), and Signed Distance Function (SDF) rendering [S3][S6, S8, unofficial]. It sets itself apart from [Discrete Ray Tracing](3020-discrete-ray-tracing.md) by not requiring voxel connectivity traversal and from [Monte Carlo Path Tracing](4980-monte-carlo-path-tracing-for-volume-rendering.md) by using deterministic quadrature rather than stochastic sampling [S4][S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture (scalar field for density/extinction) [S2, S5, S8, unofficial][S10], camera parameters (origin, direction) [S5, unofficial][S10], transfer function (mapping density to color/opacity) [S8, unofficial][S10], and integration parameters (step size, bounds) [S5, S8, unofficial][S10].
*   **Output:** A final pixel color and alpha value [S8, unofficial][S10].

**Data Structures:**
*   **Volume Texture:** A 3D texture array or atlas storing scalar values (e.g., density, extinction coefficient) [S2, S5, unofficial][S10]. Access is via 3D coordinates normalized to $[0, 1]$ or world-space coordinates [S2, S5, unofficial][S10].
*   **Transfer Function:** A 1D or 2D texture mapping scalar values to RGBA color and opacity [S8, unofficial][S10].
*   **Accumulators:** Two variables per ray: $C_{out}$ (accumulated color) and $A_{out}$ (accumulated alpha/transmittance) [S8, unofficial][S10].

**Numbered Steps:**

1.  **Ray Initialization:**
    *   Compute the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ in the volume's local coordinate system [S5, unofficial][S10].
    *   Determine the entry ($s_{in}$) and exit ($s_{out}$) points of the ray intersecting the volume bounding box or slice planes [S5, S8, unofficial][S10]. If no intersection, return black [S10].
    *   Calculate the total intersection length $L = \|\mathbf{p}_{out} - \mathbf{p}_{in}\|$ [S5, unofficial][S10].

2.  **Discretization Setup:**
    *   Determine the step size $\Delta s$ in texture coordinates. This is derived from the desired spatial step size $\Delta x$ (slice spacing or voxel size) and the ray direction [S8, unofficial].
    *   Alternatively, fix the number of steps $N$ and set $\Delta s = L / N$ [S5, unofficial][S10].
    *   Initialize accumulators: $C_{out} = (0, 0, 0)$, $A_{out} = 0$ (or transmittance $T = 1$) [S8, unofficial][S10].

3.  **Marching Loop:**
    *   Iterate along the ray segment, either using a fixed number of steps $N$ [S5, unofficial][S10], stepping by texture coordinate $\Delta s$ [S8, unofficial], or while remaining ray length $> 0$ [S10].
    *   **Sample:** Query the volume texture at the current position $\mathbf{p}_i$ to get the scalar value $v$ [S2, S5, S8, unofficial][S10].
    *   **Transfer Function:** Map $v$ to color $c_i$ and opacity $\alpha_i$ using the transfer function [S8, unofficial][S10].
        *   Linear approximation: $\alpha_i = \tau(s) \Delta x$ [S8, unofficial].
        *   Exponential (Beer-Lambert): $\alpha_i = 1 - e^{-\sigma_e \cdot \Delta s}$, where $\sigma_e$ is the extinction coefficient (optionally derived from the sampled value $v$ if configured) [S5, S8, unofficial].
    *   **Compositing:** Update accumulators using front-to-back blending [S8, unofficial][S10]:
        $$ C_{out} = C_{out} + (1 - A_{out}) \cdot c_i \cdot \alpha_i $$
        $$ A_{out} = A_{out} + (1 - A_{out}) \cdot \alpha_i $$
        *   Note: $A_{out}$ represents the accumulated opacity. The term $(1 - A_{out})$ is the current transmittance $T$ [S8, S9, unofficial].
    *   **Advance:** Move position $\mathbf{p}_{i+1} = \mathbf{p}_i + \mathbf{d} \cdot \Delta s$ [S5, S8, unofficial][S10].

4.  **Termination:**
    *   **Early Ray Termination (ERT):** If $A_{out}$ exceeds a threshold (e.g., 0.95 or 0.99), break the loop [S2, unofficial][S10]. This is safe because accumulated alpha approaches 1.0, making further contributions negligible [S1, S10].
    *   **Exit:** If the ray exits the volume bounds, stop [S5, unofficial][S10].

5.  **Final Output:**
    *   Return $C_{out}$ as the pixel color [S8, unofficial][S10].
    *   Optionally add backlighting $L_{backlight}$ attenuated by the final transmittance: $C_{final} = C_{out} + (1 - A_{out}) \cdot L_{backlight}$ [S8, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march(volume_texture, colormap, ray_origin, ray_direction, bounds_min, bounds_max, step_length, step_alpha, t_min, t_max):
    """
    Performs front-to-back ray marching for volume rendering.
    
    Args:
        volume_texture: 3D texture lookup function returning scalar density.
        colormap: 1D/2D texture lookup function returning color for a scalar value.
        ray_origin: vec3, camera position in volume space.
        ray_direction: vec3, normalized ray direction.
        bounds_min: vec3, minimum corner of the volume bounding box.
        bounds_max: vec3, maximum corner of the volume bounding box.
        step_length: float, spatial step size (e.g., voxel size).
        step_alpha: float, base opacity per unit step.
        t_min: float, minimum transfer function value.
        t_max: float, maximum transfer function value.
        
    Returns:
        vec4, final color and alpha.
    """
    # 1. Ray-BBox Intersection
    t_enter = -1e9
    t_exit = 1e9
    for axis in range(3):
        if abs(ray_direction[axis]) < 1e-6:
            if ray_origin[axis] < bounds_min[axis] or ray_origin[axis] > bounds_max[axis]:
                return vec4(0.0, 0.0, 0.0, 0.0)
        else:
            t1 = (bounds_min[axis] - ray_origin[axis]) / ray_direction[axis]
            t2 = (bounds_max[axis] - ray_origin[axis]) / ray_direction[axis]
            t_enter = max(t_enter, min(t1, t2))
            t_exit = min(t_exit, max(t1, t2))
    if t_enter > t_exit:
        return vec4(0.0, 0.0, 0.0, 0.0)
        
    # 2. Initialize Accumulators
    frag_color = vec4(0.0, 0.0, 0.0, 0.0)
    current_pos = ray_origin + ray_direction * t_enter
    t_current = t_enter
    step_vec = ray_direction * step_length
    
    # 3. Marching Loop
    while t_current < t_exit:
        tex_pos = (current_pos - bounds_min) / (bounds_max - bounds_min)
        tex_pos = clamp(tex_pos, 0.0, 1.0)
        val = volume_texture(tex_pos)
        
        if val < t_min or val > t_max:
            current_pos += step_vec
            t_current += step_length
            continue
            
        alpha = 1.0 - exp(-val * step_alpha * step_length)
        color = colormap(vec2(val, 0.5))
        
        transmittance = 1.0 - frag_color.a
        frag_color.rgb += transmittance * color.rgb * alpha
        frag_color.a += transmittance * alpha
        
        if frag_color.a >= 0.95:
            break
            
        current_pos += step_vec
        t_current += step_length
        
    return frag_color
```

**Parameters with Typical Values:**
*   `step_length` (or $\Delta x$): Spatial step size. Often set to the voxel size or a multiple thereof. Typical UI value: $1/256 \approx 0.0039$ [S10].
*   `step_alpha`: Base opacity multiplier. Default: $0.2$ [S10].
*   `RAY_STEPS` ($N$): Fixed number of steps. Typical: $64$ to $300$ [S5, S2, unofficial].
*   `t_min`/`t_max`: Transfer function range. Default: $[0, 1]$ [S10].

**Edge Cases and Pitfalls:**
*   **Precision:** Computing $\Delta s$ (texture coordinate step) from spatial $\Delta x$ requires careful conversion to avoid aliasing or gaps [S8, unofficial].
*   **Early Termination:** While safe for opaque regions, aggressive early termination ($A_{out} \ge 0.95$) may miss subtle transparent details [S10].
*   **Boundary Checks:** Incorrect texture coordinate clamping or bounding box intersection logic can cause artifacts or crashes [S2, S5, unofficial].
*   **Empty Space:** Stepping through empty space (value 0) is wasteful. Acceleration structures or traversal variants are often used to skip empty regions [S3, S7].

## Subtopics

### [Discrete Volume Rendering Integral](1334-discrete-volume-rendering-integral.md)
A numerical approximation of the continuous Volume Rendering Equation using a Riemann sum. Chosen when exact physical accuracy is required over speed.

### [Exponential Approximation Method](2079-exponential-approximation-method.md)
Approximates light attenuation using discrete steps and an exponential transmittance model. Chosen when performance is prioritized over exact physical accuracy.

### [Ray Tracing (Binary Objects)](3002-ray-tracing-binary-objects.md)
Visualizes surfaces in binary volumetric data by finding only the first intersection points. Chosen for opaque surfaces without explicit boundary detection.

### [Discrete Ray Tracing](3020-discrete-ray-tracing.md)
Approximates continuous rays with discrete, voxel-connected paths using a 3D DDA. Chosen to guarantee exact voxel visitation order and limit intersection tests.

### [Per-primitive Ray Sampling](3560-per-primitive-ray-sampling.md)
Updates ray segments per geometric primitive (ellipsoids) to avoid redundant loads. Chosen for primitive-centric accumulation without explicit per-tile sorting.

### [Directional Derivative Diffuse Lighting](4113-directional-derivative-diffuse-lighting.md)
Estimates diffuse lighting by comparing density at current and offset points. Chosen for cheaper volumetric lighting without normal calculation.

### [Specific Material and Geometry Rendering](4395-specific-material-and-geometry-rendering.md)
Integrates optical properties and geometric traversal for distinct scenarios like clouds or tets. Chosen when standard uniform sampling is insufficient.

### [DOSRender](5119-dosrender.md)
Depth-ordered, slice-based rendering tracking semantic instance/group IDs. Chosen for efficient occlusion-aware rendering and semantic extraction.

### [Light Transmittance Marching](5400-light-transmittance-marching.md)
Casts secondary rays to light sources for physically accurate lighting. Chosen when accurate shadowing and absorption within the volume are needed.

### [Ray Casting with Slice-Based Sampling and Gradient Shading](12619-ray-casting-with-slice-based-sampling-and-gradient-shading.md)
Samples 3D volumes stored in 2D texture atlases with explicit gradient shading. Chosen for specific storage formats requiring gradient computation.

### [Sphere-Guided Volume Rendering](15265-sphere-guided-volume-rendering.md)
Uses a trainable cloud of spheres to filter and guide ray marching. Chosen for neural implicit surface reconstruction to concentrate samples near geometry.

### [Plane-Based Layered Volume Rendering](19290-plane-based-layered-volume-rendering.md)
Samples a discrete set of parallel planes aligned with the camera. Chosen to restrict samples to specific planes and optionally skip empty regions.

### Beam Pre-pass
A coarse pre-pass that computes first-hit distances at low resolution (1/8) to fast-forward the main raymarch pass, skipping empty space in the main loop [S13, unofficial].

### Parallel Analytic Marching
A parallelization strategy solving for multiple initial points simultaneously to march towards analytic cells, offering an order of 10 efficiency improvement on GPUs [S14].

### Interpolated Shading
Shades patches of up to $10 \times 10$ pixels using linear interpolation based on corner normal alignment, allowing fewer than one sample per pixel for flat-shaded objects [S15, unofficial].

### Discrete Integration Method (DIM)
A base class for discrete integration that acts as a projector, providing an iterator interface to matrix elements (voxel contributions) for a given ray [S16, unofficial].

### Differentiable Ray-Marching Rendering
Implements single-scattered self-shadowing using a shadow volume (rendered from light's POV) and analytic gradients for backpropagation in TensorFlow CUDA operations [S17].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot P)$, where $N$ is the number of pixels and $P$ is the number of steps per ray [S5, S8, unofficial]. Performance is predictable and scales with the number of steps per ray [S5, unofficial].
*   **Memory Complexity:** $O(V)$ for the volume texture, where $V$ is the number of voxels [S2, S5, unofficial].
*   **Measured Performance:** On a MacBook Air M1, interpolated shading variants can render simple SDF objects at up to 100 FPS with fewer than one sample per pixel [S15, unofficial]. It is commonly implemented in fragment shaders for GPU execution [S2, S5, unofficial].
*   **Strengths:** Simple to implement, hardware-friendly, supports real-time performance with early termination [S1][S2, S5, unofficial].
*   **Limitations:** Biased estimates if step size is too large [S4]; blocky appearance at low resolution [S11, unofficial]; inefficient in sparse empty space without acceleration [S3, S7].
*   **When to Use:** Real-time visualization, dense volumes, neural rendering (NeRF) [S1][S5, S6, unofficial].
*   **When Not to Use:** Sparse volumes with large empty regions (use [Discrete Ray Tracing](3020-discrete-ray-tracing.md) or [Sphere-Guided](15265-sphere-guided-volume-rendering.md)); high-fidelity global illumination (use [Monte Carlo](4980-monte-carlo-path-tracing-for-volume-rendering.md)).

## Background
Ray marching for volume rendering originated as a practical method to solve the volume rendering equation with real-time performance [S1][S6, unofficial]. The technique is central to modern neural graphics, including Neural Radiance Fields (NeRF) [S1][S6, unofficial]. It is widely used in game engines and scientific visualization tools like Jrender [S1], Three.js [S5, unofficial], and Qt Quick 3D [S10].

## Sources
[S1] Jrender: An efficient differentiable rendering library based on Jittor, https://doi.org/10.1016/j.gmod.2023.101202, fetched 2026-10-27
[S2] Dy111111/volumeRenderingGPU, https://github.com/Dy111111/volumeRenderingGPU, fetched 2026-10-26 (unofficial)
[S3] Volume ray casting — Grokipedia, https://grokipedia.com/page/Volume_ray_casting, fetched 2026-10-26
[S4] Pseudo-marginal metropolis light transport, https://doi.org/10.1145/2820903.2820922, fetched 2026-10-30
[S5] here, https://github.com/Donitzo/three.js-volume-renderer, fetched 2026-10-28 (unofficial)
[S6] Volume Rendering Integral: Definition & AI/ML Use, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/volume-rendering-integral, fetched 2026-10-28 (unofficial)
[S7] HPC: Hierarchical Progressive Coding Framework for Volumetric Video, https://doi.org/10.1145/3664647.3681107, fetched 2026-10-28
[S8] CISC/CMPE 454, GPU Volume Rendering, https://watkins.cs.queensu.ca/~jstewart/454/notes/44/44-gpu-volume-rendering.html, fetched 2026-10-30 (unofficial)
[S9] 在虚幻引擎5中渲染大型体积数据集：一项调查, https://www.alphaxiv.org/zh/abs/2504.07485, fetched 2026-10-30 (unofficial)
[S10] Qt Quick 3D - 体积渲染示例, https://doc.qt.io/qt-6/zh/qtquick3d-volumeraycaster-example.html, fetched 2026-10-30
[S11] ボリュームレンダリングとは？雲から爆発まで, https://www.maxon.net/ja/article/volumetric-rendering?srsltid=AYCX9vK-JecQAKHX24X4ZdtRcP9GsOjvBnGwCqB51LzXFIekQMframwI, fetched 2026-10-30 (unofficial)
[S12] Raymarching with Fennel and LÖVE · Andrey Listopadov, https://andreyor.st/posts/2020-10-15-raymarching-with-fennel-and-love/, fetched 2026-10-30 (unofficial)
[S13] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S14] Learning and Meshing From Deep Implicit Surface Networks Using an Efficient Implementation of Analytic Marching, https://doi.org/10.1109/tpami.2021.3135007, fetched 2026-10-26
[S15] A Recursive Algorithm to Render Signed Distance Fields, https://pointersgonewild.com/2026-03-06-a-recursive-algorithm-to-render-signed-distance-fields/, fetched 2026-10-29 (unofficial)
[S16] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
[S17] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
