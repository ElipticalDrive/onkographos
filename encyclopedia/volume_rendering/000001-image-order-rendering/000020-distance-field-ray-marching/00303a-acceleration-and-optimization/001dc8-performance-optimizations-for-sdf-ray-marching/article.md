# Performance Optimizations for SDF Ray Marching

Also called: Optimisations, SDF Ray Marching Optimizations

## Overview
This method applies computational and rendering optimizations to Signed Distance Field (SDF) ray marching to improve frame rates and reduce GPU/CPU load without significantly degrading visual quality [S1, unofficial][S2, unofficial]. It addresses the high cost of iterative SDF evaluations and texture lookups in real-time rendering [S1, unofficial]. Unlike sibling methods that focus on acceleration structures like [Beam Optimization](932-beam-optimization.md) or [Block Culling](5431-block-culling.md), these optimizations primarily target the efficiency of the ray marching loop itself, the SDF evaluation logic, and the final image resolution [S1, unofficial][S2, unofficial].

## How it works
The method applies several independent optimization techniques to the ray marching pipeline [S1, unofficial][S2, unofficial].

### Inputs and Outputs
- **Inputs**: Scene SDF definition (primitives, transformations), camera parameters, resolution, and rendering budget (target frame time) [S1, unofficial][S2, unofficial].
- **Outputs**: Rendered image with maintained visual fidelity at higher frame rates [S1, unofficial][S2, unofficial].

### Data Structures
- **Bounding Volumes**: Simple geometric primitives (e.g., spheres) used to enclose complex sub-scenes [S1, unofficial][S2, unofficial].
- **Level of Detail (LOD) Parameters**: `MAX_STEPS` and `EPSILON` values adjusted based on distance [S1, unofficial].
- **Ray Differentials**: Vectors $\frac{\partial \mathbf{p}}{\partial u}$ and $\frac{\partial \mathbf{p}}{\partial v}$ representing the change in ray origin/position with respect to screen coordinates, used for texture filtering and antialiasing [S4, unofficial].

### Steps

#### 1. Early-Out Bounding Volumes
Surround expensive or distant sub-scenes with a fast, simple SDF check (e.g., a sphere) [S1, unofficial][S2, unofficial].
1. Define a bounding volume SDF $d_{bound}(\mathbf{p})$ for a group of primitives [S1, unofficial].
2. During ray marching, evaluate $d_{bound}(\mathbf{p})$ at the current ray position $\mathbf{p}$ [S1, unofficial].
3. If $d_{bound}(\mathbf{p}) > \text{current\_step\_size}$, skip the evaluation of the detailed primitives within that volume [S1, unofficial][S2, unofficial].
   - *Note*: This assumes the bounding volume is conservative (i.e., the detailed geometry is entirely contained within the distance field of the bound) [G].

#### 2. Level of Detail (LOD) for Distant Geometry
Reduce computational effort for objects far from the camera [S1, unofficial][S2, unofficial].
1. Calculate the distance $dist$ from the camera to the current ray position or bounding volume [S1, unofficial].
2. If $dist > \text{threshold}$ (e.g., 10 scene units):
   - Reduce `MAX_STEPS` for the ray marching loop [S1, unofficial].
   - Increase `EPSILON` (the hit threshold) [S1, unofficial].
   - *Rationale*: The visual difference between high-precision and low-precision marching is imperceptible at large distances [S1, unofficial].

#### 3. Over-Relaxation
Multiply the step size by a constant factor to skip more empty space per iteration [S1, unofficial].
1. In the ray marching loop, after calculating the distance $d = \text{sdf}(\mathbf{p})$:
   - Apply over-relaxation: $d_{relaxed} = d \times \alpha$, where $\alpha \in [1.1, 1.6]$ [S1, unofficial].
   - Advance the ray: $\mathbf{p} \leftarrow \mathbf{p} + d_{relaxed} \cdot \mathbf{r}$, where $\mathbf{r}$ is the ray direction [S1, unofficial].
2. *Pitfall*: This risks artifacts (overshooting) near concave edges or thin geometry, as the guaranteed safe step size of standard sphere tracing is violated [S1, unofficial]. Use only in open scenes or where visual artifacts are acceptable [S1, unofficial].

#### 4. Resolution Scaling
Render at a lower resolution and upscale [S1, unofficial][S2, unofficial].
1. Render the scene to a framebuffer at half the target resolution (e.g., 50% width and height) [S2, unofficial].
2. Upscale the result to the final resolution using a simple bilinear or nearest-neighbor filter [G].
3. *Rationale*: This is described as the most effective single optimization for real-time SDF rendering at larger resolutions [S1, unofficial].

#### 5. Symmetry Optimization
Reduce the number of SDF primitive evaluations by exploiting geometric symmetry [S4, unofficial].
1. Identify symmetries in the scene (e.g., rotational symmetry of gears) [S4, unofficial].
2. Evaluate only a subset of primitives. For example, if an object has 18-fold rotational symmetry, evaluate only 4 representative pieces [S4, unofficial].
3. Within each primitive, if further symmetry exists (e.g., 12-fold tooth symmetry), evaluate only 1 representative part [S4, unofficial].
4. Transform the ray position into the local symmetric coordinate system to perform the evaluation [S4, unofficial].

#### 6. Ray Differentials for Texture Filtering and Antialiasing
Use ray differentials to improve texture sampling and reduce aliasing [S4, unofficial].
1. **Texture Filtering**: Compute ray differentials $\frac{\partial \mathbf{p}}{\partial u}$ and $\frac{\partial \mathbf{p}}{\partial v}$ to estimate the footprint of the pixel on the texture [S4, unofficial]. Use these to perform proper mipmapping or filtering during texture lookups in the ray march [S4, unofficial].
2. **Antialiasing**: Estimate the coverage of the pixel frustum intersecting the geometry [S4, unofficial].
   - At each step, calculate the distance to the surface $d$ [S4, unofficial].
   - Use ray differentials to estimate the partial coverage of the pixel by the surface [S4, unofficial].
   - Composite these partial coverages front-to-back to produce a smooth, anti-aliased edge without pixelization [S4, unofficial].

#### 7. MMX Tri-linear Interpolation (Legacy CPU Optimization)
Use MMX instruction set extensions to accelerate tri-linear interpolation of voxel data [S3].
1. Replace floating-point arithmetic with integer arithmetic for voxel sampling [S3].
2. Use four MMX instructions: `PMULHW`, `PMULLW`, `PMADDWD`, and `PSUBW` to perform tri-linear interpolation in 37 instructions [S3].
3. Optimize address generation for the eight samples involved in tri-linear interpolation by exploiting their fixed offset relationships [S3].
4. *Pitfall*: On Pentium-II, this may not improve performance and can worsen it compared to non-MMX versions [S3]. On older Pentium processors, it provides 60-80% faster performance [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_optimized(ray_origin, ray_direction, scene_sdf, camera_position, max_t=100.0, max_steps=1000, epsilon=0.001, lod_threshold=10.0, over_relaxation_factor=1.0):
    p = ray_origin
    i = 0
    current_max_steps = max_steps
    current_epsilon = epsilon
    current_relaxation = over_relaxation_factor

    while i < current_max_steps:
        d = scene_sdf(p)

        if d < current_epsilon:
            return {"status": "hit", "position": p, "distance": d, "steps": i}

        dist_from_camera = norm(p - ray_origin)
        if dist_from_camera > max_t:
            return {"status": "miss", "position": p, "distance": d, "steps": i}

        if dist_from_camera > lod_threshold:
            current_max_steps = 50
            current_epsilon = 0.01
            current_relaxation = 1.2

        step_size = d * current_relaxation
        p = p + step_size * ray_direction
        i += 1

    return {"status": "miss", "position": p, "distance": d, "steps": i}
```

## Subtopics

### [Subsurface Scattering Approximation via Local Thickness](1946-subsurface-scattering-approximation-via-local-thickness.md)
This method approximates subsurface scattering by computing the local thickness of a surface along random inward hemispherical directions, then using the thickness to modulate a simplified subsurface scattering lighting term. It differs from sibling methods like [Aggressive Ray Marching with SDF](2326-aggressive-ray-marching-with-sdf.md) and [SDF-Accelerated Volumetric Ray Marching](3681-sdf-accelerated-volumetric-ray-marching.md) by performing a per-pixel thickness probe rather than global acceleration or volumetric integration.

### [Coverage Search](2534-coverage-search.md)
Coverage Search is a distance-field ray marching algorithm designed to determine ray hit or miss status in fewer iterations than standard sphere tracing by using a stack to manage coverage spans along the ray.

### [SDF-Accelerated Volumetric Ray Marching](3681-sdf-accelerated-volumetric-ray-marching.md)
SDF-Accelerated Volumetric Ray Marching is a technique to accelerate volumetric ray marching by using a Signed Distance Field (SDF) to skip large empty spaces. The SDF stores the distance to the nearest surface of the volume, allowing the ray to advance by that distance in empty space without missing intersections. Unlike uniform sampling, this method spends samples only where clouds exist, avoiding expensive calculations for empty space. It solves the problem of wasting GPU cycles calculating zero-value samples in sparse cloud volumes, which previously led to 'soft, undefined volumes' or 'horrible banding/noisy output' if sample counts were low.

### [Adaptive SDF Ray Marching with Cell Acceleration](3714-adaptive-sdf-ray-marching-with-cell-acceleration.md)
This method renders signed distance field (SDF) scenes by marching a ray through the field using an acceleration structure to skip empty space, adaptive step sizing, and sign-change detection for surface refinement. It differs from standard sphere tracing by integrating a spatial acceleration structure that provides lower bounds on distance, allowing larger steps in empty regions while maintaining precision near surfaces.

### [SDF Ray Marching with Eikonal Correction](4598-sdf-ray-marching-with-eikonal-correction.md)
This method marches a ray through a Signed Distance Field (SDF) to find surface intersections while applying a correction factor to counteract distance elongation along non-cardinal directions caused by the Eikonal equation. It sets itself apart from standard SDF ray marching by explicitly scaling step sizes based on ray direction to prevent overshooting and jitter.

### [Ray Marching with SDFs and Soft Accumulation](5001-ray-marching-with-sdfs-and-soft-accumulation.md)
A rendering technique for hair-thin geometry (such as jellyfish tentacles) that prevents flickering by replacing hard surface intersection with soft accumulation. Instead of stopping at the first hit, each ray march step adds a contribution based on the distance to the surface, fading in smoothly via an exponential falloff. This sets it apart from standard SDF ray marching, which typically terminates on hard intersection, and from [Aggressive Ray Marching with SDF](2326-aggressive-ray-marching-with-sdf.md), which focuses on step size optimization rather than anti-aliasing thin strands.

### [Pre-marched Shadow and Ambient Occlusion Baking](5490-pre-marched-shadow-and-ambient-occlusion-baking.md)
This method improves visual fidelity and performance in static volumetric rendering by pre-calculating shadow and ambient occlusion data into the volume texture. It leverages the static nature of the cloud volume to bake directional shadow rays and ambient attenuation, allowing for dynamic lighting changes (e.g., time-of-day) without runtime ray-marching costs for shadows. It sets itself apart from runtime shadow calculation by using a single texture lookup to match cloud geometry perfectly, and from static lighting by preserving volumetric shadow depth.

### [SDF Texture Baking for Ray Marching](10616-sdf-texture-baking-for-ray-marching.md)
This method optimizes cloud raymarching by baking a low-resolution 3D Signed Distance Field (SDF) texture that acts as a conservative proxy for the analytical cloud SDF. It allows the marching loop to skip empty space conservatively before falling back to analytical evaluations inside active cells. Unlike sibling methods that modify the ray step size or accumulation logic directly, this approach offloads the distance estimation to a pre-computed texture lookup, reducing the computational cost of the analytical SDF evaluation during the main rendering pass.

### [Squared Distance Field Optimization](13350-squared-distance-field-optimization.md)
Squared Distance Field Optimization is a technique to avoid the computational cost of square root operations in Signed Distance Field (SDF) raymarching by using squared distances for sphere comparisons, leveraging the monotonicity of the squaring function. It sets itself apart from standard SDF ray marching by replacing Euclidean distance metrics with squared Euclidean metrics for specific primitives (typically spheres) to eliminate `sqrt` calls, which are often expensive on GPU architectures.

### MMX Tri-linear Interpolation
Using MMX instruction set extensions to exploit instruction-level parallelism for tri-linear interpolation, executing multiple low-resolution fixed-point operations in parallel [S3]. Use four MMX instructions: `PMULHW`, `PMULLW`, `PMADDWD`, and `PSUBW` to create a tri-linear interpolation version taking only 37 instructions [S3]. Performance on Pentium-II does not improve and may worsen compared to non-MMX version [S3]. On Pentium-II, MMX provides 0% performance improvement over non-MMX integer version; on Pentium, it provides 60-80% faster performance [S3].

### Symmetry Optimization for SDF Evaluation
Evaluate only a subset of primitives based on object symmetry to reduce computational cost [S4, unofficial]. For example, evaluate only 4 gear pieces instead of 18, and within each gear, evaluate only a single tooth/dent instead of 12 [S4, unofficial]. Used in the 'Sphere Gears' Shadertoy example (2019) as an optimization exercise [S4, unofficial].

### Ray Differentials for Texture Filtering
A technique using ray differentials to do proper texture filtering in a raymarching context [S4, unofficial]. Used in the 'Arlo' Shadertoy example (2015) for procedural modeling [S4, unofficial].

### Ray Differentials for Antialiasing
A technique to antialias screen-space edges of raymarched distance fields by estimating how much of the pixel footprint (pixel frustum) intersects the geometry using ray differentials [S4, unofficial]. Compute partial coverage per near-intersection and composite them front to back to give a correct smooth image without edge pixelization [S4, unofficial]. Used in the 'Antialias, sort of' Shadertoy example (2014) [S4, unofficial].

## Operating characteristics
- **Time Complexity**: Varies by optimization [S1, unofficial][S2, unofficial]. Standard sphere tracing is $O(N)$ where $N$ is the number of steps [G]. Bounding volume early-outs and LOD reduce the average $N$ for distant or complex scenes [S2, unofficial]. MMX interpolation reduces instruction count per voxel sample [S3].
- **Memory Complexity**: Minimal additional memory for bounding volumes and ray differentials [G]. SDF texture baking requires storing a 3D texture [S1, unofficial].
- **Measured Performance**: On a 300-MHz Pentium-II, replacing floating-point with integer arithmetic provided 4-6x speedup, while MMX provided 0% improvement on Pentium-II but 60-80% on Pentium [S3]. Hand-coded address generation improved performance by up to 15% [S3].
- **Strengths**: Significant frame rate improvements in real-time rendering, especially at high resolutions or with complex scenes [S1, unofficial]. Simple to implement for bounding volumes and LOD [S2, unofficial].
- **Limitations**: Over-relaxation can cause visual artifacts [S1, unofficial]. MMX optimization is hardware-specific and obsolete [S3].
- **When to Use**: Real-time rendering where frame rate is critical [S1, unofficial]. Use bounding volumes for complex sub-scenes [S2, unofficial]. Use LOD for distant objects [S1, unofficial]. Use resolution scaling for high-resolution displays [S2, unofficial].
- **When Not to Use**: When visual precision is paramount (avoid over-relaxation) [S1, unofficial]. When targeting modern GPUs where MMX is irrelevant [S3]. When the scene is uniformly complex with no distant parts (LOD benefits are minimal) [S1, unofficial].

## Background
The techniques described originate from various sources in the real-time rendering community, including Shadertoy examples and academic papers on volume rendering [S1, unofficial][S2, unofficial][S3][S4, unofficial]. Sphere tracing was introduced by John C. Hart in 1996 [S2, unofficial]. The specific optimizations like bounding volume early-outs, LOD, and over-relaxation are commonly cited in online tutorials and unofficial guides [S1, unofficial][S2, unofficial]. MMX optimizations were explored in the early 2000s for CPU-based volume rendering [S3]. Ray differentials for antialiasing and filtering were demonstrated in Shadertoy examples from 2014-2015 [S4, unofficial].

## Sources
[S1] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
[S2] Ray Marching and Signed Distance Functions: Sphere Tracing..., https://www.mysimulator.uk/articles/ray-marching/, fetched 2026-10-29 (unofficial)
[S3] I/O-Conscious Volume Rendering, https://doi.org/10.2312/vissym/vissym01/263-272, fetched 2026-10-26
[S4] Raymarching Distance Fields, https://iquilezles.org/articles/raymarchingdf/, fetched 2026-10-27 (unofficial)
