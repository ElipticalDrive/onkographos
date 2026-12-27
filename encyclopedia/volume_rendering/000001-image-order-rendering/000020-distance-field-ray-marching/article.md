# Distance-field ray marching

Also called: Sphere tracing, SDF ray marching, ray marching with distance estimators

## Overview
Distance-field ray marching is a rendering technique that finds surface intersections by iteratively stepping along a viewing ray, using a Signed Distance Function (SDF) to determine the step size [S1, S2, S11, unofficial]. It solves the problem of rendering complex, procedural, or implicit geometry without explicit triangle meshes by guaranteeing that the ray never penetrates a surface, as the step size is bounded by the distance to the nearest object [S12, unofficial][S33]. It sets itself apart from fixed-step ray marching by adapting the step size to the local geometry, allowing for faster convergence in empty space and higher precision near surfaces [S32, S52, unofficial].

## Shared principles
The method relies on a scene representation defined by a Signed Distance Function $f: \mathbb{R}^3 \to \mathbb{R}$, which maps any point $\mathbf{p}$ to the signed distance to the nearest surface [S1, S43, unofficial]. The sign is negative inside the object, positive outside, and zero exactly on the surface [S44, unofficial]. For the marching algorithm to be safe (i.e., not overshoot a surface), the SDF value itself acts as a lower bound on the distance to any surface, allowing the ray to advance by exactly $f(\mathbf{p})$ without clipping [S12, unofficial][S59, unofficial].

The core algorithm proceeds as follows for each pixel:
1.  **Ray Initialization**: Define a ray $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the normalized direction vector [S1, S11, unofficial]. Initialize the accumulated distance $t = 0$ [S1, S32, unofficial].
2.  **Iteration**: In a loop with a maximum iteration count $N_{max}$ or maximum distance $t_{max}$:
    a.  **Evaluation**: Compute the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [S1, S42, unofficial]. Evaluate the scene SDF at $\mathbf{p}$ to get the distance $d = f(\mathbf{p})$ [S1, S42, unofficial]. If the scene is composed of multiple primitives, $f(\mathbf{p})$ is typically the minimum of the individual SDFs (union) [S1, S12, unofficial].
    b.  **Termination Check**: If $d < \epsilon$ (where $\epsilon$ is a small convergence threshold, e.g., $0.001$), the ray has hit the surface [S1, S42, unofficial]. The intersection point is $\mathbf{p}$ and the distance is $t$ [S1, S42, unofficial]. If $t \ge t_{max}$, the ray has escaped the scene without hitting anything [S1, S42, unofficial].
    c.  **Advancement**: Advance the ray by the step size, clamping negative distances to $\epsilon$ to prevent stepping backwards or infinite loops: $t \leftarrow t + \max(d, \epsilon)$ [S1, S24, unofficial].
3.  **Shading**: If a hit is detected, compute the surface normal $\mathbf{n}$ at $\mathbf{p}$ and apply a lighting model [S1, S47, unofficial]. The normal is typically estimated using central finite differences:
    $$
    \mathbf{n} = \frac{\nabla f(\mathbf{p})}{\|\nabla f(\mathbf{p})\|} \approx \frac{1}{h} \begin{bmatrix} f(\mathbf{p} + h\mathbf{e}_x) - f(\mathbf{p} - h\mathbf{e}_x) \\ f(\mathbf{p} + h\mathbf{e}_y) - f(\mathbf{p} - h\mathbf{e}_y) \\ f(\mathbf{p} + h\mathbf{e}_z) - f(\mathbf{p} - h\mathbf{e}_z) \end{bmatrix}
    $$
    where $h$ is a small offset (e.g., $0.0001$) [S47, S53, unofficial].

The scene SDF can be constructed using Boolean operations: union is $\min(f, g)$, intersection is $\max(f, g)$, and subtraction is $\max(-f, g)$ [S1, S43, unofficial]. Domain transformations (rotation, translation, scaling) are applied to the query point $\mathbf{p}$ before evaluation [S1, S34, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sphere_trace(ray_origin, ray_direction, sdf_function, max_steps, max_dist, epsilon):
    t = 0.0
    for i in range(max_steps):
        if t > max_dist:
            return None  # Escaped
        p = ray_origin + ray_direction * t
        d = sdf_function(p)
        if d < epsilon:
            return p, t  # Hit
        t += max(d, epsilon)  # Clamp step to epsilon to prevent stepping backwards
    return None  # Max steps reached
```

## Subtopics

### [Sphere Tracing and Step Rules](9643-sphere-tracing-and-step-rules.md)
The fundamental algorithm that advances the ray by the SDF value, ensuring safe steps due to the Lipschitz condition. Choose this for standard implicit surface rendering.

### [Raymarched SDF Volume Rendering](3663-raymarched-sdf-volume-rendering.md)
Extends sphere tracing to render volumetric data (density/opacity) stored in 3D textures or procedural fields, rather than just surfaces. Choose this for fog, clouds, or medical volumes.

### [Fixed Step Ray Marching](3136-fixed-step-ray-marching.md)
Uses a constant step size instead of the SDF value. Choose this when SDF evaluation is too expensive or for simple heightfields, but expect slower convergence and potential aliasing.

### [Raymarching with Depth Buffer Occlusion](1880-raymarching-with-depth-buffer-occlusion.md)
Integrates SDF ray marching with rasterized geometry by using the depth buffer to terminate the march early. Choose this for hybrid scenes with both meshes and SDFs.

### [SDF Depth Buffer Integration](1955-sdf-depth-buffer-integration.md)
Explicitly writes the SDF hit depth to the depth buffer to ensure correct occlusion of other objects. Choose this when SDF objects need to occlude rasterized geometry.

### [Acceleration and Optimization](6222-acceleration-and-optimization.md)
Techniques to reduce SDF evaluations, such as spatial coherence or beam optimization. Choose this for complex scenes with many primitives.

### [Interval Raymarching](13020-interval-raymarching.md)
Uses interval arithmetic to evaluate the SDF over a range of the ray, accelerating convergence. Choose this for scenes with high-frequency details or when linear convergence is too slow.

### [SDF Normal Estimation via Finite Differences](4619-sdf-normal-estimation-via-finite-differences.md)
Computes surface normals numerically from the SDF. Choose this when analytic normals are unavailable.

### [Antialiasing (AA)](4802-antialiasing-aa.md)
Techniques to prevent moiré and jagged edges in procedural SDF rendering. Choose this for high-quality output or low-resolution displays.

### [Neural and Implicit Representations](15012-neural-and-implicit-representations.md)
Uses neural networks (MLPs) to define the SDF or density field. Choose this for learned implicit representations like NeRF or SDF-Surfels.

### [Procedural and Mathematical Surfaces](13400-procedural-and-mathematical-surfaces.md)
Defines geometry using analytical functions (e.g., fractals, torus knots). Choose this for infinite-detail procedural art.

### [Hybrid Sphere Tracing and Ray Tracing](23793-hybrid-sphere-tracing-and-ray-tracing.md)
Combines sphere tracing with exact ray tracing for primitives with closed-form intersections. Choose this for mixed scenes with both simple primitives and complex SDFs.

### [Trace-based SDF Rendering](10785-trace-based-sdf-rendering.md)
Traces rays through sparse voxel models using SDFs to determine hit depth and retrieve color from spherical harmonic coefficients. Choose this for large-scale sparse voxel worlds.

### [Dynamic SDF Ray Marching with Structured Buffers](7434-dynamic-sdf-ray-marching-with-structured-buffers.md)
Streams object data from CPU to GPU for dynamic scenes. Choose this for animated SDF objects.

### [Pyramid Recursive Ray Marching](3802-pyramid-recursive-ray-marching.md)
Multi-scale rendering that refines depth and SDF samples from low to high resolution. Choose this for efficient large-scale rendering.

### [Spherical Volume Voxel Traversal](3877-spherical-volume-voxel-traversal.md)
Traces rays over spherical voxel grids. Choose this for spherical coordinate-based volumes.

### [Surface Point Sampling for SDFs](2708-surface-point-sampling-for-sdfs.md)
Generates geometric samples from SDFs for rendering or training. Choose this for data extraction or neural training.

### [Chamfer-L1 Distance Computation](2752-chamfer-l1-distance-computation.md)
Estimates Chamfer distance using sphere tracing for implicit surface evaluation. Choose this for training implicit surfaces.

### [Deformation and Transformation Handling](3850-deformation-and-transformation-handling.md)
Applies spatial transformations to SDFs during rendering. Choose this for animated or deforming SDF objects.

### [Sphere Tracing with Composite SDF and Adaptive Sampling](3867-sphere-tracing-with-composite-sdf-and-adaptive-sampling.md)
Renders composite scenes with adaptive sampling. Choose this for complex scenes with varying detail.

### [Real-time Reflection of Clouds](2398-real-time-reflection-of-clouds.md)
Ray marches reflection surfaces for volumetric clouds. Choose this for cloud reflections.

### [Volume Ray Marching with Temporal Accumulation](4804-volume-ray-marching-with-temporal-accumulation.md)
Stabilizes noisy volume rendering with temporal blending. Choose this for real-time volumetric effects.

### [Out-of-core brick-based volume rendering](6288-out-of-core-brick-based-volume-rendering.md)
Renders large volumes by streaming bricks. Choose this for datasets exceeding GPU memory.

### [RBF Particle Volume Path Tracing](9641-rbf-particle-volume-path-tracing.md)
Renders particle data using RBFs and path tracing. Choose this for particle-based volumes.

### [Gridhopping](10027-gridhopping.md)
Transforms SDBs to meshes using sphere tracing and Marching Cubes. Choose this for mesh generation from SDFs.

### [Oblique Slice Pixelization](24072-oblique-slice-pixelization.md)
Projects 3D data onto arbitrary planes. Choose this for visualization of simulation data.

### [Neural Normal Mapping](24494-neural-normal-mapping.md)
Computes normals from fine neural SDFs. Choose this for high-frequency detail transfer.

### [Long-range Ray Marched Fog](22792-long-range-ray-marched-fog.md)
Computes fog beyond local buffers. Choose this for large-scale atmospheric effects.

### [SDFPerf Raymarching Shader](16929-sdfperf-raymarching-shader.md)
Generates shaders from node-based SDF graphs. Choose this for rapid prototyping of SDF scenes.

### [L-Tracing](18920-l-tracing.md)
Estimates light visibility using binary sphere tracing. Choose this for efficient shadowing in neural rendering.

### [Lighting, Shading, and Visualization](21347-lighting-shading-and-visualization.md)
Defines photometric evaluation for SDFs. Choose this for realistic lighting.

### [Voxel DDA Raymarching with Midpoint Interpolation](14663-voxel-dda-raymarching-with-midpoint-interpolation.md)
Intersects rays with smooth heightfields. Choose this for terrain rendering.

### ST-Fallback Focus Sphere
An alternative focus+context visualization used when WebGL2 image2D/atomic_uint support is unavailable (e.g., SwiftShader, sandboxed environments) [S65, unofficial]. It modulates the per-sample alpha of a ray-march shader using a focus sphere kernel [S65, unofficial]. It initializes the sphere center to the mesh bounding box center and the radius to 25% of the smallest bounding box dimension [S65, unofficial]. Interaction allows dragging the sphere center in world space using camera right/up vectors scaled by `worldPerPixel` [S65, unofficial]. The focus mask is computed as `focusMask = pow(clamp(distance(p, sphereCenter) / sphereRadius, 0, 1), 4.0)` and multiplied by the per-sample alpha [S65, unofficial].

### Blinn Soft Objects Ray Tracing
A method to ray trace Blinn soft objects with constant radius by applying sphere-tracing after performing a mapping that allows computing a signed distance approximation to the density field [S66].

### Tri-planar procedural materials
Applies world-projected rgb-multiplier textures with a shared micro-grain layer, continuous across voxel boundaries [S67, unofficial]. Generates natural strata-and-crack stone, clumpy dirt with pebbles, wind-rippled sand, drifted sparkling snow, per-species bark, streaked ice, ore veins, pulsing lava crust cracks and ribbed spiny cactus [S67, unofficial].

### Augmented Sphere Tracing
A pipeline for rendering mega-scale periodic shell-lattice structures that combines hybrid implicit lattice and mesh shell representations, using an augmented tracing distance query to avoid costly SDF calculations [S68, abstract only, unofficial]. It leverages lattice periodicity for efficiency by employing a local tracing distance query within a single cell [S68, abstract only, unofficial].

### Sphere Tracing Step-Count Heatmap
A raymarching debug overlay that color-codes each pixel based on the number of sphere tracing iterations required to reach the surface, visualized with a Turbo/Viridis colormap [S69, unofficial]. It maps step count 1–12 to cobalt/emerald colors, 13–30 to cyan/yellow colors, and 31–64 to orange/magenta colors [S69, unofficial]. It renders a chain of 5 translucent Marching Spheres along a demonstration ray converging toward the target geometry [S69, unofficial].

### WebGL2 Sphere Tracing Renderer
Rendering of the 3D distance texture using WebGL2 sphere tracing [S70, unofficial]. Includes soft shadows, ambient occlusion, snow line, fog, and an SDF inspector [S70, unofficial]. Uses a 3D R32F texture format [S70, unofficial]. Inspector features include clip plane, distance contours, and voxel grid view [S70, unofficial].

### Sphere Tracing with Surface Offset
Finds intersection points along rays by iteratively stepping through an implicit surface, then offsets points slightly outward to ensure they lie on the exterior [S7, unofficial]. It computes near/far bounds from sphere radius, iterates up to 50 times to find depth and points, applies an intersect mask, and offsets hit points by `2e-3` along the normalized ray direction to prevent inside-surface sampling [S7, unofficial].

### Structure-Aware NeRF Rendering with Sphere Tracing
A rendering strategy where the NDF guides the NeRF's sampling process using adaptive sphere tracing to concentrate samples on surfaces, leveraging the learned NDF for structure-aware training [S71]. It uses the NDF to perform sphere tracing to determine sample points on the surface and converts the NDF density field to a volume rendering density field using a spatial-varying scale SDF-to-density transformation [S71].

### AABB Raycast Renderer
A rendering technique that renders voxel chunks using raycasting within their bounding boxes instead of generating geometry, used to optimize far-away rendering while avoiding expensive acceleration structure baking [S72, unofficial]. It splits the world into 16x16x16 chunks, calculates a minimal AABB for each, and draws each chunk's AABB using 6 front-facing triangles [S72, unofficial]. In the fragment shader, it performs raycasting within the voxels of the chunk by sampling each voxel along the ray path until a hit is reached or the AABB is exited [S72, unofficial]. It draws chunks from near-to-far to allow GPUs to skip fragment shader execution for hidden chunks [S72, unofficial]. Performance degrades significantly for close-up geometry because each voxel appears larger, resulting in more expensive fragments per voxel [S72, unofficial]. It differs from standard raymarching by restricting the raycast to the small AABB of a chunk and using a non-smart linear sampling approach, making it feasible for small volumes without complex acceleration structures [S72, unofficial]. Used in the 'myricube' project by akeley98 [S72, unofficial].

## Background
Distance-field ray marching, often referred to as sphere tracing, was popularized by Evan Hart in 2003 [S12, unofficial][S33]. The technique is based on the geometric property of Signed Distance Functions that the distance to the nearest surface provides a safe lower bound for the step size, ensuring that the ray never intersects a surface it has not yet detected [S33]. This allows for efficient rendering of complex implicit surfaces, including fractals like Mandelbulbs [S39, unofficial] and quaternion Julia sets [S8, unofficial], and procedural geometry defined by Boolean operations [S1, S43, unofficial]. The method has become a staple in real-time graphics for its ability to render high-detail geometry without explicit meshes, enabling features like soft shadows and ambient occlusion with minimal additional cost [S1, S35, unofficial]. It is widely used in shader programming, particularly in GLSL-based environments, and has been extended to neural rendering and volumetric visualization [S3, S15, unofficial][S71].

## Sources
[S1] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S2] Show HN: Iridescent crystal with raymarching and signed distance fields, https://varun.ca/ray-march-sdf/, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S7] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S8] larsbrinkhoff/glsl-sphere-tracing, https://github.com/larsbrinkhoff/glsl-sphere-tracing, fetched 2026-10-26 (unofficial)
[S11] AustinGoodman/non-linear-sphere-tracing, https://github.com/AustinGoodman/non-linear-sphere-tracing, fetched 2026-10-26 (unofficial)
[S12] gqvz/SphereTracing, https://github.com/gqvz/SphereTracing, fetched 2026-10-26 (unofficial)
[S15] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S24] ChadMcKinney/Dirac-Sea-Engine, https://github.com/ChadMcKinney/Dirac-Sea-Engine, fetched 2026-10-26 (unofficial)
[S32] Ray Marching: Signed Distance Fields, Sphere Tracing, and SDF Shading, https://tutorials.tektite.studio/ray-marching/, fetched 2026-10-27 (unofficial)
[S33] (PDF) Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S34] Sphere Tracing Basics | ronja-tutorials/ShaderTutorials | DeepWiki, https://deepwiki.com/ronja-tutorials/ShaderTutorials/5.1-sphere-tracing-basics, fetched 2026-10-27 (unofficial)
[S35] EmmetOT/SignedDistanceFun, https://github.com/EmmetOT/SignedDistanceFun, fetched 2026-10-27 (unofficial)
[S39] P41NT/CUDA_Raymarcher, https://github.com/P41NT/CUDA_Raymarcher, fetched 2026-10-27 (unofficial)
[S42] An Introduction to Raymarching - Maxime Garcia, https://typhomnt.github.io/teaching/ray_tracing/raymarching_intro/, fetched 2026-10-27 (unofficial)
[S43] PDF COS 426 Final Project Writeup Raymarching with Signed Distance Fields, https://jbaum98.github.io/cos426_final_project/writeup.pdf, fetched 2026-10-27 (unofficial)
[S44] Ray Marching - Rendering Without Triangles Using Distance Fields | KipuHub, https://www.kipuhub.com/en/article/ray-marching, fetched 2026-10-27 (unofficial)
[S47] desttinghim/kha-sdf, https://github.com/desttinghim/kha-sdf, fetched 2026-10-27 (unofficial)
[S52] AshMagorian/RayMarching, https://github.com/AshMagorian/RayMarching, fetched 2026-10-27 (unofficial)
[S53] Dionysos199/Ray-marching, https://github.com/Dionysos199/Ray-marching, fetched 2026-10-27 (unofficial)
[S59] Ray Marching and Signed Distance Functions: Sphere Tracing..., https://www.mysimulator.uk/articles/ray-marching/, fetched 2026-10-29 (unofficial)
[S65] Amory0709/geresim-spike, https://github.com/Amory0709/geresim-spike, fetched 2026-10-27 (unofficial)
[S66] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26
[S67] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S68] Enhanced Sphere Tracing | Request PDF - ResearchGate, https://www.researchgate.net/publication/265020476_Enhanced_Sphere_Tracing, fetched 2026-11-03 (abstract only, unofficial)
[S69] feat(sdf-wizard): [W] 20-Second SDF X-Ray & Measurement Wizard (uDebugVizMode 1..5 + live caliper), https://github.com/bourkefloyd/gemini-4-argon-sfhackathon-2026/pull/23, fetched 2026-10-26 (unofficial)
[S70] Frontier: SDF terrain generator — multifractal mountain + SDF-native hydraulic erosion + SAT maps, https://github.com/eosclient0001-rgb/Frontier/pull/2, fetched 2026-10-26 (unofficial)
[S71] Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems, https://arxiv.org/abs/2409.05310v1, fetched 2026-10-26
[S72] all voxel rendering techniques : r/VoxelGameDev, https://www.reddit.com/r/VoxelGameDev/comments/11az6wm/all_voxel_rendering_techniques/, fetched 2026-10-28 (unofficial)
