# Distance-field ray marching

Also called: Sphere tracing, SDF raymarching, distance field rendering

## Overview
Distance-field ray marching is a rendering technique that finds surface intersections by marching along rays in steps, using a distance field (signed distance function) to determine step size, allowing for approximate intersection detection without explicit mesh geometry [S1, S2, S11, unofficial]. It solves the problem of rendering complex, procedural, or fractal geometry by casting rays through a scene defined by implicit surfaces, where the SDF value at each point dictates a safe, conservative step size [S12, S34, unofficial]. Unlike fixed-step methods, it adapts step size to local geometry, guaranteeing no surface is missed provided the SDF satisfies the Lipschitz condition [S33][S43, unofficial].

## Shared principles
The core mechanism is an iterative loop that advances a ray $r(t) = \mathbf{o} + t\mathbf{d}$ along its direction $\mathbf{d}$ by a step size determined by the Signed Distance Function (SDF) $f(\mathbf{p})$ evaluated at the current position [S1, S12, S42, unofficial].

1.  **Initialization**: The ray is defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$ [S44, unofficial]. The accumulated distance $t$ is initialized to 0 (or a near-plane value) [S1, S42, unofficial].
2.  **Evaluation**: At the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$, the SDF is evaluated: $d = f(\mathbf{p})$ [S1, S42, unofficial]. The SDF returns the signed distance to the nearest surface; positive values indicate outside, negative inside, and zero on the surface [S3, S44, unofficial].
3.  **Stepping**: The ray is advanced by the distance $d$: $t \leftarrow t + d$ [S1, S42, unofficial]. This step size is "safe" because, by definition of the distance field, no geometry exists within distance $d$ of $\mathbf{p}$, preventing the ray from passing through a surface without detection [S12, unofficial][S33].
4.  **Termination**: The loop continues until one of the following conditions is met:
    *   **Hit**: $d < \epsilon$ (where $\epsilon$ is a small convergence threshold, e.g., 0.001) [S1, S42, unofficial].
    *   **Max Steps**: The iteration count exceeds a predefined limit [S1, S42, unofficial].
    *   **Max Distance**: The accumulated distance $t$ exceeds a maximum bound $t_{\text{max}}$ [S1, S42, unofficial].

The SDF function $f: \mathbb{R}^3 \to \mathbb{R}$ must satisfy the Lipschitz condition with constant 1, ensuring that $|f(\mathbf{p}_1) - f(\mathbf{p}_2)| \le \|\mathbf{p}_1 - \mathbf{p}_2\|$ [G]. This guarantees that $f(\mathbf{p})$ is a safe lower bound on the distance to the surface [S33].

Pseudocode for the core sphere tracing loop:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sphere_trace(ray_origin, ray_direction, sdf_function, max_steps=64, max_dist=100.0, epsilon=0.001):
    """
    Performs sphere tracing to find the intersection of a ray with an SDF surface.
    
    Args:
        ray_origin (vec3): The starting point of the ray.
        ray_direction (vec3): The normalized direction of the ray.
        sdf_function (callable): A function f(p) returning the signed distance to the nearest surface.
        max_steps (int): Maximum number of iterations.
        max_dist (float): Maximum distance the ray can travel.
        epsilon (float): Convergence threshold for surface hit.
        
    Returns:
        tuple: (hit: bool, distance: float, normal: vec3)
    """
    t = 0.0
    normal = vec3(0.0, 0.0, 0.0)
    
    for i in range(max_steps):
        # 1. Evaluate current position
        p = ray_origin + ray_direction * t
        
        # 2. Query SDF
        dist = sdf_function(p)
        
        # 3. Advance ray before checking convergence to avoid undershoot
        t += dist
        
        # 4. Check for surface hit
        if dist < epsilon:
            # Hit detected
            # Normal estimation is typically done here via finite differences
            normal = estimate_normal(sdf_function, ray_origin + ray_direction * t)
            return True, t, normal
            
        # 5. Check bounds
        if t > max_dist:
            break
            
    return False, t, normal

def estimate_normal(sdf_function, p, h=0.0001):
    """
    Estimates the surface normal using central finite differences.
    """
    dx = sdf_function(p + vec3(h, 0, 0)) - sdf_function(p - vec3(h, 0, 0))
    dy = sdf_function(p + vec3(0, h, 0)) - sdf_function(p - vec3(0, h, 0))
    dz = sdf_function(p + vec3(0, 0, h)) - sdf_function(p - vec3(0, 0, h))
    return normalize(vec3(dx, dy, dz))
```

## Subtopics

### [Raymarching with Depth Buffer Occlusion](1880-raymarching-with-depth-buffer-occlusion.md)
This method integrates raymarched Signed Distance Field (SDF) objects with standard rasterized mesh geometry by using the scene's depth buffer to terminate the raymarching loop early. It solves the problem where raymarched objects, which lack inherent depth information in the depth buffer, would incorrectly occlude or be occluded by rasterized geometry. It requires access to the camera's depth buffer and the ability to reconstruct world-space ray directions.

### [SDF Depth Buffer Integration](1955-sdf-depth-buffer-integration.md)
SDF Depth Buffer Integration is a technique that explicitly writes the computed surface hit point's depth to the depth buffer (`SV_Depth`) during sphere tracing, ensuring that ray-marched Signed Distance Field (SDF) geometry correctly participates in depth testing and occludes other rasterized geometry. It extends standard sphere tracing by adding a dual-output fragment shader and specific render queue settings.

### [Real-time Reflection of Clouds](2398-real-time-reflection-of-clouds.md)
This method provides scene reflections for volumetric clouds by ray marching reflection surfaces using data from the Sky Light component. It addresses the limitation of standard Screen-Space Reflections (SSR), which can only reflect clouds currently visible within the screen space. It uses a panoramic cloud texture and parameters like `Reflection Sample Count Scale`.

### [Surface Point Sampling for SDFs](2708-surface-point-sampling-for-sdfs.md)
Surface Point Sampling for SDFs is a method for generating geometric samples and rendering implicit surfaces defined by Signed Distance Functions (SDFs). It solves the problem of efficiently locating surface intersections and extracting features for rendering or training by combining uniform ray casting with SDF evaluation to filter points near the zero-level set.

### [Chamfer-L1 Distance Computation](2752-chamfer-l1-distance-computation.md)
Chamfer-L1 Distance Computation estimates the Chamfer distance between a predicted implicit surface and a ground-truth mesh by sampling the surface via sphere tracing. It sets itself apart from discrete point-cloud methods by generating samples through continuous ray-marching through an SDF field, targeting a specific sample count (e.g., $N_{\text{target}} = 2^{17}$).

### [Fixed Step Ray Marching](3136-fixed-step-ray-marching.md)
Fixed Step Ray Marching is a direct volume rendering technique that integrates light transport through participating media (such as fog, clouds, or smoke) by sampling a density field at uniform intervals along a camera ray. It solves the problem of visualizing translucent volumes where adaptive SDF stepping is not applicable or desired, using parameters like `step_size`, `absorption`, and `max_steps`.

### [Raymarched SDF Volume Rendering](3663-raymarched-sdf-volume-rendering.md)
Raymarched SDF Volume Rendering is a technique for rendering 3D scenes defined by implicit surfaces (Signed Distance Fields) without explicit triangle meshes. It solves the problem of rendering complex, procedural, or fractal geometry by casting rays and evaluating the SDF, often combining sphere tracing with volume compositing for semi-transparent surfaces.

### [Pyramid Recursive Ray Marching](3802-pyramid-recursive-ray-marching.md)
Pyramid Recursive Ray Marching is a multi-scale rendering technique that initializes depth and Signed Distance Field (SDF) samples at low resolution and recursively upsamples them to higher resolutions to refine the result. It operates by dispatching between different marching strategies based on the scale, improving performance for large scenes.

### [Deformation and Transformation Handling](3850-deformation-and-transformation-handling.md)
This family of methods handles the application of spatial transformations (rigid, non-rigid, or scaling) to volume data or Signed Distance Fields (SDFs) during rendering or processing [G]. It solves the problem of rendering dynamic objects or animated volumes without the computational cost of regenerating the SDF data structure, typically by applying inverse transformations to the query point $\mathbf{p}$ before SDF evaluation.

### [Spherical Volume Voxel Traversal](3877-spherical-volume-voxel-traversal.md)
Spherical Volume Voxel Traversal is an algorithm that traces a ray over a spherical voxel grid, returning a vector of the spherical coordinate voxels traversed. It navigates the non-uniform spacing and angular dependencies of spherical coordinates by precomputing intersection parameters for radial, polar, and azimuthal sections.

### [SDF Normal Estimation via Finite Differences](4619-sdf-normal-estimation-via-finite-differences.md)
SDF Normal Estimation via Finite Differences computes the surface normal at a point on a Signed Distance Field (SDF) by numerically approximating the gradient of the distance function using finite differences. It solves the problem of obtaining lighting normals for implicit surfaces without explicit mesh normals, typically using central differences with a small offset $\epsilon$.

### [Antialiasing (AA)](4802-antialiasing-aa.md)
Antialiasing (AA) in distance-field ray marching and procedural rendering prevents moiré artifacts from high-frequency noise octaves and jagged edges from discrete voxel rotations at low resolutions or distances. It distinguishes itself from standard supersampling by integrating the SDF evaluation over the pixel footprint or using ray differentials to adjust the step size.

### [Volume Ray Marching with Temporal Accumulation](4804-volume-ray-marching-with-temporal-accumulation.md)
Volume Ray Marching with Temporal Accumulation is a real-time rendering technique that integrates the Radiative Transfer Equation (RTE) through a 3D density field using fixed-step ray marching, stabilized by blending the current frame's result with a history texture. It distinguishes itself by reducing noise in volumetric rendering through temporal reprojection.

### [Acceleration and Optimization](6222-acceleration-and-optimization.md)
This family encompasses techniques that reduce the computational cost of distance-field ray marching by minimizing the number of Signed Distance Function (SDF) evaluations, skipping empty space, or parallelizing ray processing [G]. It addresses the primary bottleneck of sphere tracing: the iterative nature of the loop. Methods include spatial coherence exploitation, early termination, and interval arithmetic.

### [Out-of-core brick-based volume rendering](6288-out-of-core-brick-based-volume-rendering.md)
Out-of-core brick-based volume rendering is a technique for interactively rendering multi-gigabyte volumetric datasets within a fixed, modest GPU memory budget by decoupling logical 3D grid coordinates from physical GPU memory. It solves the problem of monolithic data loading, which exceeds VRAM, by streaming brick pyramids from storage.

### [Dynamic SDF Ray Marching with Structured Buffers](7434-dynamic-sdf-ray-marching-with-structured-buffers.md)
This method enables the rendering of dynamic, complex scenes using Signed Distance Fields (SDFs) by streaming object data from the CPU to the GPU in structured buffers, allowing for per-pixel evaluation of multiple objects without hardcoding the scene geometry in the shader. It extends standard sphere tracing by iterating through a dynamic list of object definitions.

### [RBF Particle Volume Path Tracing](9641-rbf-particle-volume-path-tracing.md)
RBF Particle Volume Path Tracing renders volumetric particle data by modeling the scene as a continuous scalar field composed of additive weighted radial basis functions (RBFs), specifically Gaussians. It solves the visual clutter and pathological BVH performance issues of overlapping splats by providing a smooth, continuous density field for ray marching.

### [Sphere Tracing and Step Rules](9643-sphere-tracing-and-step-rules.md)
Sphere tracing is an iterative ray marching algorithm that uses a Signed Distance Function (SDF) to determine a safe, conservative step size along a ray, guaranteeing that the ray never passes through a surface without detection. It solves the problem of robust surface intersection for implicit geometry, relying on the Lipschitz continuity of the SDF.

### [Gridhopping](10027-gridhopping.md)
Gridhopping is an algorithm for transforming a Signed Distance Bound (SDB) into a polygon mesh by combining sphere tracing (ray marching) with traditional polygonization techniques like Marching Cubes. It efficiently isolates the $O(N^2)$ cells containing the surface of a shape within an $N^3$ grid by casting rays parallel to the z-axis.

### [Trace-based SDF Rendering](10785-trace-based-sdf-rendering.md)
Trace-based SDF Rendering traces rays through a sparse voxel model using Signed Distance Fields (SDF) to determine hit depth and voxel ID, then retrieves color from the hit voxel's spherical harmonic (SH) coefficients. It differs from volume rendering by evaluating the distance function to find the exact intersection point on the sparse voxel geometry.

### [Interval Raymarching](13020-interval-raymarching.md)
Interval Raymarching is a technique for accelerating signed distance field (SDF) raymarching by evaluating the SDF over an interval of the ray using affine or interval arithmetic, rather than at a single point. It solves the problem of slow linear convergence in standard sphere tracing by bounding the SDF value over a step, allowing larger safe steps.

### [Procedural and Mathematical Surfaces](13400-procedural-and-mathematical-surfaces.md)
Procedural and Mathematical Surfaces define scene geometry using analytical functions rather than polygonal meshes or voxel grids, enabling infinite detail and compact memory usage [G]. This family solves the problem of representing complex, organic, or fractal geometry in ray marching by providing closed-form SDFs for primitives and CSG operations.

### [Voxel DDA Raymarching with Midpoint Interpolation](14663-voxel-dda-raymarching-with-midpoint-interpolation.md)
Voxel DDA Raymarching with Midpoint Interpolation is a ray-terrain intersection technique for smooth heightfields represented by voxel corner volumes. It computes surface heights at voxel midpoints from adjacent corner values and linearly interpolates the ray's intersection point along the voxel edges.

### [Neural and Implicit Representations](15012-neural-and-implicit-representations.md)
Neural and Implicit Representations replace explicit geometric data structures (meshes, voxels) with continuous functions parameterized by neural networks, typically Multi-Layer Perceptrons (MLPs). This family solves the resolution dependency of discrete representations by allowing arbitrary resolution SDF evaluation via neural inference during ray marching.

### [SDFPerf Raymarching Shader](16929-sdfperf-raymarching-shader.md)
The SDFPerf Raymarching Shader is a fragment shader generated from a node-based graph editor that constructs Signed Distance Functions (SDFs) using basic primitives, CSG operations, and domain manipulations. It differs from generic sphere tracing implementations by providing a specific, optimized evaluation pipeline for procedurally generated scenes.

### [L-Tracing](18920-l-tracing.md)
L-Tracing is a method for estimating light visibility on neural implicit surfaces by replacing continuous volumetric integration with binary sphere tracing. It computes whether a light path is occluded by a solid surface using the Signed Distance Function (SDF), producing binary visibility values for efficient shading.

### [Lighting, Shading, and Visualization](21347-lighting-shading-and-visualization.md)
This family defines the photometric evaluation of scenes rendered via Signed Distance Fields (SDFs) and related implicit representations [G]. It solves the problem of determining the color and illumination of a surface or volume point once its geometric position has been identified by a traversal algorithm, often using normal estimation from the SDF gradient.

### [Long-range Ray Marched Fog](22792-long-range-ray-marched-fog.md)
Long-range Ray Marched Fog computes volumetric fog and clouds at distances beyond local volume-based buffers (e.g., froxel buffers) by ray marching through a simplified density field. It addresses the performance cost of evaluating complex local lights and numerous fog volumes at long ranges by using a separate, optimized ray marching pass.

### [Hybrid Sphere Tracing and Ray Tracing](23793-hybrid-sphere-tracing-and-ray-tracing.md)
Hybrid sphere tracing and ray tracing is a rendering technique that accelerates Signed Distance Function (SDF) evaluation by using exact ray tracing for primitives with closed-form intersections or BVH traversability, while falling back to sphere tracing for sub-expressions lacking a ray form, such as CSG operations or domain deformations.

### [Oblique Slice Pixelization](24072-oblique-slice-pixelization.md)
Oblique slice pixelization generates 2D images from 3D simulation data by projecting data points onto an arbitrarily oriented image plane. It ensures correct cell placement by checking for intersection with the image plane rather than assuming axis-aligned alignment, often used in conjunction with ray marching for volume visualization.

### [Neural Normal Mapping](24494-neural-normal-mapping.md)
Neural normal mapping is a technique for computing smooth surface normals for a coarse surface $S$ by evaluating the gradient of a finer, nested neural Signed Distance Function (SDF) $f_\theta$ at points on $S$. It solves the problem of transferring high-frequency geometric detail from a high-resolution neural implicit representation to a lower-resolution mesh.

### ST-Fallback Focus Sphere
An alternative focus+context visualization used when WebGL2 image2D/atomic_uint support is unavailable (e.g., SwiftShader, sandboxed environments) [S65, unofficial]. It modulates the per-sample alpha of a ray-march shader using a focus sphere kernel [S65, unofficial].
*   **Step**: Initialize sphere center to mesh bounding box center and radius to 25% of the smallest bounding box dimension. On pointer drag, update the sphere center in world space [S65, unofficial].
*   **Formula**: `focusT = clamp(distance(p, sphereCenter) / sphereRadius, 0, 1); focusMask = pow(focusT, 4.0); perSampleAlpha *= focusMask` [S65, unofficial].

### Blinn Soft Objects Ray Tracing
A method to ray trace Blinn soft objects with constant radius by applying sphere-tracing after performing a mapping that allows computing a signed distance approximation to the density field [S66].

### Tri-planar procedural materials
Applies world-projected rgb-multiplier textures with a shared micro-grain layer, continuous across voxel boundaries [S67, unofficial]. It generates natural strata-and-crack stone, clumpy dirt, wind-rippled sand, drifted sparkling snow, per-species bark, streaked ice, ore veins, pulsing lava crust cracks, and ribbed spiny cactus [S67, unofficial].

### Augmented Sphere Tracing
A pipeline for rendering mega-scale periodic shell-lattice structures that combines hybrid implicit lattice and mesh shell representations, using an augmented tracing distance query to avoid costly SDF calculations [S68, abstract only, unofficial]. It leverages lattice periodicity for efficiency by employing a local tracing distance query within a single cell [S68, abstract only, unofficial].

### Sphere Tracing Step-Count Heatmap
A raymarching debug overlay that color-codes each pixel based on the number of sphere tracing iterations required to reach the surface, visualized with a Turbo/Viridis colormap [S69, unofficial]. It maps step counts 1–12 to cobalt/emerald, 13–30 to cyan/yellow, and 31–64 to orange/magenta [S69, unofficial].

### WebGL2 Sphere Tracing Renderer
Rendering of the 3D distance texture using WebGL2 sphere tracing [S70, unofficial]. Includes soft shadows, ambient occlusion, snow line, fog, and an SDF inspector [S70, unofficial]. It uses a 3D R32F texture format and supports clip planes, distance contours, and voxel grid views [S70, unofficial].

### AABB Raycast Renderer
A rendering technique that renders voxel chunks using raycasting within their bounding boxes instead of generating geometry, used to optimize far-away rendering while avoiding expensive acceleration structure baking [S71, unofficial].
*   **Step**: Split the world into 16x16x16 chunks. Calculate a minimal Axis-Aligned Bounding Box (AABB) for each chunk. Draw each chunk's AABB using 6 front-facing triangles. In the fragment shader, perform raycasting within the voxels of the chunk by sampling each voxel along the ray path until a hit is reached or the AABB is exited. Draw chunks from near-to-far to allow GPUs to skip fragment shader execution for hidden chunks [S71, unofficial].
*   **Parameter**: Chunk size: 16x16x16 voxels [S71, unofficial].
*   **Pitfall**: Performance degrades significantly for close-up geometry because each voxel appears larger, resulting in more expensive fragments per voxel [S71, unofficial].
*   **Comparison**: Differs from standard raymarching by restricting the raycast to the small AABB of a chunk and using a non-smart linear sampling approach, making it feasible for small volumes without complex acceleration structures [S71, unofficial].
*   **Usage**: Used in the 'myricube' project by akeley98 [S71, unofficial].

## Background
The technique allows for the rendering of implicit surfaces defined by Signed Distance Functions (SDFs) without the need for explicit polygonal meshes [S1, S44, unofficial]. It is widely used in real-time ray marching shaders for procedural geometry, fractals (e.g., Mandelbulbs), and terrain rendering [S8, S49, unofficial]. The method has also been extended to neural rendering, where neural networks replace the analytical SDF functions, enabling the training of implicit representations from images [S3, S15, unofficial].

## Sources
[S1] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S2] Show HN: Iridescent crystal with raymarching and signed distance fields, https://varun.ca/ray-march-sdf/, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S5] Kobakat/VolumetricRayCasting, https://github.com/Kobakat/VolumetricRayCasting, fetched 2026-10-26 (unofficial)
[S7] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S8] larsbrinkhoff/glsl-sphere-tracing, https://github.com/larsbrinkhoff/glsl-sphere-tracing, fetched 2026-10-26 (unofficial)
[S11] AustinGoodman/non-linear-sphere-tracing, https://github.com/AustinGoodman/non-linear-sphere-tracing, fetched 2026-10-26 (unofficial)
[S12] gqvz/SphereTracing, https://github.com/gqvz/SphereTracing, fetched 2026-10-26 (unofficial)
[S15] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S16] Ray Marching and Signed Distance Functions, http://jamie-wong.com/2016/07/15/ray-marching-signed-distance-functions/, fetched 2026-10-26 (unofficial)
[S33] (PDF) Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S34] Sphere Tracing Basics | ronja-tutorials/ShaderTutorials | DeepWiki, https://deepwiki.com/ronja-tutorials/ShaderTutorials/5.1-sphere-tracing-basics, fetched 2026-10-27 (unofficial)
[S42] An Introduction to Raymarching - Maxime Garcia, https://typhomnt.github.io/teaching/ray_tracing/raymarching_intro/, fetched 2026-10-27 (unofficial)
[S43] PDF COS 426 Final Project Writeup Raymarching with Signed Distance Fields, https://jbaum98.github.io/cos426_final_project/writeup.pdf, fetched 2026-10-27 (unofficial)
[S44] Ray Marching - Rendering Without Triangles Using Distance Fields | KipuHub, https://www.kipuhub.com/en/article/ray-marching, fetched 2026-10-27 (unofficial)
[S49] xms0g/terrain, https://github.com/xms0g/terrain, fetched 2026-10-27 (unofficial)
[S50] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S53] Dionysos199/Ray-marching, https://github.com/Dionysos199/Ray-marching, fetched 2026-10-27 (unofficial)
[S54] A field guide to rendering: from triangles to Gaussians, https://www.4rknova.com/blog/2026/07/19/a-field-guide-to-rendering, fetched 2026-10-27 (unofficial)
[S55] Assets/043_SphereTracingBasics/SphereTracingBasics.shader, https://github.com/ronja-tutorials/ShaderTutorials/blob/31899f7b/Assets/043_SphereTracingBasics/SphereTracingBasics.shader, fetched 2026-10-27 (unofficial)
[S56] Assets/044_SphereTracingShading/SphereTracingShading.shader, https://github.com/ronja-tutorials/ShaderTutorials/blob/31899f7b/Assets/044_SphereTracingShading/SphereTracingShading.shader, fetched 2026-10-27 (unofficial)
[S65] Amory0709/geresim-spike, https://github.com/Amory0709/geresim-spike, fetched 2026-10-27 (unofficial)
[S66] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26
[S67] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S68] Enhanced Sphere Tracing | Request PDF - ResearchGate, https://www.researchgate.net/publication/265020476_Enhanced_Sphere_Tracing, fetched 2026-11-03 (abstract only, unofficial)
[S69] feat(sdf-wizard): [W] 20-Second SDF X-Ray & Measurement Wizard (uDebugVizMode 1..5 + live caliper), https://github.com/bourkefloyd/gemini-4-argon-sfhackathon-2026/pull/23, fetched 2026-10-26 (unofficial)
[S70] Frontier: SDF terrain generator — multifractal mountain + SDF-native hydraulic erosion + SAT maps, https://github.com/eosclient0001-rgb/Frontier/pull/2, fetched 2026-10-26 (unofficial)
[S71] all voxel rendering techniques : r/VoxelGameDev, https://www.reddit.com/r/VoxelGameDev/comments/11az6wm/all_voxel_rendering_techniques/, fetched 2026-10-28 (unofficial)
