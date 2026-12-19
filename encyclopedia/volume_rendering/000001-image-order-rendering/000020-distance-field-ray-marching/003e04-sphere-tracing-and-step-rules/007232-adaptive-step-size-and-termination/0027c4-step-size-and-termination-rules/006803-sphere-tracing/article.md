# Sphere Tracing

Also called: Basic Sphere Tracing, Hart's Sphere Tracing, SDF Sphere Tracing, SDF Tracing

## Overview
Sphere Tracing is an iterative ray-marching algorithm used to find the intersection of a ray with an implicit surface defined by a Signed Distance Function (SDF) or a Signed Distance Bound (SDB) [S2, unofficial][S4][S39, unofficial]. It solves the problem of rendering complex, analytic geometry without explicit polygonal meshes by stepping along a ray by a distance guaranteed not to penetrate the surface, ensuring convergence to the first intersection [S15, unofficial][S45]. It sets itself apart from [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md) by using the local distance field value to determine an adaptive, conservative step size, which allows for significantly larger steps in empty space and smaller steps near surfaces, thereby reducing the total number of function evaluations required [S9, S21, unofficial].

## How it works
Sphere Tracing relies on the geometric property that the value of an SDF at a point $\mathbf{p}$, denoted $f(\mathbf{p})$, represents the exact distance to the nearest surface if $f$ is a true SDF, or a lower bound on that distance if $f$ is a SDB [S4][S39, unofficial]. By stepping forward by this value, the algorithm constructs a sequence of non-overlapping "unbounding spheres" that are guaranteed not to contain the surface, preventing the ray from overshooting or missing the geometry [S2, unofficial][S45].

### Inputs and Outputs
*   **Inputs:**
    *   Ray origin $\mathbf{o}$ and normalized direction $\mathbf{d}$ [G].
    *   Scene function $f: \mathbb{R}^3 \rightarrow \mathbb{R}$, which returns the signed distance to the nearest surface [S2, S39, unofficial].
    *   Maximum marching distance $t_{max}$ (or near/far clipping planes) [S2, S40, unofficial].
    *   Maximum iteration count $N_{max}$ [S2, S39, unofficial].
    *   Convergence threshold $\epsilon$ (precision) [S2, unofficial][S45].
    *   Optional: Lipschitz constant $\lambda$ if $f$ is a SDB rather than a strict SDF [S4].
*   **Outputs:**
    *   Boolean hit status (intersected or missed) [S12, S23, unofficial].
    *   Distance $t$ along the ray to the intersection point [S2, S23, unofficial].
    *   (Optional) Intersection point $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [S12, unofficial].

### Data Structures
The method requires minimal data structures [G]. The core state is the accumulated distance $t$ (scalar) and the iteration counter $i$ (integer) [S2, S39, unofficial]. The scene function $f$ is typically implemented as a shader function or a neural network decoder [S9, S12, unofficial].

### Numbered Steps
1.  **Initialization:** Set accumulated distance $t = 0$ and iteration counter $i = 0$ [S2, S39, unofficial].
2.  **Termination Check (Max Steps):** If $i \ge N_{max}$, terminate and report a miss (or max distance) [S2, S39, unofficial].
3.  **Termination Check (Max Distance):** If $t \ge t_{max}$, terminate and report a miss [S2, S40, unofficial].
4.  **Position Evaluation:** Calculate the current 3D position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [S2, S39, unofficial].
5.  **Scene Function Query:** Evaluate $d = f(\mathbf{p})$ [S2, S39, unofficial].
6.  **Hit Detection:** If $|d| \le \epsilon$ (or $d \le \epsilon$ for strictly positive SDFs outside), the ray has hit the surface [S20, unofficial]. Terminate and report hit with distance $t$ [S2, unofficial][S45]. Note: Some implementations check $d < \epsilon$ assuming the ray approaches from outside [S2, S20, unofficial].
7.  **Step Size Calculation:** Determine the step size $\Delta t$ [S4].
    *   If $f$ is a strict SDF ($\lambda=1$), $\Delta t = d$ [S4].
    *   If $f$ is a SDB with Lipschitz constant $\lambda$, $\Delta t = d / \lambda$ [S4].
    *   Conservative clamping: Ensure $\Delta t \le d$ to prevent overshooting if $d$ is positive [G].
    *   To prevent infinite loops in empty space or due to precision errors, clamp $\Delta t$ to a minimum step size $\Delta t_{min}$ (e.g., $10^{-6}$) [G].
8.  **Advance:** Update $t \leftarrow t + \Delta t$ and increment $i \leftarrow i + 1$ [S2, S39, unofficial].
9.  **Repeat:** Go to Step 2.

### Formulas
*   **Ray Equation:** $\mathbf{p}(t) = \mathbf{o} + t\mathbf{d}$ [S45].
*   **SDF Definition:** $f(\mathbf{p}) = d(\mathbf{p}, \{f \equiv 0\})$ for $\mathbf{p}$ outside, and $-d(\mathbf{p}, \{f \equiv 0\})$ for $\mathbf{p}$ inside [S2, S39, unofficial].
*   **Safe Step (SDB):** $\Delta t = \frac{|f(\mathbf{p})|}{\lambda}$, where $\lambda$ is the global Lipschitz constant [S4].
*   **Conservative Clamp:** $\Delta t = \min(\Delta t, f(\mathbf{p}))$ when $f(\mathbf{p}) > 0$ to prevent overshooting [G].
*   **Lipschitz Condition:** $|f(\mathbf{x}) - f(\mathbf{y})| \le \lambda \|\mathbf{x} - \mathbf{y}\|$ [S45].

### Parameters and Typical Values
*   **$\epsilon$ (Convergence Threshold):** Typically $10^{-4}$ to $10^{-3}$ [S11, S20, S24, unofficial]. Some implementations use a relative threshold, e.g., $0.001 \times t$ [S23, unofficial].
*   **$N_{max}$ (Max Iterations):** Typically 128 to 255 [S15, S22, S40, unofficial]. Some sources suggest up to 512 for grid-based variants [S1, unofficial].
*   **$t_{max}$ (Max Distance):** Scene-dependent, often determined by the camera's far plane [S2, S40, unofficial].
*   **$\lambda$ (Lipschitz Constant):** 1.0 for standard SDFs [S4]. For non-SDF implicit functions, $\lambda$ must be calculated or estimated [S4].

### Edge Cases and Pitfalls
*   **Grazing Angles:** When a ray travels nearly parallel to a surface, the SDF value becomes small, leading to tiny step sizes and many iterations [S2, S39, unofficial].
*   **Overshooting:** If $f$ is not a true SDF (i.e., it is only a lower bound or has $\lambda > 1$) and the step size is not divided by $\lambda$, the ray may jump over the surface [S4].
*   **Precision Errors:** Floating-point inaccuracies can cause the ray to oscillate near the surface or fail to converge within $\epsilon$ [G]. Using a minimum step size and a relative epsilon helps mitigate this [G].
*   **Inside the Surface:** If the ray starts inside the object ($f(\mathbf{p}) < 0$), standard sphere tracing may behave unexpectedly depending on the hit condition [G]. Some implementations use $|f(\mathbf{p})|$ for stepping but check for sign changes to detect entry/exit [S2, S39, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sphere_trace(ray_origin, ray_direction, scene_func, max_dist, max_steps, epsilon, min_step=1e-6, lambda_const=1.0):
    """
    Performs sphere tracing to find the intersection of a ray with an implicit surface.
    
    Args:
        ray_origin (vec3): The starting point of the ray.
        ray_direction (vec3): The normalized direction of the ray.
        scene_func (function): Evaluates the SDF/SDB at a point p. Returns float.
        max_dist (float): Maximum distance the ray can travel.
        max_steps (int): Maximum number of iterations.
        epsilon (float): Convergence threshold for hit detection.
        min_step (float): Minimum step size to prevent infinite loops.
        lambda_const (float): Lipschitz constant of the scene function. Default 1.0 for SDF.
        
    Returns:
        tuple: (hit: bool, distance: float)
    """
    t = 0.0
    for i in range(max_steps):
        # Check for escape
        if t > max_dist:
            return False, t
        
        # Calculate current position
        p = ray_origin + ray_direction * t
        
        # Evaluate scene function
        d = scene_func(p)
        
        # Termination: Surface Hit
        if abs(d) <= epsilon:
            return True, t
        
        # Step Size Calculation
        step = d / lambda_const
        
        # Conservative clamping: step cannot exceed current distance to surface to prevent overshooting
        if d > 0:
            step = min(step, d)
        
        # Prevent infinite loops in empty space or due to precision errors
        if step < min_step:
            step = min_step
            
        # Advance
        t += step
        
    # Max steps reached
    return False, t
```

## Subtopics

### [Zeno Implementation](1544-zeno-implementation.md)
A software architecture prioritizing ease of extension for new implicit surfaces over raw shading performance, replacing explicit normal functions with a fixed six-sample numerical gradient approximation.

### [Cone Intersection](1553-cone-intersection.md)
An antialiasing technique representing a pixel as a viewing cone to allow symbolic prefiltering and eliminate aliasing artifacts at grazing angles.

### [Segment Tracing](1675-segment-tracing.md)
A ray marching algorithm that computes local Lipschitz bounds on candidate segments to determine adaptive step sizes, reducing field function queries compared to global bounds.

### [Enhanced Sphere Tracing](3811-enhanced-sphere-tracing.md)
A family of acceleration techniques that increase step size beyond the conservative SDF value using over-relaxation or geometric prediction to reduce iterations, particularly at grazing angles.

### [Uniform Sphere Tracing](4406-uniform-sphere-tracing.md)
A volume rendering technique using SDFs for boundary detection and Beer's Law for optical depth integration under uniform density assumptions.

### [Synchronized-tracing](8552-synchronized-tracing.md)
A tile-based rendering pipeline for implicit volumes that synchronizes threads within a subfrustum to allow coherent field evaluation and sparse bottom-up tree traversal.

### [Cone-Traced Supersampling](9466-cone-traced-supersampling.md)
An efficient spatial antialiasing solution for SDF rendering that performs supersampling along the traced ray near surfaces with partial visibility.

### [Harnack Tracing](9469-harnack-tracing.md)
A method for computing the first zero-crossing along a ray for (near-)harmonic functions using conservative Harnack bounds on function growth.

### [Kernel-Reflection Sequences](10186-kernel-reflection-sequences.md)
A procedural modeling technique for generating complex, fractal-like geometries using SDFs and reflection transformations, enabling real-time sphere tracing on parallel hardware.

### [Analytical and Differentiable Methods](13369-analytical-and-differentiable-methods.md)
Methods that evaluate SDFs analytically at render time for gradient-based optimization or optimized real-time shader evaluation.

### Cube-tracing
An algorithm using the chessboard metric (or Manhattan metric) for distance computation, potentially resulting in more efficiently computed distances and ray intersection. Left as further research [S48].

### Bounding Sphere Optimization
An optimization that decreases calculations by enclosing several objects into one bounding sphere [S42, unofficial]. Objects are bound adaptively per frame. Performance gain increases with the number of enclosed objects (e.g., >3 objects, 25% FPS gain at 10 objects) [S42, unofficial]. Can work with Orthogonal Culling [S42, unofficial].

### Hybrid Ray Marching
Integrates ray marching with distance-based empty space leaping for complex scenes, using coarse SDFs to compute large skips in low-density regions before switching to fine-grained tracing near features [S16].

### Claybook SDF Construction
A method for fully real-time deformable SDF-based worlds using a global dense SDF with mip levels [S49, unofficial]. Constructs 5 mip levels encoding distance values twice as great as the previous [S49, unofficial]. Uses sphere-tracing, sampling coarser mip levels for greater distances [S49, unofficial]. Requires dense volumes, not compact structures like SVOs [S49, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of iterations until convergence [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray, excluding the storage for the scene function (SDF) itself, which can be procedural (constant memory) or stored in a 3D texture/volume (large memory) [S2, S43, unofficial].
*   **Measured Performance:** In volumetric rendering, sphere tracing can achieve speedups of 1.5x to 7.7x over brute-force path tracing for dense materials, as it reduces the number of scattering events simulated [S3].
*   **Strengths:** Simple to implement; guarantees no surface penetration (if SDF is valid); supports complex analytic geometry (CSG, smooth unions); antialiased by nature (due to large steps in empty space) [S17, S20, unofficial][S45].
*   **Limitations:** Slow convergence at grazing angles; requires a valid SDF or SDB; step size is conservative, potentially leading to more iterations than necessary for non-SDF implicit functions [S2, unofficial][S4].
*   **When to Use:** Real-time rendering of analytic implicit surfaces; scenes with complex boolean operations; when memory bandwidth is limited (procedural SDFs) [G].
*   **When Not to Use:** Scenes with highly detailed, non-analytic geometry where a polygonal mesh would be more efficient; when exact intersection points are required without post-processing (sphere tracing returns an approximation within $\epsilon$) [S2, unofficial][S4].

## Background
Sphere Tracing was introduced by John Hart in 1994 [S2, S39, unofficial]. It was first applied in [JCH89] and later detailed in [Har96] as a geometric method for the antialiased ray tracing of implicit surfaces [S17, unofficial][S45]. The method gained popularity in real-time graphics for rendering SDF-based scenes, such as those in Shadertoy, due to its simplicity and efficiency [S2, S28, unofficial]. Subsequent work by Keinert et al. [KSK*14] provided improvements for performance and quality, particularly addressing the issue of converging to planar entities [S2, unofficial]. The algorithm is a specific case of ray marching where the step size is derived from the distance field [S5, S8, unofficial].

## Sources
[S1] Ray tracing of signed distance function grids, https://www.jcgt.org/published/0011/03/06/paper-lowres.pdf, fetched 2026-10-25 (unofficial)
[S2] Accelerating Sphere Tracing, https://doi.org/10.2312/egs.20181037, fetched 2026-10-26 (unofficial)
[S3] Learning Multiple‐Scattering Solutions for Sphere‐Tracing of Volumetric Subsurface Effects, https://doi.org/10.1111/cgf.142623, fetched 2026-10-26
[S4] Fast sphere tracing of procedural volumetric noise for very large and detailed scenes, https://doi.org/10.1111/cgf.70072, fetched 2026-10-26
[S5] What Is Ray Marching?, https://computergraphics.stackexchange.com/questions/161/what-is-ray-marching-is-sphere-tracing-the-same-thing, fetched 2026-10-26 (unofficial)
[S6] Two different, seemingly equivalent implementations of sphere tracing acting differently, https://computergraphics.stackexchange.com/questions/14565/two-different-seemingly-equivalent-implementations-of-sphere-tracing-acting-dif, fetched 2026-10-26 (unofficial)
[S7] Rendering piecewise approximations of SDFs through analytic intersections, https://doi.org/10.1016/j.cag.2024.103981, fetched 2026-10-27
[S8] Sculpting procedural noise: real-time rendering of interstellar dust clouds and solar flares, https://openalex.org/W4293584834, fetched 2026-10-26 (unofficial)
[S9] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S10] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S11] AlerianEmperor/SDF-Sphere-Tracing, https://github.com/AlerianEmperor/SDF-Sphere-Tracing, fetched 2026-10-26 (unofficial)
[S12] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
[S13] Visualization: sphere-traced rendering of shapes and tapes, https://github.com/rmrsk/EBGeometry/issues/93, fetched 2026-10-26 (unofficial)
[S14] Gomosuza/ray-marching, https://github.com/Gomosuza/ray-marching, fetched 2026-10-26 (unofficial)
[S15] MohammadHossinzehi/sdf-raymarcher, https://github.com/MohammadHossinzehi/sdf-raymarcher, fetched 2026-10-26 (unofficial)
[S16] Volume ray casting — Grokipedia, https://grokipedia.com/page/Volume_ray_casting, fetched 2026-10-26
[S17] [PDF] A Geometric Method for the Antialiased Ray Tracing of Implicit ..., https://graphics.stanford.edu/courses/cs348b-20-spring-content/uploads/hart.pdf, fetched 2026-10-26 (unofficial)
[S18] HybridNeRF: Efficient Neural Rendering via Adaptive Volumetric Surfaces, https://doi.org/10.1109/cvpr52733.2024.01858, fetched 2026-10-26
[S19] Fast Training of Neural Lumigraph Representations using Meta Learning, https://doi.org/10.48550/arxiv.2106.14942, fetched 2026-10-26 (unofficial)
[S20] What is sphere tracing and how It works | 3D rendering guide, https://serverspace.us/support/help/what-is-sphere-tracing-and-how-does-it-work/, fetched 2026-10-27 (unofficial)
[S21] Spheretracing Basics | Ronja's tutorials, https://www.ronja-tutorials.com/post/043-spheretracing-basics/, fetched 2026-10-27 (unofficial)
[S22] markpmlim/RaymarchingAndSDF, https://github.com/markpmlim/RaymarchingAndSDF, fetched 2026-10-27 (unofficial)
[S23] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
[S24] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1819/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S25] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1920/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S26] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
[S27] Csabix/Interactive-SDF-Renderer, https://github.com/Csabix/Interactive-SDF-Renderer, fetched 2026-10-27 (unofficial)
[S28] Raymarching Distance Fields: Concepts and Implementation ..., https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
[S29] Raymarching Distance Fields with CUDA, https://www.mdpi.com/2079-9292/10/22/2730, fetched 2026-10-27
[S30] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
[S31] (PDF) Raymarching Distance Fields with CUDA - ResearchGate, https://www.researchgate.net/publication/356081826_Raymarching_Distance_Fields_with_CUDA, fetched 2026-10-27 (unofficial)
[S32] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S33] aparis69/Segment-Tracing, https://github.com/aparis69/Segment-Tracing, fetched 2026-10-27 (unofficial)
[S34] Sphere Tracing and Ray Marching, https://deepwiki.com/ronja-tutorials/ShaderTutorials/5-sphere-tracing-and-ray-marching, fetched 2026-10-27 (unofficial)
[S35] ray marching vs ray tracing, https://tutorials.tektite.studio/ray-marching/ray-marching-vs-ray-tracing/, fetched 2026-10-27 (unofficial)
[S36] https://github.com/ronja-tutorials/ShaderTutorials/blob/master/Assets/043_SphereTracingBasics/SphereTracingBasics.shader, fetched 2026-10-28 (unofficial)
[S37] (PDF) Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S38] Differentiable Ray Marching: Definition & How It Works, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/implicit-surface-representations/differentiable-ray-marching, fetched 2026-10-28 (unofficial)
[S39] Accelerating Sphere Tracing, https://people.inf.elte.hu/csabix/publications/articles/eurographics-2018-shortpaper.pdf, fetched 2026-10-28 (unofficial)
[S40] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
[S41] What is Ray Marching? Is Sphere Tracing the same thing?, https://computergraphics.stackexchange.com/questions/161, fetched 2026-10-29 (unofficial)
[S42] Sphere Tracing GPU An evaluation of the Sphere Tracing algorithm and a GPU designed to run it, https://odr.chalmers.se/items/37b0e53f-fc76-4b0e-96d8-8e864573ada9/full, fetched 2026-10-29 (unofficial)
[S43] Volumetric Cloud Rendering - Jack Tollenaar, https://www.jacktollenaar.top/articles/clouds.html, fetched 2026-10-29 (unofficial)
[S44] Csaba Bálint 1. Introduction 2. Sphere Tracing 3. Relaxed ..., https://people.inf.elte.hu/csabix/publications/articles/WSPS_2019_Poster.pdf, fetched 2026-10-29 (unofficial)
[S45] Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces, http://graphics.cs.illinois.edu/sites/default/files/zeno.pdf, fetched 2026-10-29
[S46] PDF Interactive Editing of Voxel-Based Signed Distance Fields, http://wscg.zcu.cz/WSCG2022/journal/B97-full.pdf, fetched 2026-10-30
[S47] Modelado de geometría mediante "Signed Distance Functions" y desarrollo de algoritmos para su intersección, https://core.ac.uk/download/478827061.pdf, fetched 2026-10-30 (unofficial)
[S48] (PDF) Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S49] PDF Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
