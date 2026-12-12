# Sphere Tracing
Also called: Basic Sphere Tracing, Hart's Sphere Tracing, SDF Sphere Tracing, SDF Tracing

## Overview
Sphere Tracing is an iterative ray-marching algorithm used to compute the intersection of a ray with a surface defined by a Signed Distance Function (SDF) or a lower-bound estimate thereof [S2, unofficial][S4][S17, unofficial]. It solves the problem of rendering complex implicit geometry without explicit polygonal meshes by stepping along a ray by a distance guaranteed not to overshoot the surface, thereby ensuring convergence [S2, S15, S43, unofficial]. Unlike [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md), which uses fixed intervals and risks missing thin features or intersecting surfaces prematurely, Sphere Tracing uses the SDF value as a safe lower bound for the step size, allowing for adaptive, efficient traversal that skips empty space [S2, S15, S21, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o} \in \mathbb{R}^3$, normalized ray direction $\mathbf{d} \in \mathbb{R}^3$ ($|\mathbf{d}|=1$), SDF function $f: \mathbb{R}^3 \rightarrow \mathbb{R}$, maximum travel distance $t_{max}$, maximum iteration count $N_{max}$, and convergence threshold $\epsilon$ [S2, S14, unofficial][S44].
*   **Outputs:** Intersection distance $t$ along the ray, and a boolean hit flag [S2, S12, unofficial].

**Data Structures:**
*   **SDF Function:** A continuous function $f(\mathbf{p})$ returning the signed distance from point $\mathbf{p}$ to the nearest surface [S2, unofficial]. For a true SDF, $f(\mathbf{p}) = d(\mathbf{p}, \{f \equiv 0\})$ outside the object and $f(\mathbf{p}) = -d(\mathbf{p}, \{f \equiv 0\})$ inside [S2, S37, unofficial]. If $f$ is only a lower-bound estimate (Signed Distance Bound, SDB), it must satisfy the Lipschitz condition with constant $\lambda$: $|f(\mathbf{x}) - f(\mathbf{y})| \le \lambda \|\mathbf{x} - \mathbf{y}\|$ [S4].

**Numbered Steps:**
1.  Initialize accumulated distance $t = 0$ and iteration counter $i = 0$ [S2, S12, unofficial].
2.  Loop while $i < N_{max}$ and $t < t_{max}$:
    a.  Compute current position: $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [S44].
    b.  Evaluate the scene function: $d = f(\mathbf{p})$ [S2, S12, unofficial].
    c.  **Termination Check (Hit):** If $|d| < \epsilon$ (or $d < \epsilon$ for unsigned bounds), the ray has hit the surface [S20, unofficial].
    d.  **Termination Check (Miss):** If $t \ge t_{max}$, the ray has escaped [S14, unofficial].
    e.  **Step Size Calculation:** Determine step size $\Delta t$ [S2, unofficial].
        *   For a true SDF ($\lambda=1$): $\Delta t = d$ [S2, S15, unofficial].
        *   For an SDB with Lipschitz constant $\lambda$: $\Delta t = d / \lambda$ [S4].
    f.  Update distance: $t \leftarrow t + \Delta t$ [S2, S12, unofficial].
    g.  Increment counter: $i \leftarrow i + 1$ [S2, unofficial].
3.  If the loop terminates without a hit, return $t$ and hit=false [S14, S22, unofficial].

**Formulas:**
*   **Ray Equation:** $\mathbf{p}(t) = \mathbf{o} + t\mathbf{d}$ [S44].
*   **SDF Definition:** $f(\mathbf{p}) = \pm \min_{\mathbf{q} \in \text{Surface}} \|\mathbf{p} - \mathbf{q}\|$ [S2, S37, unofficial].
*   **Lipschitz Bound (SDB):** Safe step $s = \frac{|f(\mathbf{x})|}{\lambda}$ [S4].
*   **Convergence:** The algorithm terminates when $f(\mathbf{p}) \le \epsilon$ [S41, unofficial].

**Parameters with Typical Values:**
*   $\epsilon$ (Hit Threshold): $10^{-4}$ to $10^{-3}$ [S11, S20, S24, S39, unofficial]. Some implementations use a relative threshold, e.g., $0.001 \times t$ [S23, unofficial].
*   $N_{max}$ (Max Steps): 128 [S1, S15, S39, unofficial], 255 [S22, unofficial], or 1024 [S6, S12, unofficial].
*   $t_{max}$ (Max Distance): Scene-dependent, e.g., 1000 [S14, unofficial], 60.0 [S15, unofficial].
*   Step Multiplier: Some variants use a factor $< 1$ (e.g., 0.9) to ensure conservative stepping even with SDFs [S18].

**Edge Cases and Pitfalls:**
*   **Lipschitz Violation:** If the SDF is not Lipschitz continuous with constant $\lambda=1$ (e.g., due to smoothing operations or numerical error), the step size $d$ may exceed the true distance to the surface, causing the ray to overshoot and miss the intersection [S4, S18].
*   **Flat Surfaces:** When a ray grazes a surface, the SDF value changes slowly, leading to many small steps and poor performance [S2, unofficial][S7].
*   **Inside the Surface:** If the ray starts inside an object ($f(\mathbf{o}) < 0$), standard sphere tracing may fail to converge if the termination condition is strictly $f(\mathbf{p}) < \epsilon$ without handling negative values correctly, or may require stepping in the opposite direction [S2, S23, unofficial].
*   **Precision:** Floating-point precision errors can cause oscillation near the surface. Using a relative epsilon or clamping the minimum step size mitigates this [S23, S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sphere_trace(ray_origin, ray_direction, sdf_func, max_dist, max_steps, epsilon):
    """
    Performs sphere tracing to find the intersection of a ray with an SDF surface.
    
    Args:
        ray_origin (vec3): The starting point of the ray.
        ray_direction (vec3): The normalized direction of the ray.
        sdf_func (function): A function that returns the signed distance to the nearest surface.
        max_dist (float): The maximum distance the ray can travel.
        max_steps (int): The maximum number of iterations allowed.
        epsilon (float): The threshold for considering a hit.
        
    Returns:
        tuple: (hit: bool, distance: float)
    """
    t = 0.0
    for i in range(max_steps):
        # Check for escape
        if t >= max_dist:
            return False, t
        
        # Current position on the ray
        p = ray_origin + ray_direction * t
        
        # Evaluate SDF
        dist = sdf_func(p)
        
        # Check for surface hit
        if abs(dist) < epsilon:
            return True, t
            
        # Step size calculation
        # For a true SDF, dist is the exact distance to the surface.
        # For an SDB, dist / lambda would be used.
        step = dist
        
        # Advance the ray
        t += step
        
    # Max steps reached without hit
    return False, t
```

## Subtopics

### [Zeno Implementation](1544-zeno-implementation.md)
A software architecture prioritizing ease of extension for new implicit surfaces over raw performance, using a fixed six-sample numerical gradient approximation instead of manual normal derivation.

### [Cone Intersection](1553-cone-intersection.md)
An antialiasing technique representing a pixel as a viewing cone to compute fractional coverage, eliminating aliasing at grazing angles.

### [Segment Tracing](1675-segment-tracing.md)
Computes local Lipschitz bounds on candidate segments to determine adaptive step sizes, reducing field function queries compared to global bounds.

### [Enhanced Sphere Tracing](3811-enhanced-sphere-tracing.md)
Optimizes convergence by taking steps larger than the strict Lipschitz bound or predicting optimal steps based on local geometry.

### [Uniform Sphere Tracing](4406-uniform-sphere-tracing.md)
Applies sphere tracing to uniform density volume rendering, using SDFs primarily for boundary detection rather than purely adaptive step sizing for optical integration.

### [Synchronized-tracing](8552-synchronized-tracing.md)
A tile-based pipeline for implicit volumes that synchronizes threads within a subfrustum to allow coherent field evaluation.

### [Cone-Traced Supersampling](9466-cone-traced-supersampling.md)
An efficient spatial antialiasing solution that performs supersampling along the traced ray near surfaces with partial visibility.

### [Harnack Tracing](9469-harnack-tracing.md)
Computes the first zero-crossing for (near-)harmonic functions using conservative Harnack bounds on growth, analogous to sphere tracing for SDFs.

### [Kernel-Reflection Sequences](10186-kernel-reflection-sequences.md)
A procedural modeling technique for generating fractal geometries using SDFs and reflection transformations, enabling real-time sphere tracing on GPUs.

### [Analytical and Differentiable Methods](13369-analytical-and-differentiable-methods.md)
Evaluates SDFs analytically at render time for gradient-based optimization or optimized shader evaluation.

### Cube-tracing
An algorithm using the chessboard or Manhattan metric for distance computation, potentially resulting in more efficiently computed distances and ray intersection [S47]. Left as further research.

### Bounding Sphere Optimization
An optimization that decreases calculations by enclosing multiple objects into a single bounding sphere. Performance gain increases with the number of enclosed objects (e.g., >3 objects, 25% FPS gain at 10 objects) and works with orthogonal culling [S41, unofficial].

### Hybrid Ray Marching
Integrates ray marching with distance-based empty space leaping, using coarse SDFs to compute large skips in low-density regions before switching to fine-grained tracing [S16].

### Claybook SDF Construction
A method for real-time deformable SDF-based worlds using a global dense SDF with mip levels. Sphere tracing samples coarser mip levels to travel greater distances conservatively, ascending/descending based on sampled distance magnitude [S48, unofficial].

## Operating characteristics
*   **Time Complexity:** The number of steps depends on the distance to the surface and the local geometry [S2, unofficial]. In empty space, steps are large (linear in distance) [S15, unofficial]. Near surfaces, steps become small, leading to many iterations in the worst case for flat surfaces [S2, unofficial][S7].
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray, as only the current position and distance are stored [G]. The SDF function itself may require significant memory if it is a large texture or neural network [S2, S12, unofficial].
*   **Measured Performance:** In volumetric rendering, sphere tracing can achieve speedups of 1.5x to 7.7x over brute-force path tracing for dense materials by reducing the number of scattering events [S3]. For implicit surfaces, performance is highly dependent on the complexity of the SDF evaluation and the presence of flat/grazing regions [S2, unofficial][S7].
*   **Strengths:** No preprocessing required for implicit surfaces; easy to implement; supports complex CSG operations [S2, S20, unofficial].
*   **Limitations:** Slow convergence on flat or grazing surfaces; sensitive to Lipschitz violations; requires exact or bounded SDFs [S2, unofficial][S4, S7].
*   **When to Use:** Real-time rendering of implicit surfaces, procedural geometry, and volumetric rendering where the scene function is available analytically or via a fast evaluator [S2, S8, S20, unofficial].
*   **When Not to Use:** Scenes with explicit polygonal meshes (use ray-triangle intersection); scenes with non-Lipschitz functions where step safety cannot be guaranteed; extremely thin features that require sub-pixel precision beyond the SDF's resolution [S4, S7].

## Background
Sphere Tracing was introduced by John Hart in 1994 [Har94] and first applied in [JCH89] [S2, unofficial]. It is based on the geometric property that a sphere centered at a point $\mathbf{p}$ with radius $f(\mathbf{p})$ (for an SDF) is guaranteed to not intersect the surface, allowing the ray to safely advance by that distance [S2, S17, unofficial][S44]. The method is a specific case of ray marching for Lipschitz continuous implicit functions [S4]. It has been widely adopted in real-time graphics for rendering implicit surfaces, such as in shader-based demos and games, due to its simplicity and efficiency [S2, S20, S28, unofficial]. Variants and optimizations have been proposed to address its limitations, such as enhanced sphere tracing for faster convergence and cone tracing for antialiasing [S2, S17, unofficial].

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
[S17] A Geometric Method for the Antialiased Ray Tracing of Implicit Surfaces, https://graphics.stanford.edu/courses/cs348b-20-spring-content/uploads/hart.pdf, fetched 2026-10-26 (unofficial)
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
[S28] Raymarching Distance Fields: Concepts and Implementation, https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
[S29] Raymarching Distance Fields with CUDA, https://www.mdpi.com/2079-9292/10/22/2730, fetched 2026-10-27
[S30] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
[S31] Raymarching Distance Fields with CUDA - ResearchGate, https://www.researchgate.net/publication/356081826_Raymarching_Distance_Fields_with_CUDA, fetched 2026-10-27 (unofficial)
[S32] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S33] aparis69/Segment-Tracing, https://github.com/aparis69/Segment-Tracing, fetched 2026-10-27 (unofficial)
[S34] Sphere Tracing and Ray Marching, https://deepwiki.com/ronja-tutorials/ShaderTutorials/5-sphere-tracing-and-ray-marching, fetched 2026-10-27 (unofficial)
[S35] ray marching vs ray tracing, https://tutorials.tektite.studio/ray-marching/ray-marching-vs-ray-tracing/, fetched 2026-10-27 (unofficial)
[S36] https://github.com/ronja-tutorials/ShaderTutorials/blob/master/Assets/043_SphereTracingBasics/SphereTracingBasics.shader, fetched 2026-10-28 (unofficial)
[S37] Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S38] Differentiable Ray Marching: Definition & How It Works, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/implicit-surface-representations/differentiable-ray-marching, fetched 2026-10-28 (unofficial)
[S39] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
[S40] What is Ray Marching? Is Sphere Tracing the same thing?, https://computergraphics.stackexchange.com/questions/161, fetched 2026-10-29 (unofficial)
[S41] Sphere Tracing GPU An evaluation of the Sphere Tracing algorithm and a GPU designed to run it, https://odr.chalmers.se/items/37b0e53f-fc76-4b0e-96d8-8e864573ada9/full, fetched 2026-10-29 (unofficial)
[S42] Volumetric Cloud Rendering - Jack Tollenaar, https://www.jacktollenaar.top/articles/clouds.html, fetched 2026-10-29 (unofficial)
[S43] Csaba Bálint 1. Introduction 2. Sphere Tracing 3. Relaxed ..., https://people.inf.elte.hu/csabix/publications/articles/WSPS_2019_Poster.pdf, fetched 2026-10-29 (unofficial)
[S44] Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces, http://graphics.cs.illinois.edu/sites/default/files/zeno.pdf, fetched 2026-10-29
[S45] PDF Interactive Editing of Voxel-Based Signed Distance Fields, http://wscg.zcu.cz/WSCG2022/journal/B97-full.pdf, fetched 2026-10-30
[S46] Modelado de geometría mediante "Signed Distance Functions" y desarrollo de algoritmos para su intersección, https://core.ac.uk/download/478827061.pdf, fetched 2026-10-30 (unofficial)
[S47] Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S48] PDF Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
