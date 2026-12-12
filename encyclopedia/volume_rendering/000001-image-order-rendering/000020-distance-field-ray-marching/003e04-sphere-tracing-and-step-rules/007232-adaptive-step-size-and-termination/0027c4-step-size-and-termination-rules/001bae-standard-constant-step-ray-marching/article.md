# Standard Constant Step Ray Marching

Also called: Constant Step Distance Sampling, Constant step ray marching, March Calculation

## Overview
Standard Constant Step Ray Marching is an iterative root-finding and integration technique that advances a ray from its origin through a scene by taking discrete steps of fixed length $\Delta t$, sampling a scene representation (such as a Signed Distance Field, density field, or boolean function) at each position to determine intersection or accumulate radiance [S4, S20, S29, S16, S17, unofficial]. It solves the problem of finding intersections or evaluating volumes when the underlying geometry or density function is too complex for analytical solutions or when the representation is implicit [S4, S16, S20, S29, unofficial]. Unlike [Sphere Tracing](1674-sphere-tracing.md), which uses the local distance estimate as the step size to guarantee no overshooting, this method uses a fixed step size, which simplifies implementation but risks aliasing or missing thin features if the step is too large [S20, S29, S14, unofficial]. It is distinct from [Step Size Optimization](2054-step-size-optimization.md) and [Adaptive Minimum Step Size](4553-adaptive-minimum-step-size.md) by its lack of dynamic step adjustment based on local scene properties [S20, S29, unofficial].

## How it works
**Inputs:**
*   Ray origin $\mathbf{o}$ and normalized direction $\mathbf{d}$ [G].
*   Scene function $f(\mathbf{p})$ returning a scalar value (distance, density, or boolean indicator) at position $\mathbf{p}$ [S4, S20, S29, unofficial].
*   Fixed step size $\Delta t$ [S20, S29, unofficial].
*   Maximum travel distance $t_{max}$ [S19][S26, unofficial].
*   Maximum iteration count $N_{max}$ [S19][S26, unofficial].
*   Termination threshold $\epsilon$ (for distance fields) or opacity/transmission thresholds (for volumes) [S1, S20, S29, unofficial].

**Outputs:**
*   Intersection distance $t_{hit}$ or hit status (boolean) [S1, S20, S29, unofficial].
*   Accumulated radiance/color (for volume rendering) [S24, unofficial].

**Data Structures:**
*   Accumulated distance $t$, initialized to $t_{min}$ (near clipping plane) or 0.0 [S19][S26, S20, unofficial].
*   Step counter $k$, initialized to 0 [S20, S29, unofficial].
*   Current position $\mathbf{p}_k = \mathbf{o} + t_k \mathbf{d}$ [S20, S29, unofficial].

**Numbered Steps:**
1.  Initialize $t = t_{min}$ and $k = 0$ [S19][S26, S20, unofficial].
2.  Calculate current position $\mathbf{p} = \mathbf{o} + t \mathbf{d}$ [S20, S29, unofficial].
3.  Evaluate scene function $val = f(\mathbf{p})$ [S20, S29, unofficial].
4.  Check termination conditions:
    *   **Hit:** If $f(\mathbf{p}) \le 0$ (for boolean/implicit) or $|f(\mathbf{p})| < \epsilon$ (for SDF), the ray has intersected the surface [S13, S20, S29, unofficial].
    *   **Miss/Escape:** If $t > t_{max}$ or $k \ge N_{max}$, the ray has escaped or exceeded limits [S19][S26, S20, S29, unofficial].
    *   **Volume Early Termination:** If accumulated opacity $\alpha_{acc} \ge \alpha_{thresh}$ or transmission $T < T_{min}$, terminate and return accumulated color [G].
5.  Advance ray: $t \leftarrow t + \Delta t$ and $k \leftarrow k + 1$ [S20, S29, unofficial].
6.  Repeat from Step 2.

**Formulas:**
*   Ray position at step $k$: $\mathbf{r}(k) = \mathbf{r}_0 + k \Delta t \mathbf{r}_d$, where $\mathbf{r}_0$ is the ray origin, $\mathbf{r}_d$ is the unit ray direction, $\Delta t$ is the predefined step size, and $k \in \{0, 1, 2, ...\}$ is the step number [S20, S29, unofficial].
*   Volume attenuation (if applicable): $L \leftarrow L \cdot \exp(-\rho(\mathbf{p}) \cdot \Delta t \cdot \sigma_a)$, where $\rho$ is density and $\sigma_a$ is attenuation coefficient [S24, unofficial].

**Parameters:**
*   $\Delta t$: Fixed step size. Typical values: 0.1 [S7, S14, unofficial], 0.001f [S24, unofficial]. Smaller values increase accuracy but require more steps [S29, unofficial].
*   $t_{max}$: Maximum distance. Typical values: 100.0 [S7, S10, unofficial], 20.0 [S1, unofficial], 300 [S21, unofficial].
*   $N_{max}$: Maximum steps. Typical values: 255 [S9, S10, unofficial], 100 [S3, unofficial], 50 [S22, unofficial], 500 [S31, unofficial].
*   $\epsilon$: Precision threshold. Typical values: 0.001 [S1, S3, S21, S28, unofficial], 0.0001 [S4, S12, S31, unofficial].

**Edge Cases and Pitfalls:**
*   **Aliasing/Missing Features:** If $\Delta t$ is larger than the smallest feature in the scene, the ray may skip over it entirely [S20, S29, unofficial].
*   **Overshooting:** For SDFs, a constant step can overshoot the surface if the step size is not constrained by the local geometry, unlike Sphere Tracing which guarantees no overshoot [S20, S29, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def standard_constant_step_ray_march(ray_origin, ray_direction, scene_func, delta_t, max_dist, max_steps, epsilon=0.001, mint=0.0):
    """
    Standard Constant Step Ray Marching.
    
    Args:
        ray_origin: vec3, origin of the ray.
        ray_direction: vec3, normalized direction of the ray.
        scene_func: function, takes a vec3 position and returns a scalar (distance/density).
        delta_t: float, fixed step size.
        max_dist: float, maximum travel distance.
        max_steps: int, maximum number of iterations.
        epsilon: float, threshold for surface hit detection.
        mint: float, near clipping plane / starting distance.
        
    Returns:
        tuple: (hit: bool, distance: float)
    """
    t = mint
    for i in range(max_steps):
        if t > max_dist:
            return False, t
        
        p = ray_origin + ray_direction * t
        val = scene_func(p)
        
        # Termination: Surface Hit (SDF/Implicit)
        if abs(val) < epsilon:
            return True, t
            
        # Conservative step: clamp to distance to prevent overshooting
        step = min(delta_t, val)
        t += step
        
    return False, t
```

## Subtopics

### [Iteration-Based Coloring](1244-iteration-based-coloring.md)
Iteration-Based Coloring is a rendering technique where the final pixel color is determined by the number of raymarching steps taken before the ray terminates (either by hitting a surface or reaching a maximum step count). It visualizes the computational intensity of the raymarch, highlighting regions where the ray traveled further or required more sampling iterations. Unlike standard shading which relies on material properties and lighting, this method maps algorithmic performance metrics directly to visual output.

### [Step Size Selection](2331-step-size-selection.md)
Step Size Selection determines the distance between consecutive samples ($\Delta t$) along a ray during volume rendering, balancing rendering speed against the accuracy of the Riemann sum approximation of the light transport integral. Unlike adaptive methods that vary step size based on local density or geometry, this method employs a fixed or heuristically derived constant step count, simplifying implementation but risking aliasing if the step is too large for the scene's frequency content.

### [SDF Ray Marching with Grid Lookup](5017-sdf-ray-marching-with-grid-lookup.md)
This method renders a Signed Distance Field (SDF) by sampling a pre-computed 3D grid along camera rays to find the first intersection with the zero-level set. It builds on [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md) by replacing the implicit function evaluation with a discrete grid lookup and trilinear interpolation. It sets itself apart from sibling methods like [Iteration-Based Coloring](1244-iteration-based-coloring.md) by explicitly solving for the geometric intersection point rather than coloring based on iteration counts, and from [Step Size Selection](2331-step-size-selection.md) by using the SDF value itself as the step size heuristic within a fixed-step loop.

### [Ray Marching](6739-ray-marching.md)
Ray marching is an iterative ray intersection and integration technique that advances a ray from its origin through a scene by taking discrete steps, sampling a scene representation (such as a Signed Distance Field, neural network, or voxel grid) at each position to determine the next step size or accumulate radiance. It solves the problem of finding intersections or evaluating volumes when the underlying geometry or density function is too complex for analytical solutions or when the representation is implicit. Unlike traditional ray tracing which computes exact intersections, ray marching replaces rasterization or direct ray-object intersection tests with a loop of position updates and function evaluations, making it suitable for implicit surfaces, fractals, and neural rendering tasks like NeRF.

### Coarse-to-Fine Entry Point Search
An optimization for sampling within the volume to determine the entry point into solid matter more accurately [S32, unofficial].
1. Sample forward along the ray in large steps until 'solid matter' is hit [S32, unofficial].
2. From that point, sample backward in smaller steps to determine the entry point into the solid matter more precisely [S32, unofficial].

### Quilez Ray Marching AO
A modification of Evans' method using a ray equation for sampling, allowing for constant step marching along the normal [S29, unofficial].
*   **Ray equation:** $\mathbf{r}_n(k) = \mathbf{x} + \Delta t \cdot k \cdot \mathbf{n}$ where $k$ is the sample number, $\Delta t$ is the step size, $\mathbf{x}$ is the surface point, and $\mathbf{n}$ is the normal [S29, unofficial].
*   **Occlusion formula:** $AO = 1 - \frac{1}{2} \sum_{k=1}^{k_{max}} \frac{1}{k} (k \Delta t - f(\mathbf{r}_n(k)))$ [S29, unofficial].
*   **Parameter:** $k_{max}$ is the number of samples taken [S29, unofficial].

### Multiphase Sphere Tracing
A ray marching algorithm for multiphase SDFs that adapts the step size based on the minimum absolute phase value to ensure robust intersection detection without overstepping interfaces [S33].
*   **Step:** March along the ray $\Delta$ using a conservative step size equal to the smallest absolute phase value: $step = \min_i |\Phi_i|$ [S33].
*   **Termination:** Terminate at the first interface between the initial phase and a new phase. The outgoing phase is identified unambiguously, and normals satisfy $\mathbf{n}_i = -\mathbf{n}_j$ [S33].
*   **Pitfall:** Self-intersections or missed interfaces are avoided because all phase functions are guaranteed to be 1-Lipschitz, ensuring the step size is a strict lower bound on the distance to any interface [S33].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of steps taken. $N \approx \frac{t_{max}}{\Delta t}$ [S20, S29, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space, excluding the storage of the scene function/field [G].
*   **Measured Performance:** Performance is highly dependent on $\Delta t$. Smaller $\Delta t$ increases accuracy but linearly increases computation time [S29, S24, unofficial]. Typical step counts range from 50 to 255 for real-time applications [S9, S10, S22, unofficial].
*   **Scaling:** Scales linearly with scene complexity if the scene function evaluation is $O(1)$ (e.g., simple SDF primitives) [S4, S21, unofficial].
*   **Strengths:** Simple implementation, predictable memory usage, easy to parallelize (no branching dependency on previous step size) [S20, S29, unofficial].
*   **Limitations:** Prone to aliasing and missed features if $\Delta t$ is too large [S20, S29, unofficial].
*   **When to use:** Used when fixed sampling intervals are sufficient for the scene's frequency content [S20, S29, unofficial].
*   **When not to use:** Not recommended for scenes with high-frequency details where fixed steps risk aliasing [S20, S29, unofficial].

## Background
Standard Constant Step Ray Marching is a foundational technique in implicit surface rendering [S31, unofficial]. It was introduced as a geometric method for the antialiased ray tracing of implicit surfaces by John Hart in 1995 [S3, unofficial]. The method relies on the Lipschitz continuity of the distance field to ensure that a fixed step size does not overshoot the surface, although this guarantee is weaker than that of Sphere Tracing which uses the local distance estimate [S3, unofficial][S19]. It has been widely adopted in real-time graphics, particularly in shader-based rendering and demoscene productions, due to its simplicity and compatibility with GPU architectures [S1, S18, S31, unofficial]. Variants include its use in volume rendering for entry point search [S32, unofficial] and ambient occlusion calculation [S29, unofficial].

## Sources
[S1] Show HN: Iridescent crystal with raymarching and signed distance fields, https://varun.ca/ray-march-sdf/, fetched 2026-10-26 (unofficial)
[S2] sungiant/sdf, https://github.com/sungiant/sdf, fetched 2026-10-26 (unofficial)
[S3] Leesan-haruki/FunctionRenderer, https://github.com/Leesan-haruki/FunctionRenderer, fetched 2026-10-26 (unofficial)
[S4] AustinGoodman/non-linear-sphere-tracing, https://github.com/AustinGoodman/non-linear-sphere-tracing, fetched 2026-10-26 (unofficial)
[S5] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S6] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S7] Adam-Gleave/sdf-terrain, https://github.com/Adam-Gleave/sdf-terrain, fetched 2026-10-26 (unofficial)
[S8] kushchevd/RayMarching, https://github.com/kushchevd/RayMarching, fetched 2026-10-26 (unofficial)
[S9] erbenpeter/sdf, https://github.com/erbenpeter/sdf, fetched 2026-10-26 (unofficial)
[S10] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
[S11] ollituohenmaa/raymarching-pathtracer, https://github.com/ollituohenmaa/raymarching-pathtracer, fetched 2026-10-26 (unofficial)
[S12] arguskern/lumina-graphics-lab, https://github.com/arguskern/lumina-graphics-lab, fetched 2026-10-26 (unofficial)
[S13] MohammadHossinzehi/sdf-raymarcher, https://github.com/MohammadHossinzehi/sdf-raymarcher, fetched 2026-10-26 (unofficial)
[S14] Spheretracing Basics | Ronja's tutorials, https://www.ronja-tutorials.com/post/043-spheretracing-basics/, fetched 2026-10-27 (unofficial)
[S15] Skipping Spheres: SDF Scaling & Early Ray Termination for Fast Sphere ..., https://diglib.eg.org/items/7f21e58c-639e-4359-bf94-414738612006, fetched 2026-10-27
[S16] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1819/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S17] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1920/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S18] Raymarching Distance Fields: Concepts and Implementation ..., https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
[S19] Raymarching Distance Fields with CUDA, https://www.mdpi.com/2079-9292/10/22/2730, fetched 2026-10-27
[S20] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S21] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S22] jk9g13/LaFortuna-SDF-Ray-marching, https://github.com/jk9g13/LaFortuna-SDF-Ray-marching, fetched 2026-10-27 (unofficial)
[S23] Dionysos199/Ray-marching, https://github.com/Dionysos199/Ray-marching, fetched 2026-10-27 (unofficial)
[S24] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S25] Sample - Ray Marching and Signed Distance Functions, https://github.com/ComputeNode/cyfra/pull/13, fetched 2026-10-27 (unofficial)
[S26] (PDF) Raymarching Distance Fields with CUDA - ResearchGate, https://www.researchgate.net/publication/356081826_Raymarching_Distance_Fields_with_CUDA, fetched 2026-10-27 (unofficial)
[S27] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S28] GPU Ray Marching Techniques, https://www.scribd.com/document/814069988/5-GPU-Ray-Marching, fetched 2026-10-28 (unofficial)
[S29] GPU Ray Marching for Ambient Occlusion, https://www.scribd.com/document/520755804/imm6392, fetched 2026-10-28 (unofficial)
[S30] SDF Raymarching, https://zone.dog/braindump/sdf_marching/, fetched 2026-10-29 (unofficial)
[S31] Raymarching with Fennel and LÖVE · Andrey Listopadov, https://andreyor.st/posts/2020-10-15-raymarching-with-fennel-and-love/, fetched 2026-10-30 (unofficial)
[S32] Volume Raycasting mit OpenCL, https://arxiv.org/abs/1609.01317v1, fetched 2026-10-26 (unofficial)
[S33] The PhaseTree: Multiphase Signed Distance Fields, https://doi.org/10.1145/3811379, fetched 2026-10-26
