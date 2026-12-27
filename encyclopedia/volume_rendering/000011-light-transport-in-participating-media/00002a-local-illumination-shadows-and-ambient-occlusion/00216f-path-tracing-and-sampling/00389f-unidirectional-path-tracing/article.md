# Unidirectional Path Tracing

Also called: Standard Path Tracing Lighting

## Overview
Unidirectional Path Tracing is a Monte Carlo method that estimates radiance by tracing sequences of connected rays (paths) from the camera into the scene, handling surface scattering and volumetric interactions to synthesize images by collecting light paths that connect a pixel to an emitter [S2][S3, unofficial]. It sets itself apart from bidirectional methods by constructing paths solely from the camera side, and from pure ray marching by explicitly handling BSDF sampling and Russian Roulette termination for global illumination [S3, unofficial]. It builds on [Light transport in participating media](32-light-transport-in-participating-media.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera parameters (position, orientation, lens properties), scene geometry (primitives, materials), light sources (area lights, environment maps), and a random number generator (sampler) [G].
*   **Output:** Radiance value $L$ for a pixel [S3, unofficial].

**Data Structures:**
*   **Ray:** Contains `origin` (Vec3), `direction` (Vec3), `tmax` (float), and `throughput` (Vec3, initialized to $(1,1,1)$) [S3, unofficial].
*   **Medium Stack:** A stack of pointers to medium objects, managed via `pushMedium` and `popMedium` to handle surface crossings between different participating media [S3, unofficial].
*   **Material Definition:** Materials are often defined in a constant array. For example, a `MATERIALS` array of size 5 may define properties like `specular` (f32) and `emissive` (bool) [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Set radiance $L = 0$, ray throughput $T = (1, 1, 1)$, and path depth $d = 0$ [S3, unofficial].
2.  **Ray Generation:** Generate a primary ray from the camera through the pixel center (and lens aperture if depth of field is enabled) [G].
3.  **Path Loop:** While $d < \text{maxDepth}$ (default 100) [S3, unofficial]:
    a.  **Russian Roulette:** If $d > 0$, calculate survival probability $p = \min\left(\frac{T_r + T_g + T_b}{3}, 1.0\right)$ [S3, unofficial]. If a random sample $u \ge p$, terminate the path [S3, unofficial]. Otherwise, update throughput $T \leftarrow T / p$ [S3, unofficial].
    b.  **Intersection:** Trace the ray to find the closest hit point $\mathbf{p}$ and surface normal $\mathbf{n}$ [G].
    c.  **Light Check:** If the hit primitive is an area light, add $T \cdot L_e$ to $L$ and break the loop [S3, unofficial].
    d.  **BSDF Sampling:** If the hit primitive has a surface, sample the BSDF to get a new direction $\omega_o$ and PDF $p(\omega_o)$ [S3, unofficial].
    e.  **Medium Update:** Update the medium stack based on the surface crossing (entering or leaving a volume) [S3, unofficial].
    f.  **Ray Update:** Set ray origin to $\mathbf{p}$ and direction to $\omega_o$ [S3, unofficial].
    g.  **Depth Increment:** If the ray was scattered or reflected/refracted, increment $d$ [S3, unofficial].
4.  **Return:** Return accumulated radiance $L$ [S3, unofficial].

**Formulas:**
*   **Russian Roulette Survival Probability:** $p = \min\left(\frac{T_r + T_g + T_b}{3}, 1.0\right)$ where $T$ is the throughput vector [S3, unofficial].
*   **Throughput Update for BSDF:** $T_{new} = T_{old} \cdot \frac{f(\omega_i, \omega_o) \cdot |\cos \theta|}{p(\omega_o)}$ where $f$ is the BSDF, $\theta$ is the angle between the normal and outgoing direction, and $p(\omega_o)$ is the PDF of the sampled direction [S3, unofficial].

**Parameters:**
*   `maxDepth`: Maximum path length. Default value is 100 [S3, unofficial].
*   `rayBounces`: Controls the number of ray bounces in `SceneData` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Light Leaks:** Prevented by checking the asymmetry of the BSDF using shading normals ($\mathbf{n}_s$) and geometric normals ($\mathbf{n}_g$). If $\mathbf{w}_i \cdot \mathbf{n}_g \le 0$ or $\mathbf{w}_o \cdot \mathbf{n}_g \le 0$, return 0 [S3, unofficial].
*   **Precision:** Floating-point errors in ray origin offset can cause self-intersection; a small epsilon offset is typically applied [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, scalar): return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __truediv__(self, scalar): return Vec3(self.x / scalar, self.y / scalar, self.z / scalar)
    def dot(self, other): return self.x * other.x + self.y * other.y + self.z * other.z

def unidirectional_path_tracing(camera, scene, sampler, max_depth=100):
    radiance = Vec3(0.0, 0.0, 0.0)
    throughput = Vec3(1.0, 1.0, 1.0)
    depth = 0
    ray = camera.sample_ray(sampler)
    medium_stack = []

    while depth < max_depth:
        # Russian Roulette
        if depth > 0:
            survival_prob = min((throughput.x + throughput.y + throughput.z) / 3.0, 1.0)
            if sampler.get_next_1d() >= survival_prob:
                break
            throughput = throughput / survival_prob

        # Intersection
        hit = scene.intersect(ray)
        if hit is None:
            break

        # Light Check
        if hit.is_area_light:
            radiance = radiance + throughput * hit.emitted_radiance
            break

        # BSDF Sampling
        if hit.has_surface:
            f, pdf, dir_out = hit.bsdf.sample(ray.direction, hit.normal, sampler)
            cos_theta = abs((-ray.direction).dot(hit.normal))
            throughput = throughput * (f * cos_theta) / pdf
            ray.origin = hit.position
            ray.direction = dir_out
            depth += 1

        # Medium Update
        # Update medium stack based on surface crossing using pushMedium/popMedium [S3, unofficial]

    return radiance
```

## Subtopics

### [Volumetric Path Tracing](1863-volumetric-path-tracing.md)
A Monte Carlo method for simulating light transport in participating media by modeling color-dependent absorption and scattering. It extends classical path tracing by allowing rays to enter volumetric regions, sample scattering events within the medium, and continue random walks after each scattering interaction to support multiple scattering. Unlike its sibling [Unidirectional Volume Boundary Estimator](3538-unidirectional-volume-boundary-estimator.md), which focuses on boundary estimation, or [Volumetric-Primitives Path Tracer](4107-volumetric-primitives-path-tracer.md), which uses primitives for acceleration, this method relies on delta tracking for volume sampling and does not perform explicit light sampling or handle surface scattering. It is primarily used for computing ground-truth results when debugging more sophisticated algorithms due to its simplicity and higher variance compared to light-sampling integrators.

### [Unidirectional Volume Boundary Estimator](3538-unidirectional-volume-boundary-estimator.md)
The Unidirectional Volume Boundary Estimator is a Monte Carlo method that samples volume boundary paths by building a main path from the detector to the light, then constructing side paths from main path vertices to the volume boundary and then to the light. It solves the problem of efficiently sampling paths where a scattering event occurs exactly on a volume boundary (interface). It sets itself apart from its sibling, the [Bidirectional Volume Boundary Estimator](4773-bidirectional-volume-boundary-estimator.md), by constructing the path unidirectionally: it samples the main path first and then the boundary vertex, whereas the bidirectional variant samples the boundary vertex first and connects it to both light and camera.

### [Volumetric-Primitives Path Tracer](4107-volumetric-primitives-path-tracer.md)
A forward rendering method for scattering and emissive media that models the scene as a collection of 3D kernel-based volumetric primitives and uses ray tracing to compute light transport, supporting multiple scattering via Next-Event Estimation. Unlike [Volumetric Path Tracing](1863-volumetric-path-tracing.md) which typically relies on voxel grids or implicit fields requiring numerical integration, VPPT provides closed-form analytical solutions for transmittance and free-flight sampling, eliminating Monte Carlo noise for single-scattering events and enabling efficient hardware-accelerated traversal. It maintains 3D volumetric density and integrates physically, preserving reciprocity and avoiding the view-dependent ordering artifacts and popping seen in delta-function approximations like [3D Gaussian Splatting](https://nvlabs.github.io/3dgs/).

### [Unidirectional Differentiable Path Tracing](7780-unidirectional-differentiable-path-tracing.md)
Unidirectional Differentiable Path Tracing is an algorithm to estimate the interior integral of the differential path integral using unidirectional path tracing, computing both the radiometric measurement $L$ and its scene derivative $\dot{L}$. It builds on [Unidirectional Path Tracing](2558-unidirectional-path-tracing.md) by propagating derivatives alongside throughput values, enabling gradient-based optimization of scene parameters. Unlike [Bidirectional Differentiable Path Tracing](23801-bidirectional-differentiable-path-tracing.md), which combines camera and light subpaths, this method traces rays solely from a fixed boundary segment to the light source.

### [Path-Space Correlated Rendering](11168-path-space-correlated-rendering.md)
Path-Space Correlated Rendering is a technique that introduces correlation in path space by evaluating two states of the scene (typically the current and a previous state) simultaneously during a single path trace pass. This allows for the computation of gradients or differences between states, enabling the use of control variates for variance reduction in inverse rendering and optimization tasks. It sets itself apart from standard unidirectional path tracing by maintaining dual radiance accumulators and beta weights to track the contribution of both the current and previous scene configurations within the same ray traversal.

### [Path Tracing with Sample Streaming](22587-path-tracing-with-sample-streaming.md)
Path Tracing with Sample Streaming is a unidirectional path tracing algorithm that maintains a single active ray alternating between scattering and shadow states, using Woodcock tracking for distance sampling and sample streaming for batch inference. It decouples sample coordinate computation from shading logic to optimize GPU memory coalescing when evaluating high-cost volume representations.

### [Forward Path Tracing for Participating Media](23974-forward-path-tracing-for-participating-media.md)
Forward Path Tracing for Participating Media is a Monte Carlo integration method that estimates radiance in participating media by generating light paths starting from the light source. It differs from backward path tracing by tracing rays from the light source through the medium, scattering at volume interactions, and terminating when the path hits the detector or leaves the medium.

### CPU-based Volumetric Path Tracing with MIS
A rendering technique using a CPU-based volumetric path tracer with Multiple Importance Sampling (MIS) to render generated volumetric data across different LoDs [S4]. It uses Woodcock’s Delta Tracking technique for transmittance estimation during the path tracing process [S4].

### Path Tracing Integrator for Material Reconstruction
Use of a path tracing integrator to reconstruct Principled BSDFs, providing an unbiased estimate of the rendering equation and allowing gradients to flow through all physically relevant light transport paths, including indirect bounces and coupled terms [S5, unofficial]. Path tracing is required over compute-efficient integrators like Path Replay Backpropagation because translucent effects and nonlinear interactions with incoming light cannot be captured by the latter [S5, unofficial]. However, it requires more samples per pixel to reconstruct textures used to parameterize the material [S5, unofficial].

### Unidirectional Path Tracing with Null-Scattering MIS
A path sampling technique where a path is constructed from the camera, using a random color component to guide distance and albedo-based scattering event type sampling for the entire path [S6]. It combines with Next-Event Estimation (NEE) using Multiple Importance Sampling (MIS) weights derived from exact full path PDFs [S6]. In dense media, it performs better than directional MIS because it leverages ratio tracking in NEE, whereas directional MIS only considers the pdf of the shadow ray direction for delta tracking [S6]. In thin media, it has a slight performance loss due to the higher cost of ratio tracking, but this is small compared to improved efficiency in dense media [S6].

### Unidirectional Path Tracing with NEE and Ratio Tracking
In dense media, this method performs better than directional MIS because it leverages the more efficient ratio tracking technique, whereas directional MIS uses delta tracking along shadow rays [S7]. Ratio tracking is more expensive than delta tracking, causing a slight performance loss in thin media compared to directional MIS [S7].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of bounces and samples per pixel [G]. The cost increases with scene complexity (number of primitives) and the density of participating media [G].
*   **Memory Complexity:** Low, primarily storing the scene graph and material data [G]. The path depth is limited by `maxDepth` [S3, unofficial].
*   **Performance:** On an RTX 3090, a related voxel-based path tracer runs at 4K with an average of 120fps, dipping to 60fps or lower depending on scene complexity [S1, unofficial].
*   **Strengths:** Physically accurate, unbiased estimate of the rendering equation; allows gradients to flow through all physically relevant light transport paths [S5, unofficial]. Useful for studying visible light and any type of electromagnetic radiation due to its ray-based nature [S2].
*   **Limitations:** Requires more samples per pixel to reconstruct textures used to parameterize the material [S5, unofficial].
*   **When to use:** Used for rendering generated volumetric data across different levels of detail [S4].
*   **When not to use:** Requires a powerful GPU to run at a smooth framerate [S1, unofficial].

## Background
Path tracing was introduced as an algorithmic realization of ray tracing that traces sequences of connected rays to simulate global illumination [S2]. It is used for studying visible light and other electromagnetic radiation due to its ray-based nature [S2]. Modern implementations often extend it to handle participating media using techniques like delta tracking [S4].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] Differentiable visual computing for inverse problems and machine learning, https://doi.org/10.1038/s42256-023-00743-0, fetched 2026-10-27
[S3] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S4] Fast Voxelization and Level of Detail for Microgeometry Rendering, https://doi.org/10.48550/arxiv.2604.13191, fetched 2026-10-26
[S5] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S6] PDF A null-scattering path integral formulation of light transport, https://cs.dartmouth.edu/~wjarosz/publications/miller19null.pdf, fetched 2026-10-29
[S7] PDF A null-scattering path integral formulation of light transport, https://blogs.autodesk.com/media-and-entertainment/wp-content/uploads/sites/162/s2019_null_path_formulation_rev2.pdf, fetched 2026-10-29
