# Unidirectional Path Tracing

Also called: Standard Path Tracing Lighting

## Overview
Unidirectional Path Tracing is a Monte Carlo method for estimating light transport by tracing sequences of connected rays (paths) from the camera into the scene, handling both surface scattering and volumetric interactions [S2][S3, unofficial]. It solves the rendering equation by stochastically sampling light paths that connect a pixel on the camera sensor to an emitter, accumulating radiance through throughput vectors updated at each interaction [S1, unofficial][S2]. Unlike bidirectional methods that connect camera and light subpaths, this approach constructs paths solely from the camera boundary to the light source, terminating via Russian Roulette [S3, unofficial]. It sets itself apart from sibling methods like [Volumetric Path Tracing](1863-volumetric-path-tracing.md) by serving as the foundational unidirectional framework that can be extended with specific volume sampling strategies (e.g., delta tracking) or surface shading models, rather than being a specialized volume-only integrator itself [S1, S3, unofficial].

## How it works
**Inputs:**
- Camera parameters (position, orientation, field of view, sensor size) [G].
- Scene geometry (triangles, primitives) and materials (BSDF definitions, emission) [G].
- Light sources (area lights, directional lights, emissive volumes) [G].
- Volume data (if participating media are present), typically stored in 3D textures or voxel grids [S1, unofficial].
- Sampler instance for generating random numbers [G].

**Outputs:**
- Radiance value $L$ for each pixel [S3, unofficial].

**Data Structures:**
- **Ray:** Struct containing `origin` (Vector3), `direction` (Vector3), `tmax` (float), and `throughput` (Vector3, initialized to $(1,1,1)$) [S3, unofficial].
- **Medium Stack:** A stack of pointers to volume mediums, managed via `pushMedium` and `popMedium` to handle nested volumes or surface crossings [S3, unofficial].
- **Materials:** Defined in a constant array. Example layout from [S1, unofficial]: `MATERIALS` of size 5. Each material has `specular` (f32) and `emissive` (bool). Index 0: specular 0.0, not emissive. Index 1: specular 0.0, not emissive. Index 2: specular 0.0, emissive. Index 3: specular 0.9, not emissive. Index 4: specular 1.0, not emissive.
- **Scene Data:** Contains `rayBounces` (u32), `sunEnabled` (u32), `sunDirX/Y/Z` (f32), `sunIntensity` (f32) [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** For each pixel, generate a primary ray from the camera [G]. Initialize `radiance = 0`, `throughput = (1,1,1)`, and `depth = 0` [S3, unofficial].
2.  **Path Loop:** While `depth < maxDepth`:
    a.  **Russian Roulette:** If `depth > 0`, calculate survival probability $p = \min\left(\frac{T_r + T_g + T_b}{3}, 1.0\right)$ where $T$ is the throughput vector [S3, unofficial]. If `sampler.getNext1D() >= p`, break the loop. Otherwise, divide `throughput` by $p$ [S3, unofficial].
    b.  **Intersection:** Trace the ray against the scene geometry [G].
    c.  **Light Hit:** If the ray hits an area light, add `throughput * Le` to `radiance` and break the loop [S3, unofficial].
    d.  **Surface Interaction:** If the ray hits a surface:
        i.  **Shading Normal Check:** Prevent light leaks by checking asymmetry of BSDF. If `wi_ng * wi_ns <= 0` or `wo_ng * wo_ns <= 0`, return 0 (or skip contribution) [S3, unofficial].
        ii. **BSDF Sampling:** Sample the BSDF: $f = \text{sampleBxDF}(-\text{ray.direction}, \text{surfaceInfo}, \text{FROM\_CAMERA}, \text{sampler}, \text{dir}, \text{pdf\_dir})$ [S3, unofficial].
        iii. **Throughput Update:** Update throughput: $T_{new} = T_{old} \cdot \frac{f(\omega_i, \omega_o) \cdot |\cos \theta|}{p(\omega_o)}$ where $f$ is the BSDF, $\theta$ is the angle between the normal and outgoing direction, and $p$ is the PDF [S3, unofficial].
        iv. **Medium Update:** Update the medium stack based on surface crossing using `updateMedium(ray, dir, info)` [S3, unofficial].
        v.  **Ray Update:** Set `ray.origin` to `surfaceInfo.position` and `ray.direction` to `dir` [S3, unofficial].
        vi. **Depth Increment:** If the ray was scattered or reflected/refracted, increment `depth` [S3, unofficial].
    e.  **Volume Interaction (if applicable):** If the ray is in a volume (or hits a volume boundary), sample the distance to the next scattering event using a method such as Woodcock’s Delta Tracking or Ratio Tracking [S4, S6]. If a scattering event occurs, update throughput with the phase function and albedo, and continue the loop with the new direction [S6]. If the ray exits the volume or terminates, handle accordingly [G].
3.  **Accumulation:** Return the accumulated `radiance` for the pixel [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vector3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, scalar): return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)
    def dot(self, other): return self.x * other.x + self.y * other.y + self.z * other.z
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self): l = self.length(); return Vector3(self.x/l, self.y/l, self.z/l) if l > 0 else Vector3(0,0,0)

FROM_CAMERA = "FROM_CAMERA"

def unidirectional_path_tracing(camera, scene, sampler, max_depth=100):
    radiance = Vector3(0, 0, 0)
    ray = camera.sample_ray(sampler)
    throughput = Vector3(1, 1, 1)
    depth = 0
    medium_stack = []

    while depth < max_depth:
        # Russian Roulette for depth > 0
        if depth > 0:
            prob = min((throughput.x + throughput.y + throughput.z) / 3.0, 1.0)
            if sampler.get_next_1d() >= prob:
                break
            throughput = throughput * (1.0 / prob)

        # Intersect ray with scene geometry
        hit = scene.intersect(ray)
        if hit is None:
            break

        # Check if hit an area light
        if hit.is_area_light():
            radiance = radiance + throughput * hit.emitted_radiance
            break

        # Surface interaction
        if hit.has_surface():
            # Light leak prevention: check shading vs geometric normals
            wi = -ray.direction
            wo = hit.sampled_direction # dir from BSDF sampling
            wi_ns = wi.dot(hit.shading_normal)
            wo_ns = wo.dot(hit.shading_normal)
            wi_ng = wi.dot(hit.geometric_normal)
            wo_ng = wo.dot(hit.geometric_normal)
            
            if wi_ng * wi_ns <= 0 or wo_ng * wo_ns <= 0:
                break

            # Sample BSDF
            bsdf_sample = hit.material.sample_bsdf(
                wi, 
                hit.surface_info, 
                FROM_CAMERA, 
                sampler
            )
            dir = bsdf_sample.direction
            pdf_dir = bsdf_sample.pdf
            f = bsdf_sample.f

            # Update throughput
            cos_term = abs(wi.dot(hit.surface_info.normal))
            throughput = throughput * (f * cos_term) / pdf_dir

            # Update medium stack based on surface crossing [S3, unofficial]
            # Standard implementation: push/pop based on surface crossing direction [G]
            if dir.dot(hit.surface_info.normal) > 0:
                medium_stack.append(hit.surface_info.medium)
            else:
                if medium_stack: medium_stack.pop()

            # Ray Update
            ray.origin = hit.surface_info.position
            ray.direction = dir
            depth += 1

        # Volume interaction (if in medium)
        elif hit.is_in_volume():
            # Woodcock Delta Tracking for distance to scatter [S4, S6]
            sigma_t = hit.medium.extinction
            dist = -math.log(1.0 - sampler.get_next_1d()) / sigma_t
            if dist < hit.tmax:
                phase = hit.medium.phase_function(ray.direction, sampler)
                throughput = throughput * phase * hit.medium.albedo
                ray.origin = ray.origin + ray.direction * dist
                ray.direction = hit.medium.sample_scattering_direction(ray.direction, sampler)
                depth += 1
            else:
                break
        else:
            break

    return radiance
```

**Parameters:**
- `maxDepth`: Maximum path length. Default value is 100 [S3, unofficial].
- `rayBounces`: Controls the number of ray bounces in `SceneData` [S1, unofficial].
- `sunEnabled`: Boolean flag to enable/disable directional sun light [S1, unofficial].
- `sunDirX/Y/Z`: Direction of the sun light [S1, unofficial].
- `sunIntensity`: Intensity of the sun light [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Light Leaks:** Occur when shading normals and geometric normals are inconsistent. Prevented by checking the dot product of the incoming/outgoing directions with both normals [S3, unofficial].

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
Use of a path tracing integrator to reconstruct Principled BSDFs, providing an unbiased estimate of the rendering equation and allowing gradients to flow through all physically relevant light transport paths, including indirect bounces and coupled terms [S5, unofficial]. Path tracing is required over compute-efficient integrators like Path Replay Backpropagation because translucent effects and nonlinear interactions with incoming light cannot be captured by the latter [S5, unofficial]. However, path tracing requires more samples per pixel to reconstruct textures used to parameterize the material [S5, unofficial].

### Unidirectional Path Tracing with Null-Scattering MIS
A path sampling technique where a path is constructed from the camera, using a random color component to guide distance and albedo-based scattering event type sampling for the entire path [S3, unofficial]. It combines with Next-Event Estimation (NEE) using Multiple Importance Sampling (MIS) weights derived from exact full path PDFs [S6]. In the dense bunny scene, the method performs better than directional MIS [S6]. In the thin medium, it has a slight performance loss compared to directional MIS due to the higher cost of ratio tracking, but this is small compared to improved efficiency in dense media [S6]. Unlike directional MIS which only considers the pdf of the shadow ray direction for delta tracking, this method uses exact full path PDFs, allowing it to leverage ratio tracking in NEE for better performance in dense media [S6].

### Unidirectional Path Tracing with NEE and Ratio Tracking
In dense media, this method performs better than directional MIS because it leverages the more efficient ratio tracking technique, whereas directional MIS uses delta tracking along shadow rays [S7]. Ratio tracking is more expensive than delta tracking, causing a slight performance loss in thin media compared to directional MIS [S7].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Depends on the scene representation. Voxel-based volumes require significant memory for 3D textures [S1, unofficial].
- **Measured Performance:** An RTX 3090 can run a voxel-based implementation at 4K resolution at an average of 120fps, with dips to 60fps or lower depending on scene complexity [S1, unofficial].
- **Scaling:** Performance degrades with larger worlds and higher resolution [S1, unofficial].
- **Strengths:** Not given in the sources.
- **Limitations:** High variance, requires many samples for noise-free images, slow convergence in complex scenes [S5, unofficial].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Unidirectional Path Tracing traces sequences of connected rays from the camera and/or light source, using stochastic perturbation to simulate surface scattering interactions [S2]. It is useful for studying visible light and any type of electromagnetic radiation due to its ray-based nature [S2]. It is used in differentiable rendering for inverse problems and machine learning [S2][S5, unofficial].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] Differentiable visual computing for inverse problems and machine learning, https://doi.org/10.1038/s42256-023-00743-0, fetched 2026-10-27
[S3] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S4] Fast Voxelization and Level of Detail for Microgeometry Rendering, https://doi.org/10.48550/arxiv.2604.13191, fetched 2026-10-26
[S5] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S6] PDF A null-scattering path integral formulation of light transport, https://cs.dartmouth.edu/~wjarosz/publications/miller19null.pdf, fetched 2026-10-29
[S7] PDF A null-scattering path integral formulation of light transport, https://blogs.autodesk.com/media-and-entertainment/wp-content/uploads/sites/162/s2019_null_path_formulation_rev2.pdf, fetched 2026-10-29
