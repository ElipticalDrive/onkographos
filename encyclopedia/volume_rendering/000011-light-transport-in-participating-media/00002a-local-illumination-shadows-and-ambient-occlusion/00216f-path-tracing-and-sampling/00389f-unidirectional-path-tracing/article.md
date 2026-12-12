# Unidirectional Path Tracing
Also called: Standard Path Tracing Lighting
## Overview
Unidirectional path tracing is a Monte Carlo method for estimating the rendering equation by tracing sequences of connected rays (paths) from the camera and/or light source into the scene, handling surface scattering and volumetric interactions to synthesize images [S2][S3, unofficial]. It sets itself apart from bidirectional methods by constructing paths unidirectionally, and from local illumination techniques by explicitly simulating multiple bounces via throughput accumulation and Russian Roulette termination [S2][S3, unofficial].
## How it works
**Inputs:** Camera parameters (position, orientation, lens properties), scene geometry (primitives, materials), light sources (emission $L_e$), and sampling state [G].
**Outputs:** Radiance value $L$ for each pixel [G].

**Data Structures:**
*   `Ray`: Struct containing `origin` (Vec3f), `direction` (Vec3f), `throughput` (Vec3f, initialized to $(1,1,1)$), `mediums` (stack of Medium pointers via `pushMedium`/`popMedium`), and `tmax` (float, implied by intersection) [S3, unofficial].
*   `SurfaceInfo`: Struct containing `position` (Vec3f), `normal` (Vec3f), `shading_normal` (Vec3f), `geometric_normal` (Vec3f), and material index [S3, unofficial].
*   `Sampler`: Object providing uniform random numbers via `getNext1D()` and `getNext2D()` [S3, unofficial].

**Parameters:**
*   `maxDepth`: Maximum path length. Default value is 100 [S3, unofficial].
*   `rayBounces`: Controls the maximum number of bounces in `SceneData` [S1, unofficial].

**Algorithm Steps:**
1.  Initialize radiance $L = 0$, ray throughput $T = (1, 1, 1)$, and depth $d = 0$ [S3, unofficial].
2.  Loop while $d < \text{maxDepth}$:
    a.  **Russian Roulette:** If $d > 0$, calculate survival probability $p = \min\left(\frac{T_r + T_g + T_b}{3}, 1.0\right)$ [S3, unofficial]. If `sampler.getNext1D()` $\ge p$, break loop. Otherwise, update $T \leftarrow T / p$ [S3, unofficial].
    b.  **Intersection:** Trace ray. If no hit, break loop.
    c.  **Light Sampling:** If the hit primitive is an area light, add $T \cdot L_e$ to $L$ and break loop [S3, unofficial].
    d.  **Surface Interaction:** If the hit primitive has a surface:
        i.  **Light Leak Prevention:** Check asymmetry of BSDF using shading normals ($n_s$) and geometric normals ($n_g$). If $w_i \cdot n_g \le 0$ or $w_o \cdot n_g \le 0$ (where $w$ is the direction vector relative to the normal), return 0 contribution to prevent light leaks [S3, unofficial].
        ii. **BSDF Sampling:** Sample the Bidirectional Scattering Distribution Function (BSDF). Let $f(\omega_i, \omega_o)$ be the BSDF value, $\omega_i$ be the incoming direction, $\omega_o$ be the outgoing direction (ray direction), and $p(\omega_o)$ be the PDF of the sampled direction [S3, unofficial].
        iii. **Throughput Update:** Update throughput:
        $$ T_{new} = T_{old} \cdot \frac{f(\omega_i, \omega_o) \cdot |\cos \theta|}{p(\omega_o)} $$
        where $\theta$ is the angle between the surface normal and the outgoing direction $\omega_o$ [S3, unofficial].
        iv. Update ray origin to `surfaceInfo.position` and direction to the sampled $\omega_o$ [S3, unofficial].
        v. Update medium stack based on surface crossing using `updateMedium(ray, dir, info)` [S3, unofficial].
        vi. Set flag `is_reflected_or_refracted = true` [S3, unofficial].
    e.  **Depth Increment:** If the ray was scattered (volumetric) or reflected/refracted (surface), increment depth $d$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def unidirectional_path_tracing(camera, scene, sampler):
    radiance = [0.0, 0.0, 0.0]
    ray_origin = camera.sample_origin(sampler)
    ray_direction = camera.sample_direction(sampler)
    throughput = [1.0, 1.0, 1.0]
    depth = 0
    max_depth = 100

    while depth < max_depth:
        # Russian Roulette
        if depth > 0:
            prob = min((throughput[0] + throughput[1] + throughput[2]) / 3.0, 1.0)
            if sampler.get_next_1d() >= prob:
                break
            throughput = [t / prob for t in throughput]

        # Intersection
        hit = scene.intersect(ray_origin, ray_direction)
        if hit is None:
            break

        # Area Light Check
        if hit.is_area_light:
            radiance = [radiance[i] + throughput[i] * hit.emission[i] for i in range(3)]
            break

        # Surface Interaction
        if hit.has_surface:
            # Light leak prevention
            wo = ray_direction
            wi = sample_bsdf(hit.material, wo, sampler)
            if dot(wi, hit.geometric_normal) * dot(wi, hit.shading_normal) <= 0 or \
               dot(wo, hit.geometric_normal) * dot(wo, hit.shading_normal) <= 0:
                break

            pdf = get_bsdf_pdf(hit.material, wo, wi)
            f = evaluate_bsdf(hit.material, wo, wi)
            cos_theta = abs(dot(wo, hit.normal))

            # Throughput update
            throughput = [throughput[i] * (f * cos_theta / pdf) for i in range(3)]

            # Update ray
            ray_origin = hit.position
            ray_direction = wi

            # Update medium stack
            update_medium_stack(ray_direction, hit)

            depth += 1
        else:
            break

    return radiance

def sample_bsdf(material, wo, sampler):
    # Standard BSDF sampling logic [G]
    return normalize(material.sample_direction(wo, sampler))

def get_bsdf_pdf(material, wo, wi):
    # Standard BSDF PDF evaluation [G]
    return material.pdf(wo, wi)

def evaluate_bsdf(material, wo, wi):
    # Standard BSDF evaluation [G]
    return material.evaluate(wo, wi)

def update_medium_stack(direction, hit):
    # Update volume density stack based on surface crossing [G]
    pass

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return [v[0]/length, v[1]/length, v[2]/length]
```
## Subtopics

### CPU-based Volumetric Path Tracing with MIS
A rendering technique using a CPU-based volumetric path tracer with Multiple Importance Sampling (MIS) to render generated volumetric data across different Levels of Detail (LoDs) [S4]. It uses Woodcock’s Delta Tracking technique for transmittance estimation during the path tracing process [S4].

### Path Tracing Integrator for Material Reconstruction
Uses a path tracing integrator to reconstruct Principled BSDFs, providing an unbiased estimate of the rendering equation and allowing gradients to flow through all physically relevant light transport paths, including indirect bounces and coupled terms [S5, unofficial]. It is required over compute-efficient integrators like Path Replay Backpropagation because translucent effects and nonlinear interactions with incoming light cannot be captured by the latter [S5, unofficial]. A pitfall is that it requires more samples per pixel to reconstruct textures used to parameterize the material [S5, unofficial].

### Unidirectional Path Tracing with Null-Scattering MIS
A path sampling technique where a path is constructed from the camera, using a random color component to guide distance and albedo-based scattering event type sampling for the entire path [S6]. It combines with Next-Event Estimation (NEE) using Multiple Importance Sampling (MIS) weights derived from exact full path PDFs [S6]. Unlike directional MIS which only considers the pdf of the shadow ray direction for delta tracking, this method uses exact full path PDFs, allowing it to leverage ratio tracking in NEE for better performance in dense media [S6]. In dense media, it performs better than directional MIS; in thin media, it has a slight performance loss due to the higher cost of ratio tracking [S6].

### Unidirectional Path Tracing with NEE and Ratio Tracking
In dense media, this method performs better than directional MIS because it leverages the more efficient ratio tracking technique, whereas directional MIS uses delta tracking along shadow rays [S7]. Ratio tracking is more expensive than delta tracking, causing a slight performance loss in thin media compared to directional MIS [S7].

## Operating characteristics
It requires a powerful GPU for real-time framerates at high resolutions (e.g., 4K on RTX 3090 averages ~120fps for simple voxel scenes) [S1, unofficial]. It is suitable for ground-truth rendering and debugging due to its simplicity, but suffers from higher variance compared to light-sampling integrators [S4]. It is useful for studying visible light and any type of electromagnetic radiation due to its ray-based nature [S2].
## Background
Originating from the foundational work on ray tracing and path tracing in the 1980s and 1990s, this method is the standard algorithmic realization of simulating light transport via stochastic perturbation of ray paths [S2]. It is widely used in offline rendering and differentiable rendering pipelines for inverse problems [S2][S5, unofficial].
## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] Differentiable visual computing for inverse problems and machine learning, https://doi.org/10.1038/s42256-023-00743-0, fetched 2026-10-27
[S3] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S4] Fast Voxelization and Level of Detail for Microgeometry Rendering, https://doi.org/10.48550/arxiv.2604.13191, fetched 2026-10-26
[S5] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S6] PDF A null-scattering path integral formulation of light transport, https://cs.dartmouth.edu/~wjarosz/publications/miller19null.pdf, fetched 2026-10-29
[S7] PDF A null-scattering path integral formulation of light transport, https://blogs.autodesk.com/media-and-entertainment/wp-content/uploads/sites/162/s2019_null_path_formulation_rev2.pdf, fetched 2026-10-29
