# Path Tracing with Volume Interaction

Also called: Path Tracing for Volume Lighting

## Overview
Path Tracing with Volume Interaction is a global illumination algorithm that handles both surface and participating media intersections within a single unified framework, using Russian Roulette for path termination and a power heuristic for light sampling [S1, unofficial]. Unlike methods that treat volumes as opaque shells or rely solely on single-scattering approximations, this method supports multiple scattering by allowing light paths to randomly traverse the medium until they reach a point, analogous to indirect illumination in surface rendering [S2, unofficial]. It distinguishes itself by dynamically deciding at each volume intersection whether to treat the interaction as a surface (BRDF) or isotropic scattering based on local density gradients, enabling efficient simulation of complex volumetric effects without requiring separate rendering passes for solids and media [S1, unofficial].

## How it works
**Inputs:** Scene geometry, materials, volume data structure, light sources, camera ray, and settings including `minDepth`, `maxDepth`, `gradientFactor`, `stepSize`, and `backgroundLight` [S1, unofficial].
**Outputs:** Accumulated radiance color for the pixel [S1, unofficial].
**Data Structures:** `ScatterEvent` stores `position`, `normal`, `iorI`, `iorO`, and `inputDir` [S1, unofficial]. `LightHit` stores `colour`, `direction`, `distance`, and `pdf` [S1, unofficial]. `Sampler` provides `nextFloat()` for uniform random numbers in $[0, 1)$ [S1, unofficial].

**Algorithm Steps:**
1. Initialize throughput $\mathbf{T} = (1.0, 1.0, 1.0)$ and accumulated color $\mathbf{C} = (0, 0, 0)$ [S1, unofficial].
2. Set initial index of refraction $iorI = 1.0$ (air) [S1, unofficial].
3. Loop for `bounces` from $0$ to `maxDepth` - 1 [S1, unofficial].
4. Intersect the current ray with the scene [S1, unofficial].
5. If no intersection is found, add $\mathbf{T} \times \text{backgroundLight}$ to $\mathbf{C}$ and break the loop [S1, unofficial].
6. If the intersection is a Volume type, compute the local position relative to the volume origin, get the gradient $\mathbf{g} = \nabla V$ to determine the surface normal $\mathbf{n}$ and magnitude $|\mathbf{g}|$, and sample the volume intensity $I$ [S1, unofficial].
7. Calculate the probability of treating the interaction as a surface using the formula below [S1, unofficial].
8. If `sampler.nextFloat()` < $P_{\text{BRDF}}$, treat as surface: shift position along normal $\mathbf{n}$ by `stepSize`, multiply throughput $\mathbf{T}$ by the transfer function's RGBA output, and retrieve the material from the transfer function [S1, unofficial].
9. If `sampler.nextFloat()` >= $P_{\text{BRDF}}$, treat as isotropic: multiply throughput $\mathbf{T}$ by $2.0$ and create an Isotropic material with the transfer function's color [S1, unofficial].
10. If the intersection is a Surface type, retrieve the material from `scene.materials` using `intersection.materialID` [S1, unofficial].
11. If the material has a light source and (`bounces` == 0 or sampled lobe is Specular), add $\mathbf{T} \times \text{hitLight} \rightarrow \text{getEmittance}(\text{interaction})$ to $\mathbf{C}$ [S1, unofficial].
12. Add direct lighting contribution: $\mathbf{C} += \mathbf{T} \times \text{SampleOneLight}(\text{interaction}, \text{scene}, \text{material}, \text{hitLight}, \text{settings}, \text{sampler})$ [S1, unofficial].
13. Sample the next direction from the material [S1, unofficial].
14. If the PDF is not a valid number (e.g., parallel direction), resample until a valid PDF is obtained [S1, unofficial].
15. Update throughput: $\mathbf{T} *= \text{material} \rightarrow \text{evaluate}(\text{interaction}) / \text{pdf}$ [S1, unofficial].
16. If the sampled lobe is SpecularTransmission, update $iorI = iorO$ [S1, unofficial].
17. Create the new ray: origin = `interaction.position`, direction = `interaction.inputDir` (the sampled direction), minT = `RAY_EPS` [S1, unofficial].
18. Perform Russian Roulette if `bounces` >= `minDepth` - 1: calculate $p$ as the maximum component of throughput [S1, unofficial].
19. If `sampler.nextFloat()` > $p$, break the loop [S1, unofficial]. Otherwise, divide throughput by $p$ [S1, unofficial].
20. Return the final color divided by $(1 + \text{bounces})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def max(self): return max(self.x, self.y, self.z)

class Ray:
    def __init__(self, origin, direction, min_t): self.origin, self.direction, self.min_t = origin, direction, min_t

class IsotropicMaterial:
    def __init__(self, color): self.color = color
    def sample(self, hit, sampler): return Vec3(sampler.nextFloat()-0.5, sampler.nextFloat()-0.5, sampler.nextFloat()-0.5)
    def pdf(self, hit, dir): return 1.0 / (4.0 * math.pi)
    def evaluate(self, hit, dir): return self.color

def path_trace_volume(scene, camera_ray, settings, sampler):
    throughput = Vec3(1.0, 1.0, 1.0)
    color = Vec3(0.0, 0.0, 0.0)
    iorI = 1.0
    RAY_EPS = 1e-4

    for bounces in range(settings.maxDepth):
        hit = scene.intersect(camera_ray)
        if hit is None:
            color = color + throughput * settings.backgroundLight
            break

        if hit.type == "VOLUME":
            local_pos = hit.position - hit.volume.origin
            grad = hit.volume.gradient(local_pos)
            normal = grad / grad.length()
            magnitude = grad.length()
            intensity = hit.volume.intensity(local_pos)
            probBRDF = 1.0 - math.exp(-settings.gradientFactor * (magnitude / intensity))

            if sampler.nextFloat() < probBRDF:
                hit.position = hit.position + normal * settings.stepSize
                throughput = throughput * hit.volume.transfer_function_rgba(local_pos)
                material = hit.volume.transfer_function.material(local_pos)
            else:
                throughput = throughput * 2.0
                material = IsotropicMaterial(hit.volume.transfer_function.color(local_pos))
        else:
            material = scene.materials[hit.materialID]

        if material.is_emissive and (bounces == 0 or material.sampled_lobe == "SPECULAR"):
            color = color + throughput * material.get_emittance(hit)

        # Direct lighting sampling: implementation details not provided in sources [G]

        sampled_dir = material.sample(hit, sampler)
        pdf = material.pdf(hit, sampled_dir)
        if not math.isfinite(pdf):
            sampled_dir = material.sample(hit, sampler)
            pdf = material.pdf(hit, sampled_dir)

        throughput = throughput * material.evaluate(hit, sampled_dir) / pdf

        if material.sampled_lobe == "SPECULAR_TRANSMISSION":
            iorI = hit.iorO

        camera_ray = Ray(hit.position, sampled_dir, min_t=RAY_EPS)

        if bounces >= settings.minDepth - 1:
            p = throughput.max()
            if sampler.nextFloat() > p:
                break
            else:
                throughput = throughput / p

    return color / (1.0 + bounces)
```

**Formulas:**
*   Surface/Volume interaction probability: $P_{\text{BRDF}} = 1.0 - \exp(-\text{gradientFactor} \cdot \frac{|\mathbf{g}|}{I})$, where $|\mathbf{g}|$ is the gradient magnitude and $I$ is the sampled volume intensity [S1, unofficial].

**Parameters:**
*   `minDepth`: The minimum number of bounces before Russian Roulette can terminate the path [S1, unofficial].
*   `maxDepth`: The maximum number of bounces allowed for the path [S1, unofficial].
*   `gradientFactor`: Scales the gradient magnitude relative to intensity to determine surface probability [S1, unofficial].
*   `stepSize`: Offset distance applied along the volume gradient normal when treating an intersection as a surface [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Parallel Directions:** When sampling directions, if the resulting PDF is invalid (e.g., zero or NaN due to parallel vectors), the algorithm must resample until a valid PDF is obtained [S1, unofficial].
*   **Heterogeneous Media:** The basic path tracing step assumes homogeneous media between steps [S2, unofficial]. For heterogeneous media, techniques like Woodcock tracking are required to maintain unbiased accuracy [S2, unofficial].
*   **Mie Scattering:** If using the Mie phase function, importance sampling is required due to the strong forward peak [S2, unofficial].

## Subtopics

### [Emissive Volume Rendering](3398-emissive-volume-rendering.md)
Emissive Volume Rendering extends path tracing algorithms to support participating media that emit light, enabling the simulation of radiative transfer within volumetric emitters. It distinguishes itself by integrating volume emission sampling directly into the medium interaction routines, requiring only minimal code changes to existing integrators, while avoiding the performance penalties of direct solid-angle-to-volume PDF conversion for Multiple Importance Sampling (MIS). Choose this variant when simulating glowing media like fire, fog, or plasma where emission is a primary visual component.

### [Neural Photon Field Rendering](3427-neural-photon-field-rendering.md)
Neural Photon Field Rendering is a GPU-based path tracing method that estimates direct illumination via standard ray-marching techniques and approximates indirect global illumination by querying a pre-trained neural field. Unlike traditional path tracers that recursively trace secondary rays for global illumination, this method computes only the first volume interaction and uses the neural network to predict the incoming radiance $L_i$ from the rest of the scene. It builds on [Path Tracing with Volume Interaction](3320-path-tracing-with-volume-interaction.md) and differs from [Emissive Volume Rendering](3398-emissive-volume-rendering.md) by explicitly decoupling direct and indirect terms via a learned photon field. Choose this variant when real-time or near-real-time indirect volumetric lighting is required and a pre-trained neural field is available.

### Woodcock Tracking
Woodcock Tracking is a technique used during integration over the sphere for each step along the ray to get unbiased results for heterogeneous media [S2, unofficial]. It allows for proper physically based integration in media where the extinction coefficient varies spatially, avoiding the assumption of homogeneity between ray steps [S2, unofficial]. Choose this variant when rendering participating media with non-uniform density distributions to maintain unbiased accuracy [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Path tracing is inherently expensive, with complexity proportional to the number of bounces and the cost of sampling lights and materials [S2, unofficial]. Volume interactions add overhead due to gradient calculations and density sampling [S2, unofficial].
*   **Memory Complexity:** Depends on the scene graph, volume data structures, and material storage [G].
*   **Performance:** Path tracing for volumes is expensive because light can take random paths in the media until it reaches the point, analogous to indirect illumination in surface rendering [S2, unofficial].
*   **Strengths:** Handles multiple scattering, complex lighting interactions between surfaces and volumes, and supports various material types (BRDF, BSDF, phase functions) in a unified framework [S1, unofficial].
*   **Limitations:** High computational cost, especially for multiple scattering in dense media. Requires careful handling of heterogeneous media (e.g., Woodcock tracking) and anisotropic phase functions (e.g., Mie importance sampling) [S2, unofficial].
*   **When to Use:** When realistic global illumination effects in participating media are required, and computational resources allow for the high cost of multiple scattering [S2, unofficial].
*   **When Not to Use:** For real-time applications where performance is critical, or when single-scattering approximations are sufficient for the visual effect [S2, unofficial].

## Background
Path tracing with volume interaction is a generalization of Whitted-style ray tracing and standard path tracing to include participating media [S2, unofficial]. The specific implementation details described here, including the probabilistic decision between surface and volume interactions based on gradients, are derived from practical implementations in open-source path tracers [S1, unofficial]. The concept of using path tracing for volumes to handle multiple scattering is discussed in community resources and presentations on physically based rendering [S2, unofficial].

## Sources
[S1] thewildnath/PathTracer, https://github.com/thewildnath/PathTracer, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering (Path Tracing & Real-Time), https://computergraphics.stackexchange.com/questions/4412, fetched 2026-10-30 (unofficial)
