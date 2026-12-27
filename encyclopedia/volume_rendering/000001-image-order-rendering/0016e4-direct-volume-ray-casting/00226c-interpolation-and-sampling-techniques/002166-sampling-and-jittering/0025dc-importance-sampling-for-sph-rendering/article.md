# Importance Sampling for SPH Rendering

Also called: Non-uniform particle sampling, Stochastic Sampling for SPH Rendering, Stochastic sampling

## Overview
Importance Sampling for SPH Rendering is a technique to increase rendering performance by reducing the number of particles used during rendering, using a non-uniform sampling strategy based on data importance and view-dependent criteria [S1]. It solves the problem of high computational cost when rendering large, unstructured Smoothed Particle Hydrodynamics (SPH) datasets by ensuring that particles in complex regions (e.g., phase interfaces, vortices) are sampled more densely than those in homogeneous areas [S1]. It differs from [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by avoiding equal-time high-error trade-offs [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** SPH particle dataset (positions, attributes, phases), camera parameters, transfer functions, and sampling parameters $p_{min}$ and $p_{max}$ [S1].
*   **Output:** Rendered image with reduced noise and artifacts in critical regions, achieved by selectively accessing a subset of particles per ray [S1].

**Data Structures:**
*   **Particle Data:** Standard SPH structure containing position $\mathbf{x}_i$, attributes (e.g., density, temperature), and phase identifier [S1].
*   **Data Importance Grid/Array:** A precomputed value $p_i$ for each particle $i$, representing the static importance of that particle based on local attribute complexity and phase interface presence [S1].
*   **View-Dependent Criterion:** A dynamic value $p_t$ calculated per pixel or ray segment based on view-dependent factors (e.g., accumulated opacity or depth) [S1].

**Parameters:**
*   $p_{min}$: Minimal sampling probability. Controls render time significantly. Recommended value is 0.01 to avoid high sampling error at phase interfaces [S1].
*   $p_{max}$: Maximal sampling probability. Controls rendering error with least effect on render times [S1]. Should be assigned to high values to increase the range of sampling probabilities [S1].

**Steps:**
1.  **Precompute Data Importance ($p_i$):** Calculate a static importance value for each particle [S1]. This value is low for homogeneous areas and high for complex regions like phase interfaces and vortices [S1]. This step is fast (<30ms) compared to volume resampling preprocessing [S1].
2.  **Determine Sampling Probability ($p$):** For each ray marching step, combine the precomputed data importance $p_i$ with the view-dependent criterion $p_t$ to determine the per-pixel particle access probability $p$ [S1]. The specific combination formula is not provided, but it results in varying probabilities [S1].
3.  **Stochastic Particle Selection:** Based on the calculated probability $p$, randomly decide whether to access and render the current particle [S1]. If accessed, use the particle's attributes for shading [S1].
4.  **Handle Phase Interfaces and Shading:**
    *   If a phase transition leading to surface shading is detected during ray marching, use a constant sampling probability of one ($p=1$) for the iterative search for the surface position $x_s$ and the resampling of SPH attributes at $x_s$ for shading [S1].
    *   For single scattering occlusion rays cast from a sampling point in a volumetric area, reduce the particle sampling probability by a factor of 10% (i.e., $p_{new} = 0.9 \times p_{old}$) [S1].
    *   Do not reduce the probability if an occlusion ray stems from a ray segment containing surface shading, because surfaces have higher opacity and use irradiance influenced by occlusion for shading [S1].
5.  **Render:** Accumulate the contributions of sampled particles to form the final image [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def render_sph_importance_sampling(particles, camera, p_min, p_max):
    # Precompute static data importance p_i for each particle [S1]
    # Not given in the sources. Typically involves analyzing local attribute variance and phase interfaces.
    p_i = [0.0] * len(particles)

    image = [[0.0, 0.0, 0.0] for _ in range(camera.height)]

    for u in range(camera.width):
        for v in range(camera.height):
            ray = camera.generate_ray(u, v)
            color = [0.0, 0.0, 0.0]
            transmittance = 1.0
            ray_type = "primary"  # Tracks if current ray is primary or secondary occlusion [G]

            while transmittance > 0.001 and ray.t < camera.max_distance:
                # Find relevant particles near the current ray position [G]
                # Standard spatial partitioning or brute-force distance check
                relevant_particles = [p for p in particles if math.dist(p.pos, ray.origin + ray.direction * ray.t) < p.radius]

                if not relevant_particles:
                    ray.t += ray.step_size
                    continue

                selected_particle = None
                for particle in relevant_particles:
                    # Calculate view-dependent criterion p_t [G]
                    p_t = 1.0 - transmittance

                    # Combine p_i and p_t to get sampling probability p [S1]
                    p = p_i[particle.id] * p_t
                    p = max(p_min, min(p_max, p))

                    # Stochastic selection
                    if random.random() < p:
                        selected_particle = particle
                        break

                if selected_particle is None:
                    ray.t += ray.step_size
                    continue

                # Check for phase transition [S1]
                is_phase_transition = (ray_type == "primary" and selected_particle.phase != ray.current_phase)
                if is_phase_transition:
                    # Use constant probability 1 for surface shading search [S1]
                    surface_pos = ray.t  # Simplified: iterative refinement would occur here [G]
                    attributes = resample_sph_attributes(surface_pos, particles)
                    color = shade_surface(attributes, ray)
                    transmittance = 0.0
                    break
                else:
                    attributes = get_particle_attributes(selected_particle)

                    # Reduce probability for secondary occlusion rays from volumetric areas [S1]
                    if ray_type == "secondary" and ray.origin_phase == "volume":
                        p *= 0.9

                    volume_color = shade_volume(attributes, ray)
                    color = [c + v * transmittance for c, v in zip(color, volume_color)]
                    transmittance *= (1.0 - selected_particle.opacity)

                ray.t += ray.step_size

            image[v][u] = color

    return image

def resample_sph_attributes(pos, particles):
    # Standard SPH kernel interpolation [G]
    return [0.0, 0.0, 0.0]

def shade_surface(attributes, ray):
    # Standard surface shading model [G]
    return [0.0, 0.0, 0.0]

def get_particle_attributes(particle):
    return particle.attributes

def shade_volume(attributes, ray):
    # Standard volumetric shading [G]
    return [0.0, 0.0, 0.0]
```

**Edge Cases and Pitfalls:**
*   If $p_{min}$ approaches $p_{max}$, the method collapses to uniform sampling, omitting performance advantages [S1].
*   Setting $p_{min} = 0$ can lead to high sampling error at phase interfaces that were not correctly identified in the data importance $p_i$ [S1]. Therefore, $p_{min}$ should be set to at least 0.01 for high-quality renders [S1].
*   Temporal noise: Particle sampling and preprocessing do not currently consider temporal properties, so sampling noise may change between frames in time-dependent data [S1].

## Subtopics

### [SPH Attribute Entropy for Importance Sampling](3626-sph-attribute-entropy-for-importance-sampling.md)
SPH Attribute Entropy for Importance Sampling is a precomputation technique that assigns sampling probabilities to SPH particles based on the local information complexity of their attributes and the presence of phase interfaces. It solves the problem of high-frequency shading errors and subsampling artifacts at phase boundaries by ensuring that regions with high attribute variation or discontinuous phase transitions are sampled more densely. It differs from naive random discarding by using a structured, data-driven importance grid that accounts for the spatial support of the SPH kernel, and it differs from its sibling [Stochastic Volume Rendering of Multi-Phase SPH Data](3638-stochastic-volume-rendering-of-multi-phase-sph-data.md) by explicitly computing entropy to quantify attribute variation rather than relying solely on stochastic selection heuristics [G].

### [Stochastic Volume Rendering of Multi-Phase SPH Data](3638-stochastic-volume-rendering-of-multi-phase-sph-data.md)
A direct volume rendering technique for large, unstructured smoothed-particle hydrodynamics (SPH) data that avoids intermediate grid representations by stochastically sampling a subset of particles during ray marching. It differs from standard DVR by using view-dependent and spatial-complexity-based probabilities to select particles, enabling continuous scaling from interactive previews to high-quality renders. It specifically addresses multi-phase flows by reconstructing interfaces between different fluid types using a combined volumetric and surface shading model.

### [Particle-Wise Higher-Order SPH Field Approximation for DVR](4956-particle-wise-higher-order-sph-field-approximation-for-dvr.md)
This method approximates Smoothed Particle Hydrodynamics (SPH) scalar fields along viewing rays using piecewise polynomial functions of higher order, addressing the challenge of rendering SPH data which has highly varying spatial resolution. It sets itself apart from linear or constant approximations by minimizing the $L^2$ distance between the approximation and the exact particle kernel contribution for each particle individually, allowing the representation resolution to adapt to the data resolution. Unlike sibling methods that focus on sampling strategies or entropy-based selection, this technique focuses on the mathematical fidelity of the field representation along the ray.

### Adaptive Sampling for Surface Shading and Single Scattering
This variant adjusts sampling probabilities dynamically during ray marching based on phase transitions and occlusion ray types [S1]. If a phase transition leading to surface shading is detected during ray marching, it uses a constant sampling probability of one for the iterative search for the surface position $x_s$ and the resampling of SPH attributes at $x_s$ for shading [S1]. For single scattering occlusion, it reduces particle sampling probability by a factor of 10% if an occlusion ray is cast from a sampling point in a volumetric area [S1]. However, it does not reduce the probability if an occlusion ray stems from a ray segment containing surface shading, because surfaces have higher opacity and use irradiance influenced by occlusion for shading [S1]. Single scattering occlusion is low frequency and impervious to subsampling compared to surface shading, allowing reduced sampling probability for secondary rays which perform the majority of SPH approximations [S1].

## Operating characteristics
*   **Time Complexity:** Rendering time is linearly dependent on the number of particle accesses [S1]. By reducing particle accesses through non-uniform sampling, performance is significantly improved [S1].
*   **Memory Complexity:** Requires storage for particle data and precomputed importance values $p_i$ [S1]. No intermediate grid representation is required during rendering, unlike volume resampling which evaluates SPH data on a 3D grid in preprocessing [S1].
*   **Measured Performance:**
    *   **Spray Nozzle (43.2M particles):** Fast rendering <1s, High-quality 8s, No sampling 45s [S1].
    *   **Bubble (4.3M particles):** Aggressive subsampling <1s, Reference >10s [S1].
    *   **Turbine:** Equal-time rendering (5.3s) with uniform sampling had significantly higher error than the non-uniform sampling method [S1].
*   **Preprocessing:** Negligible preprocessing time (<30ms) compared to volume resampling which can take several minutes [S1].
*   **Strengths:** Handles dense multi-phase data with accurate phase interface reconstruction; avoids discretization errors associated with grid-based resampling; allows interactive exploration due to low preprocessing time [S1].
*   **Limitations:** Temporal noise may be visible in time-dependent data; requires careful tuning of $p_{min}$ and $p_{max}$ to balance error and performance [S1].
*   **When to Use:** When rendering large, unstructured SPH datasets with complex phase interfaces where uniform sampling is too slow or produces high error [S1].
*   **When Not to Use:** When temporal consistency is critical and preprocessing for temporal coherence is not implemented; when the dataset is very small and preprocessing overhead dominates [S1].

## Background
Originating from the paper "Stochastic Volume Rendering of Multi-Phase SPH Data" [S1], this method was developed to address the challenges of rendering large, unstructured SPH data without the need for expensive intermediate grid representations [S1]. It builds on the principles of direct volume ray casting and importance sampling, adapting them to the specific characteristics of SPH data, such as varying particle densities and multi-phase interfaces [S1]. The method has been applied to various SPH datasets, including spray nozzles, bubble flows, and turbine simulations, demonstrating significant performance improvements over uniform sampling and volume resampling [S1].

## Sources
[S1] Stochastic Volume Rendering of Multi‐Phase SPH Data, https://doi.org/10.1111/cgf.14121, fetched 2026-10-27
