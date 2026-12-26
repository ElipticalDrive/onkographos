# Unidirectional Volume Boundary Estimator

Also called: Main-path side-path sampling, Unidirectional estimator

## Overview
The Unidirectional Volume Boundary Estimator is a Monte Carlo method that samples volume boundary paths by building a main path from the detector to the light, then constructing side paths from main path vertices to the volume boundary and then to the light [S1]. It solves the problem of efficiently sampling paths where a scattering event occurs exactly on a volume boundary (interface) [S1]. It sets itself apart from its sibling, the [Bidirectional Volume Boundary Estimator](4773-bidirectional-volume-boundary-estimator.md), by constructing the path unidirectionally: it samples the main path first and then the boundary vertex, whereas the bidirectional variant samples the boundary vertex first and connects it to both light and camera [S1].

## How it works
**Inputs:**
*   Camera position (detector) $p^D_0$ [S1].
*   Scene geometry, including translucent objects with "null" interfaces $\partial BV$ [S1].
*   Light sources [S1].
*   Medium properties (absorption, scattering coefficients, phase function) [S1].
*   BSDF properties at surface vertices [S1].

**Outputs:**
*   An unbiased estimate of the radiance contribution from volume boundary paths, $\langle \mathbf{I}_{\text{bnd}} \rangle$ [S1].

**Data Structures:**
*   Main path: A sequence of vertices $\vec{\mathbf{p}}^D = (p^D_0, p^D_1, \dots, p^D_N)$ [S1].
*   Side path: A sequence of vertices $\vec{\mathbf{p}}^S_n = (p^S_{n,0}, \dots, p^S_{n,m_n})$ connecting the boundary to the light [S1].
*   Boundary vertex: $p^B_n \in \partial BV$ [S1].

**Steps:**
1.  **Build Main Path:** Construct a main path $\vec{\mathbf{p}}^D = (p^D_0, p^D_1, \dots)$ starting from the detector $p^D_0$ using standard unidirectional volume path tracing [S1].
2.  **Russian Roulette for Side Paths:** For each vertex $p^D_n$ in the main path, stochastically decide whether to generate a side path using Russian roulette based on throughput [S1].
3.  **Sample Direction:** If generating a side path, draw a direction $\omega_n$ based on the BSDF or phase function at $p^D_n$ [S1].
4.  **Find Boundary Vertex:** Trace a ray from $p^D_n$ in direction $\omega_n$ and find the intersection $p^B_n$ with all "null" interfaces $\partial BV$ [S1].
5.  **Connect to Light:** Connect $p^B_n$ to a light source via a subpath $(p^S_{n,0}, \dots, p^S_{n,m_n})$ where $m_n \ge 0$ [S1].
6.  **Form Volume Boundary Path:** Form the volume boundary path $(p^S_{n,m_n}, \dots, p^S_{n,0}, p^B_n, p^D_n, \dots, p^D_0)$ where $p^B_n$ corresponds to a volume scattering event happening exactly on the boundary [S1].

**Formula:**
The single-sample Monte Carlo estimator for the radiance contribution is:
$$
\langle \mathbf{I}_{\text{bnd}} \rangle = \frac{f(\vec{\mathbf{p}}) \nu_{\perp}(\mathbf{p}_K)}{\text{pdf}(\vec{\mathbf{p}})}
$$
where:
*   $f(\vec{\mathbf{p}})$ is the path contribution (product of BSDFs, phase functions, transmittances, and light emission) [S1].
*   $\nu_{\perp}(\mathbf{p}_K)$ is the perpendicular velocity at the boundary vertex $\mathbf{p}_K$ (equivalent to $p^B_n$) [S1].
*   $\text{pdf}(\vec{\mathbf{p}})$ is the joint probability density of sampling the entire path $\vec{\mathbf{p}}$, including the main path, the direction $\omega_n$, the boundary intersection, and the side path to the light [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def unidirectional_volume_boundary_estimator(camera_pos, scene, light_sources, max_depth=10):
    total_estimate = 0.0
    current_pos = camera_pos
    throughput = 1.0
    main_path = [current_pos]

    for depth in range(max_depth):
        # 1. Build main path vertex p^D_{n+1} using unidirectional volume path tracing [S1]
        # Sample distance to next medium interaction [G]
        sigma_t = scene.extinction(current_pos)
        if sigma_t <= 0:
            break
        xi = random.random()
        tau = -math.log(xi) / sigma_t
        # March ray to find next interaction
        t_hit, hit_type, hit_pos, normal = scene.ray_march(current_pos, tau)
        if hit_type == "surface":
            # Sample BSDF direction [G]
            omega = scene.sample_bsdf(hit_pos, normal)
            # Trace to next interaction
            next_pos, transmittance, pdf = scene.trace_bsdf_path(hit_pos, omega)
            if next_pos is None:
                break
            throughput *= transmittance * scene.bsdf_pdf(omega) / pdf
            main_path.append(next_pos)
            current_pos = next_pos
        else:
            # Medium scattering event
            omega = scene.sample_phase(hit_pos)
            next_pos = hit_pos + omega * tau
            throughput *= scene.scattering_coeff / sigma_t * scene.phase_pdf(omega)
            main_path.append(next_pos)
            current_pos = next_pos

        # Russian roulette to terminate main path [G]
        q = min(1.0, throughput)
        if random.random() > q:
            break

        # 2. Stochastically decide whether to generate a side path based on throughput [S1]
        if random.random() > q:
            continue

        # 3. Draw a direction omega_n based on the BSDF or phase function at p^D_n [S1]
        omega_n = scene.sample_bsdf_or_phase(current_pos)

        # 4. Trace a ray from p^D_n in direction omega_n and find intersection p^B_n [S1]
        p_B_n = scene.ray_march_to_boundary(current_pos, omega_n)

        if p_B_n is None:
            continue

        # 5. Connect p^B_n to a light source via a subpath (p^S_{n,0}, ..., p^S_{n,m_n}) where m_n >= 0 [S1]
        side_path = scene.build_light_subpath(p_B_n, light_sources)

        if side_path is None:
            continue

        # 6. Form the volume boundary path (p^S_{n,m_n}, ..., p^S_{n,0}, p^B_n, p^D_n, ..., p^D_0) [S1]
        full_path = side_path[::-1] + [p_B_n] + main_path

        # 7. Compute contribution using the estimator formula [S1]
        f_p = scene.compute_path_radiance(full_path)
        nu_perp = scene.perpendicular_velocity(p_B_n, omega_n)
        pdf_p = scene.compute_path_pdf(full_path)

        if pdf_p > 0:
            total_estimate += (f_p * nu_perp) / pdf_p

    return total_estimate

# Standard graphics operations [G]
def sample_medium_step(pos, sigma_t):
    xi = random.random()
    return -math.log(xi) / sigma_t

def russian_roulette(q):
    return random.random() <= q

def trace_ray_to_boundary(origin, direction, scene):
    t, hit_type, hit_pos = scene.ray_march(origin, direction, max_dist=float('inf'))
    if hit_type == "null_interface":
        return hit_pos
    return None

def build_light_subpath(pos, lights, scene):
    # Standard next-event estimation or unidirectional subpath tracing to lights [G]
    return scene.connect_to_light(pos, lights)

def compute_path_radiance(path, scene):
    radiance = 1.0
    for i in range(len(path) - 1):
        radiance *= scene.sample_phase(path[i], path[i+1]) * scene.transmittance(path[i], path[i+1])
    radiance *= scene.light_emission(path[-1])
    return radiance

def compute_path_pdf(path, scene):
    pdf = 1.0
    for i in range(len(path) - 1):
        pdf *= scene.phase_pdf(path[i], path[i+1])
    return pdf

def perpendicular_velocity(point, direction):
    # Cosine term for boundary intersection [G]
    normal = scene.surface_normal(point)
    return max(0.0, math.fdot(direction, normal))
```

**Parameters:**
*   Russian roulette threshold: Not given in the sources; implementations typically use the current throughput or a fixed constant to maintain unbiasedness [G].
*   Maximum path depth: Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **No Boundary Intersection:** If the ray from $p^D_n$ does not intersect any null interface $\partial BV$, the side path contribution is zero and the loop continues to the next main path vertex [G].
*   **Multiple Intersections:** The source specifies finding the intersection $p^B_n$ with all "null" interfaces $\partial BV$ [S1]. Standard implementations select the closest intersection or sample all valid intersections to maintain unbiasedness [G].
*   **PDF Calculation:** The PDF must account for the probability of choosing the main path vertex $p^D_n$, the direction $\omega_n$, the boundary intersection, and the side path [S1]. Misestimating this joint PDF leads to biased results [G].

## Subtopics

### [Bidirectional Volume Boundary Estimator](4773-bidirectional-volume-boundary-estimator.md)
Samples the boundary vertex first, then connects to light and camera. Chosen when the boundary is hard to reach from the camera or when light sources are complex [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. It scales with the main path length and the cost of boundary intersection and light connection [G].
*   **Memory Complexity:** Not given in the sources. It scales linearly with the stored main and side path vertices [G].
*   **Strengths:** Efficiently samples volume boundary paths by leveraging the main path structure [S1]. Can handle complex media and anisotropic scattering [S1].
*   **Limitations:** May be inefficient if the boundary is rarely hit by rays from the main path vertices [G]. Russian roulette introduces variance if not tuned properly [G].
*   **When to use:** When volume boundary effects are significant and the camera has a good view of the boundary [G].
*   **When not to use:** When the boundary is occluded or hard to reach from the camera [G].

## Background
The Unidirectional Volume Boundary Estimator was introduced in the paper "Efficient Path-Space Differentiable Volume Rendering With Respect To Shapes" by Zhang et al. [S1]. It is part of a framework that supports the full radiative transfer model, including multiple scattering, anisotropic phase functions, and heterogeneity [S1]. The method is designed to be combined with a bidirectional estimator using Multiple Importance Sampling (MIS) for robust rendering [S1].

## Sources
[S1] Efficient Path-Space Differentiable Volume Rendering With Respect To Shapes, https://www.shuangz.com/projects/psdr-vol2-egsr23/psdr-vol2-egsr23.pdf, fetched 2026-10-27
