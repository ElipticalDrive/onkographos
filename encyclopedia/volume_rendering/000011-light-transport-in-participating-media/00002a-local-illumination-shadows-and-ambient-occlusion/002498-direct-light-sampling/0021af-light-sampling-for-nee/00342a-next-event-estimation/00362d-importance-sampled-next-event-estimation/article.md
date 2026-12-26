# Importance-Sampled Next Event Estimation

Also called: NEE with Importance Sampling, Next-Habits-Event Estimation

## Overview
Importance-Sampled Next Event Estimation (NEE) is a Monte Carlo technique that reduces variance in direct illumination estimation by decoupling the sample budget from ray casting and using pre-computed importance structures to guide sampling of light paths [S1, S3, unofficial]. It differs from standard [Next Event Estimation](7209-next-event-estimation.md) by using pre-computed spatial importance or geometric intersections to sample high-frequency boundary light paths instead of uniform emitter sampling [S1, unofficial][S2]. It focuses on direct boundary interactions rather than volumetric scattering [S2].

## How it works
**Inputs:** Scene geometry (implicit or explicit), light sources, pre-computed importance data (grid cells or proxy surfaces), and a surface point $p$ on the boundary [S1, unofficial][S2][S3, unofficial].
**Outputs:** A sampled point on the light source, the radiance contribution, and the corresponding PDF [S1, unofficial][S2][S3, unofficial].

**Data Structures:**
1. **Grid-based Structure (for explicit/voxelized scenes):** A regular grid where each cell stores an estimated importance value derived from photon mapping (from lights) and importon mapping (from sensor) [S1, unofficial].
2. **Proxy Surface (for implicit surfaces):** A proxy mesh $F$ approximating the implicit surface $\phi$, used to sample points $q$ which are then projected onto $\phi$ [S2].
3. **ABSDF Components:** Factored appearance scattering distribution function components (specular and diffuse) with weights $w_j$ and convolved lobes [S3, unofficial].

**Steps:**
1. **Pre-processing (Grid Method):** Perform a photon mapping pass from light sources and an importon mapping pass from the sensor to assign an estimated importance value to each grid cell [S1, unofficial].
2. **Pre-processing (Implicit Method):** For environment maps, pre-compute plane-sphere intersections with uniformly distributed normals to determine plane orientation and build a 1D distribution conditioned on the normal direction [S2].
3. **Component Selection:** Pick one component between specular and diffuse via uniform sampling [S3, unofficial].
4. **Specular Sampling:** Pick one convolved lobe from the set based on weights $w_j$, then sample the corresponding SGGX distribution [S3, unofficial].
5. **Diffuse Sampling:** Assume a fixed $\kappa$ during importance sampling because $\kappa_{ij}$ cannot be determined without $\omega_i$ [S3, unofficial]. Pick one convolved lobe with the fixed $\kappa$ and sample the corresponding SGGX distribution [S3, unofficial].
6. **Light Path Completion (Grid Method):** Utilize the spatial importance information from the grid to sample the edge and complete the light path [S1, unofficial].
7. **Light Path Completion (Implicit Method):** Intersect the tangent plane $T_p B$ at point $p$ with the light source $L$ [S2]. Sample points from the resulting intersection [S2].
8. **PDF Computation:** Compute the corresponding probability density function (PDF) for the selected sample [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def importance_sample_nee(surface_point_p, light_source, precomputed_data, component_type):
    # Step 3: Component Selection (Uniform)
    if component_type == 'specular':
        # Step 4: Specular Sampling
        weights = precomputed_data.lobes_weights
        total_weight = sum(weights)
        r = random.uniform(0.0, total_weight)
        cumulative = 0.0
        lobe_index = len(weights) - 1
        for i, w in enumerate(weights):
            cumulative += w
            if r <= cumulative:
                lobe_index = i
                break
        direction = sample_sggx_distribution(precomputed_data.lobes[lobe_index])  # [G]
        light_point = cast_ray_to_light(surface_point_p, direction, light_source)  # [G]
        pdf = compute_sggx_pdf(precomputed_data.lobes[lobe_index], direction)  # [G]
        return light_point, light_point.radiance, pdf

    elif component_type == 'diffuse':
        # Step 5: Diffuse Sampling
        fixed_kappa = 1.0  # [G] Standard default for fixed kappa assumption
        weights = precomputed_data.lobes_weights
        total_weight = sum(weights)
        r = random.uniform(0.0, total_weight)
        cumulative = 0.0
        lobe_index = len(weights) - 1
        for i, w in enumerate(weights):
            cumulative += w
            if r <= cumulative:
                lobe_index = i
                break
        direction = sample_sggx_distribution(precomputed_data.lobes[lobe_index])  # [G]
        light_point = cast_ray_to_light(surface_point_p, direction, light_source)  # [G]
        pdf = compute_sggx_pdf(precomputed_data.lobes[lobe_index], direction)  # [G]
        return light_point, light_point.radiance, pdf

    else:
        # Step 7: Light Path Completion (Implicit/Tangent Plane)
        tangent_normal = surface_point_p.normal
        tangent_point = surface_point_p.position
        intersection_segment = intersect_plane_with_light_geometry(tangent_point, tangent_normal, light_source)  # [G]
        if light_source.is_environment_map():
            direction = sample_from_precomputed_env_distribution(tangent_normal, precomputed_data.env_map_dist)  # [G]
        else:
            t = random.uniform(0.0, 1.0)
            direction = intersection_segment.start + t * (intersection_segment.end - intersection_segment.start)
        light_point = cast_ray_to_light(surface_point_p, direction, light_source)  # [G]
        pdf = compute_geometric_pdf(direction, light_source, surface_point_p)  # [G]
        return light_point, light_point.radiance, pdf

# Standard geometric operations [G]
def sample_sggx_distribution(lobe):
    return lobe.sample()

def cast_ray_to_light(origin, direction, light):
    return light.intersect(origin, direction)

def compute_sggx_pdf(lobe, direction):
    return lobe.pdf(direction)

def intersect_plane_with_light_geometry(point, normal, light):
    return light.intersect_plane(point, normal)

def sample_from_precomputed_env_distribution(normal, dist):
    return dist.sample(normal)

def compute_geometric_pdf(direction, light, point):
    return light.pdf(direction, point)
```

**Parameters:**
* **Sample Budget:** Decoupled from the ray casting sample budget [S3, unofficial].
* **Grid Resolution:** Must be high for complex scenes, leading to scalability issues [S1, unofficial].
* **Number of Lights:** Experiments assume one light; handling large numbers of polygons is left for future work [S2].

**Edge Cases and Pitfalls:**
* **Complex Scenes:** When the scene becomes more complicated, the resolution of the regular grid has to be impractically high to achieve desirable results, leading to scalability issues [S1, unofficial].
* **Kappa Determination:** For diffuse components, $\kappa_{ij}$ cannot be determined without $\omega_i$, necessitating the assumption of a fixed $\kappa$ [S3, unofficial].
* **Large Polygon Counts:** Efficient plane intersection with a large number of polygons is not handled in the implicit surface variant [S2].

## Subtopics

### Tangent Plane Light Intersection for NEE
An efficient sampling strategy for implicit surfaces that intersects the tangent plane at a sampled surface point with the light source, then samples points from the resulting intersection, rather than uniformly sampling tangent directions [S2]. It pre-computes plane-sphere intersections for environment maps to build a 1D distribution conditioned on the normal direction, avoiding on-the-fly distribution building [S2]. It assumes one light source in experiments [S2].

## Operating characteristics
* **Time Complexity:** Pre-processing requires photon/importon mapping passes [S1, unofficial]. Sampling is efficient if the importance structure is accurate, but grid resolution requirements can make pre-processing costly for complex scenes [S1, unofficial].
* **Memory Complexity:** Grid-based methods require memory proportional to the grid resolution, which can be impractically high for complex scenes [S1, unofficial].
* **Strengths:** Decouples sample budget from ray casting [S3, unofficial]. Reduces variance for high-frequency boundary light paths [S1, unofficial].
* **Limitations:** Scalability issues with regular grids in complex scenes [S1, unofficial]. Limited handling of multiple lights in implicit variants [S2].
* **When to Use:** When direct illumination variance is high due to small or complex light sources, and pre-processing time is acceptable [S1, S3, unofficial].
* **When Not to Use:** For very complex scenes where grid resolution becomes prohibitive [S1, unofficial].

## Background
Originating from techniques like Next-Habits-Event Estimation (NEE) introduced by Zhang et al. [ZMY* 20] for differentiable rendering, this method uses pre-processed grid-based structures to sample high-frequency boundary light paths [S1, unofficial]. It was further developed to address scalability issues with regular grids by replacing them with a kd-tree guiding structure [YLB* 22], and adapted for implicit surfaces using tangent plane intersections [S2]. It is applied in differentiable rendering pipelines [S1, unofficial] and level-of-detail rendering pipelines [S3, unofficial].

## Sources
[S1] A Survey on Physics-based Differentiable Rendering - arXiv.org, https://arxiv.org/pdf/2504.01402, fetched 2026-10-29 (unofficial)
[S2] Path-Space Differentiable Rendering of Implicit Surfaces, https://doi.org/10.1145/3641519.3657473, fetched 2026-10-30
[S3] Efficient Scene Appearance Aggregation for Level-of-Detail Rendering, https://core.ac.uk/works/391729893, fetched 2026-11-01 (unofficial)
