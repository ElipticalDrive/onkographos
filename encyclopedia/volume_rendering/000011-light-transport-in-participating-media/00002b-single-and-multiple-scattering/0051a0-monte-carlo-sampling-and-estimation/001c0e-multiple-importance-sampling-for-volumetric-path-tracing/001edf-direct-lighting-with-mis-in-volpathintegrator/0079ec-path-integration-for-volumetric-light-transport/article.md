# Path Integration for Volumetric Light Transport

Also called: PI Approximation, Path Integration method

## Overview
Path Integration (PI) is a rendering algorithm that computes light transport in participating media by identifying the Most Probable Path (MPP) and explicitly calculating radiance contributions along this specific trajectory, while handling contributions from other paths via analytic integration around the MPP [S1]. Unlike traditional Monte Carlo methods that spawn exponential numbers of rays, PI avoids this growth by using precomputed attenuation data structures and fixed-direction sampling, making it significantly faster for sparse and spatially-varying volumes where diffusion approximations are invalid [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** Viewing ray $\vec{\omega}$, volume density field, light source positions and intensities, phase function parameters (e.g., $g$ or $\mu$), precomputed light attenuation data structures, and the number of sampling directions $N_d$ [S1].
*   **Outputs:** Radiance value for the pixel associated with $\vec{\omega}$ [S1].

**Data Structures**
*   **Deep Shadow Map (Simplified):** A spatial data structure storing light attenuation values at all possible depths within the volume for each light source, replacing on-the-fly ray tracing for direct illumination [S1].
*   **Sampling Directions:** A fixed set of $N_d$ directions sampled at every point along the path, chosen based on viewing and lighting directions to sample more densely near them [S1].

**Algorithm Steps**
1.  **Volume Intersection:** For the viewing ray $\vec{\omega}$, find the intersection with the volume boundary to determine the starting point $\mathbf{x}$ [S1].
2.  **Direct Component Calculation:** Compute the direct illumination component using standard ray marching from $\mathbf{x}$ [S1]. At every sample point, compute the source term $Q_S$ (direct radiance and emission) [S1]. Retrieve $Q_S$ by performing a lookup in the precomputed attenuation data structure for each light source, avoiding repeated ray tracing [S1]. Exponentially attenuate the accumulated intensity based on the optical depth [S1].
3.  **Most Probable Path (MPP) Construction:** Construct the MPP (or a small number of them) using the procedure defined in the source's Section 4.3 [S1].
4.  **Indirect Component Calculation:** Compute the indirect illumination component by marching along the curved MPP [S1]. March along the path in steps such that the number of scattering events is uniform [S1]. At every sampling point along the curved path, compute contributions from $N_d$ directions over the entire sphere [S1]. The source term $Q_S$ at each point is obtained via lookup in the spatial data structure, without spawning additional rays [S1].
5.  **Boundary Contribution:** Once the boundary $\mathbf{x}'$ of the volume is reached (after $\ell_b$ scattering events), explicitly add the diffuse light contributions [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def path_integration(viewing_ray, volume, lights, attenuation_map, num_sampling_directions):
    # Step 1: Find starting point
    x = volume.intersection(viewing_ray)
    
    # Step 2: Compute Direct Component
    direct_radiance = 0.0
    current_attenuation = 1.0
    step_size = volume.get_step_size() # [G] Fixed or density-adaptive step size
    
    for t in range(0, int(volume.length(viewing_ray) / step_size)):
        sample_point = x + viewing_ray.direction * (t * step_size)
        Q_S = sum(attenuation_map.lookup(light, sample_point) for light in lights)
        optical_depth = volume.integrate_density(sample_point, sample_point + viewing_ray.direction * step_size)
        attenuation_factor = math.exp(-optical_depth)
        direct_radiance += Q_S * current_attenuation * (1.0 - attenuation_factor)
        current_attenuation *= attenuation_factor
        
    # Step 3 & 4: Compute Indirect Component via MPP
    # MPP construction procedure is defined in the source's Section 4.3 [S1]
    mpp_path = construct_most_probable_path(volume, lights, x)
    indirect_radiance = 0.0
    
    for sample_point in mpp_path:
        directions = sample_directions_near_viewing_and_lighting(num_sampling_directions, viewing_ray.direction)
        for direction in directions:
            Q_S = sum(attenuation_map.lookup(light, sample_point) for light in lights)
            dist_to_boundary = volume.distance_to_boundary(sample_point, direction)
            optical_depth_to_boundary = volume.integrate_density(sample_point, sample_point + direction * dist_to_boundary)
            attenuation_to_boundary = math.exp(-optical_depth_to_boundary)
            phase_value = compute_phase_function(direction, viewing_ray.direction)
            contribution = phase_value * Q_S * attenuation_to_boundary
            indirect_radiance += contribution
            
    # Step 5: Add Boundary Diffuse Contributions
    boundary_point = mpp_path[-1]
    boundary_radiance = compute_diffuse_boundary_contribution(boundary_point, volume, lights)
    return direct_radiance + indirect_radiance + boundary_radiance

def construct_most_probable_path(volume, lights, start_point):
    # [G] Returns a list of 3D points along the curved MPP. Exact construction follows source Section 4.3 [S1].
    return [start_point + volume.direction * (i * volume.step_size) for i in range(volume.num_scattering_events)]

def sample_directions_near_viewing_and_lighting(num_dirs, view_dir):
    # [G] Generates num_dirs directions over the sphere, biased towards view_dir and light directions
    return [uniform_sphere_sample() for _ in range(num_dirs)]

def compute_phase_function(direction, view_dir):
    # [G] Evaluates the phase function (e.g., Henyey-Greenstein or Gaussian) for the given scattering direction
    return 1.0 / (4.0 * math.pi) # [G] Simplified isotropic fallback

def compute_diffuse_boundary_contribution(boundary_point, volume, lights):
    # [G] Computes diffuse light contributions at the volume boundary x' [S1]
    return sum(light.intensity * volume.albedo * math.cos(dot(boundary_point.normal, light.direction)) for light in lights)
```

**Parameters**
*   **Number of sampling directions ($N_d$):** A fixed number of directions sampled at every point along the path. This is a tunable parameter of the rendering algorithm [S1].
*   **Phase Function Parameters:** e.g., $g=0.9$ for Henyey-Greenstein (skim milk) or $\mu=0.11$ for Gaussian phase (clouds) [S1].

**Edge Cases and Pitfalls**
*   **Darkening:** The solution is slightly darker than brute-force Monte Carlo because it assumes paths near the MPP contain all light, ignoring contributions far from the MPP. However, the darkening is small, indicating those contributions are negligible [S1].
*   **Backscattering:** Path integration ignores backscattering. This becomes significant as density increases, making the diffusion approximation preferable for dense uniform media [S1].
*   **Dense Media:** PI is not suitable for dense uniform media; use diffusion approximation instead [S1].

## Operating characteristics
**Time and Memory Complexity**
*   **Time:** PI is significantly faster than traditional Monte Carlo for sparse volumes because it avoids the exponential growth in the number of rays. Precomputing attenuation allows $O(1)$ lookups for $Q_S$ [S1].
*   **Memory:** Requires storage for the simplified deep shadow map (attenuation data at all depths for all lights) [S1].

**Measured Performance**
*   **Hardware:** Pentium IV 1.7 GHz, 512 MB RAM, Linux [S1].
*   **Uniform Density (Skim Milk, $g=0.9$, 512x384, 9 spp):** PI: 8 minutes vs. Monte Carlo: 25 minutes [S1].
*   **Non-Uniform Density Cloud (Perlin noise, Gaussian $\mu=0.11$, 512x384, 9 spp):** PI: 55 minutes vs. Monte Carlo: 580 minutes [S1].
*   **Non-Uniform Cloud with Indirect/Skylight (640x480, 9 spp):** PI: 95 minutes [S1].

**Strengths and Limitations**
*   **Strengths:** Fast convergence for sparse and spatially-varying volumes; avoids ray explosion; suitable as a variance reduction technique or starting point for Metropolis Light Transport [S1].
*   **Limitations:** Slight darkening error; ignores backscattering; not appropriate for dense uniform media [S1].

## Background
**Origin and History**
*   The method was introduced in the paper "Path Integration for Light Transport in Volumes" [S1].
*   It was implemented as an extension to a traditional Monte Carlo raytracer in C++ (g++ compiler) on Linux [S1].
*   The theory draws parallels to functional integration but provides a more intuitive construction for rendering [S1].
*   It is positioned as a complement to the diffusion approximation, specifically for cases where diffusion is not appropriate (sparse, spatially-varying media) [S1].

**Usage**
*   Used for rendering participating media such as skim milk and clouds [S1].
*   Can be used in traditional Monte Carlo simulations as a form of variance reduction by using the MPP [S1].

## Subtopics

### [Spectral+NEE MIS (Shadow Connection Routine)](1907-spectral-nee-mis-shadow-connection-routine.md)
Uses spectral methods and Next Event Estimation with shadow connections. Choose when spectral accuracy and explicit shadow ray sampling are prioritized over path integration's analytic approximation.

### [Spectral MIS with Unidirectional Path Tracing](1964-spectral-mis-with-unidirectional-path-tracing.md)
Combines spectral sampling with unidirectional path tracing. Choose when spectral fidelity in light transport is required, contrasting with PI's wavelength-agnostic or integrated approach.

## Sources
[S1] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26
