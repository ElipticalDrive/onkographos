# Constant Distance Sampling

Also called: Blasi et al. [4, 5] method, Blasi et al. constant distance sampling, Monte Carlo light tracing with constant step

## Overview
Constant Distance Sampling is a Monte Carlo light tracing technique for rendering participating media that advances light bundles in discrete steps of fixed length $\delta$ [S1][S2, book]. It simulates multiple scattering in homogeneous media by tracing random rays through the medium [S1][S2, book]. Unlike [Free-path sampling](1844-free-path-sampling.md), which samples interaction distances from the exact transmittance distribution, Constant Distance Sampling restricts scattering events to multiples of $\delta$, introducing a deterministic bias in exchange for simplified storage and traversal logic [S2, book].

## How it works

### Inputs and Outputs
**Inputs:**
*   Scene geometry with surfaces classified as diffuse or specular based on a threshold [S2, book].
*   Homogeneous medium absorption and scattering coefficients [G].
*   Step size $\delta$ [S1][S2, book].
*   Schlick phase function parameters approximating Mie scattering as isotropic plus forward scattering components [S1][S2, book].
*   Light sources for generating initial bundles [S1][S2, book].

**Outputs:**
*   Isotropic energy accumulated in a voxel grid [S1][S2, book].
*   Unshot energy accumulated on diffuse surfaces in mixed scenes [S2, book].
*   Final image or progressive refinement sequence [S2, book].

### Data Structures
*   **Voxel Grid:** Stores the isotropic part of the scattered energy [S1][S2, book].
*   **Surface Energy Buffer:** Stores unshot energy for diffuse surfaces in mixed scenes [S2, book].

### Parameters
*   $\delta$: Constant step size. Smaller values reduce bias but increase computation time [S2, book].
*   Schlick phase function parameters: Control the mix of isotropic and forward scattering components [S1][S2, book].

### Algorithm Steps
1.  **Initialization:** Generate light bundles from sources [S1][S2, book].
2.  **Propagation:** Advance the bundle along its direction by distance $\delta$ [S1][S2, book].
3.  **Absorption:** Decrease the bundle's flux at each step by the transmittance due to absorption over distance $\delta$:
    $$ E_{\text{new}} = E_{\text{old}} \cdot e^{-\sigma_a \delta} $$
    This accounts for absorption along the entire path of the bundle [S1][S2, book].
4.  **Scattering Decision:** At the new position, perform a sampling process to decide if scattering occurs [S1][S2, book]. Standard implementations use $P_{\text{scatter}} = 1 - e^{-\sigma_t \delta}$ where $\sigma_t = \sigma_a + \sigma_s$ [G].
5.  **Scattering Event:** If scattering occurs, determine the scatter direction using optimal importance sampling of the scattering component based on the Schlick phase function [S1][S2, book]. Store the isotropic part of the scattered energy in the current voxel [S1][S2, book]. Continue the bundle with the new direction and reduced flux [S1][S2, book].
6.  **Surface Interaction (Mixed Scenes):** If the bundle hits a surface: for a diffuse surface, store the bundle's energy in the surface buffer and terminate the path [S2, book]; for a specular surface, reflect the bundle using importance sampling and continue [S2, book].
7.  **Exit:** If the bundle exits the medium, record its energy at the border voxel [S2, book].
8.  **Progressive Refinement (Optional):** In mixed scenes, diffuse surfaces accumulate unshot energy [S2, book]. At each iteration, bundles representing the unshot energy of the element with the highest value are spread to the environment [S2, book].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def constant_distance_sampling(light_bundles, medium, step_size, voxel_size=1.0):
    """
    Simulates light transport in a homogeneous participating medium using constant distance sampling.
    """
    voxel_energy = {}
    surface_energy = {}
    active_bundles = list(light_bundles)

    while active_bundles:
        next_active_bundles = []
        for pos, dir, flux in active_bundles:
            # Step 1: Propagate and Absorb
            new_pos = (pos[0] + dir[0] * step_size, pos[1] + dir[1] * step_size, pos[2] + dir[2] * step_size)
            new_flux = flux * math.exp(-medium['sigma_a'] * step_size)

            # Step 2: Surface Intersection Check
            # [G] Standard ray-scene intersection test along the segment from pos to new_pos.
            # Returns (hit_point, surface_type, normal) or None.
            hit_result = None

            if hit_result is not None:
                hit_point, surf_type, normal = hit_result
                if surf_type == "diffuse":
                    surface_energy[id(hit_point)] = surface_energy.get(id(hit_point), 0) + new_flux
                    continue
                elif surf_type == "specular":
                    dot = dir[0]*normal[0] + dir[1]*normal[1] + dir[2]*normal[2]
                    reflect_dir = (dir[0] - 2*dot*normal[0], dir[1] - 2*dot*normal[1], dir[2] - 2*dot*normal[2])
                    next_active_bundles.append((hit_point, reflect_dir, new_flux))
                    continue

            # Step 3: Scattering Decision
            sigma_t = medium['sigma_a'] + medium['sigma_s']
            scatter_prob = 1.0 - math.exp(-sigma_t * step_size)

            if random.random() < scatter_prob:
                # Step 4: Scattering Event
                scatter_dir = sample_schlick_phase(dir, medium)
                voxel_coords = (int(pos[0] / voxel_size), int(pos[1] / voxel_size), int(pos[2] / voxel_size))
                voxel_energy[voxel_coords] = voxel_energy.get(voxel_coords, 0) + new_flux
                next_active_bundles.append((new_pos, scatter_dir, new_flux))
            else:
                next_active_bundles.append((new_pos, dir, new_flux))
        active_bundles = next_active_bundles

    return voxel_energy, surface_energy

def sample_schlick_phase(incoming_dir, medium):
    """
    [G] Importance sampling of the Schlick phase function.
    Approximates Mie scattering as isotropic + forward scattering.
    """
    g = medium.get('g', 0.7)
    u1, u2 = random.random(), random.random()
    # Generate local scattering direction
    if u1 < 0.5:
        theta = math.acos(1 - 2*u2)
        phi = 2 * math.pi * random.random()
        local_dir = (math.sin(theta)*math.cos(phi), math.sin(theta)*math.sin(phi), math.cos(theta))
    else:
        cos_theta = ((1 - g**2) / (1 - g + 2*g*u2)) if u2 > 0 else 1.0
        sin_theta = math.sqrt(max(0, 1 - cos_theta**2))
        phi = 2 * math.pi * random.random()
        local_dir = (sin_theta*math.cos(phi), sin_theta*math.sin(phi), cos_theta)
    # Rotate local_dir to align with incoming_dir
    if abs(incoming_dir[2]) < 0.999:
        v1 = (1, 0, 0)
    else:
        v1 = (0, 1, 0)
    u = normalize(cross(incoming_dir, v1))
    v = cross(incoming_dir, u)
    return (local_dir[0]*u[0] + local_dir[1]*v[0] + local_dir[2]*incoming_dir[0],
            local_dir[0]*u[1] + local_dir[1]*v[1] + local_dir[2]*incoming_dir[1],
            local_dir[0]*u[2] + local_dir[1]*v[2] + local_dir[2]*incoming_dir[2])

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l)

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])
```

### Edge Cases and Pitfalls
*   **Bias:** The method produces biased results because the sampling strategy restricts scattering to discrete distances (multiples of step size), causing the expected length before scattering to differ from the mean free path without absorption [S2, book].
*   **Variance vs. Bias Trade-off:** To assure results with a variance below a threshold, the time required is approximately of the order of the inverse of the step size $\delta$ [S2, book]. Smaller $\delta$ reduces bias but increases computation time [S2, book].
*   **Isotropic Energy Loss:** The isotropic part of the voxel is not considered for the illumination of other voxels [S1][S2, book]. Since the directional component is much more important, the resulting error is expected not to be significant, but a progressive refinement strategy could be used when isotropic energy becomes too important [S1][S2, book].
*   **Mixed Scenes:** In mixed scenes, the storage scheme requires a higher number of rays traveling through the volumes to get an accurate sampling of the energy leaving the volume compared to per-voxel storage [S2, book].

## Operating characteristics

### Time and Memory Complexity
*   **Time Complexity:** The time required to assure results with a variance below a threshold is approximately of the order of the inverse of the step size $\delta$ [S2, book].
*   **Memory Complexity:** Memory usage scales with the voxel grid size for storing isotropic energy and with the number of diffuse surfaces for storing unshot energy in mixed scenes [S1][S2, book].

### Measured Performance
*   Compared to random distance sampling [14], constant distance sampling [5] is biased and requires more computation time for the same variance threshold [S2, book].
*   For applications where the isotropic assumption can be used, hierarchical radiosity methods have better performance in computation time and are more reliable than progressive refinement methods like Blasi et al. [5] [S2, book].

### Strengths and Limitations
*   **Strengths:** Importance sampling using the Schlick phase function is quite inexpensive [S1][S2, book]. Can render mixed scenes with progressive refinement [S2, book].
*   **Limitations:** Biased results due to discrete scattering distances [S2, book]. Requires more computation time than random distance sampling for the same variance [S2, book]. Isotropic energy loss may affect accuracy in highly scattering media [S1][S2, book].

### When to Use
*   Use when computational efficiency of phase function sampling is prioritized over unbiased accuracy [S1][S2, book].
*   Use for homogeneous media where the bias introduced by $\delta$ is acceptable [S2, book].
*   Use for mixed scenes requiring progressive refinement [S2, book].

### When Not to Use
*   Use when unbiased results are required (use [Free-path sampling](1844-free-path-sampling.md) instead) [S2, book].
*   Use when high accuracy in isotropic scattering is needed without progressive refinement [S1][S2, book].

## Background

### Origin
Constant Distance Sampling was described by Blasi et al. in [4, 5] (also cited as [9, 10] in [S1]) [S1][S2, book]. The first method [4] deals with a single participating medium, while the second [5] can render mixed scenes [S1][S2, book].

### History and Development
The method is part of the Monte Carlo light tracing family for participating media [S1][S2, book]. It uses an approximation to Mie scattering as a combination of isotropic plus forward scattering components, sampled via the Schlick phase function [S1][S2, book]. A progressive refinement technique was introduced in [5] to handle mixed scenes by classifying surfaces as diffuse or specular and accumulating unshot energy on diffuse surfaces [S2, book].

### Where it is used
Used in global illumination techniques for the simulation of participating media [S2, book]. Specifically in Monte Carlo light tracing for homogeneous media and mixed scenes [S1][S2, book].

## Sources

[S1] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S2] Global Illumination Techniques for the Simulation of Participating Media, https://inria.hal.science/inria-00510096v1, fetched 2026-10-26 (book)
