# Precomputed Lighting (Baking)

Also called: Baking Lighting, Baking the lighting, Direct Lighting Caching, Grid-Based Multiple Scattering Precomputation, Method precomputation, Nishita et al. precomputation, Precomputed Illumination (Nishita et al.), Precomputed Light Transmissivity

## Overview
Precomputed Lighting (Baking) is a volume rendering optimization that accelerates the radiative transfer equation by pre-calculating the incident lighting term ($L_i$) and storing it in the voxel grid, allowing the renderer to skip expensive lighting evaluations during the primary ray-marching pass [S1, unofficial][S2][S3, unofficial]. Unlike runtime shadowing or dynamic PRT methods, it decouples static light transport from the rendering loop by caching illumination per voxel, trading offline computation time for faster per-frame rendering [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid representing the participating medium (density $\sigma_t$), a set of static light sources (position, intensity, direction), and the medium's scattering properties (phase function, albedo) [S1, unofficial][S2].
*   **Output:** A precomputed data structure storing the lighting term ($L_i$) or transmissivity for each voxel [S1, unofficial][S3, unofficial].

**Data Structures:**
The lighting data is stored in a 3D grid aligned with the simulation volume [S1, unofficial][S3, unofficial].
*   **Layout:** Not given in the sources.
*   **Resolution:** The resolution of the lighting cache can be lower than the actual voxel resolution used for ray marching, as lighting information is inherently spatially smooth and blurry [S4, unofficial].
*   **Memory Layout:** To optimize cache performance during the baking pass, iteration should follow memory layout (e.g., x-fastest, z-slowest) to avoid cache misses [S1, unofficial].

**Steps:**

1.  **Pre-pass (Baking Pass):** Iterate through every voxel in the grid [S1, unofficial]. For each voxel center, evaluate the incident lighting $L_i$ from all light sources [S4, unofficial]. This computation is performed during a preprocessing step [S2].
    *   For first-order scattering (e.g., sky light in clouds), this is based on the optical depth from the voxel to the cloud surface or light source [S2].
    *   For multiple scattering, the method may capture high-order forward, anisotropic scattering by considering the form factor to neighboring voxels [S2].
    *   In some implementations, direct lighting is calculated per voxel in a separate pass [S4, unofficial].

2.  **Storage:** Store the computed $L_i$ value for each voxel in the precomputed grid [S1, unofficial].
    *   In the Nishita et al. approach, the intensity of first-order scattering is stored based on optical depth [S2].
    *   In the "Method [11]" approach, direct and indirect intensities at basic light source points are precomputed and stored in a grid [S2].

3.  **Runtime Rendering (Main Pass):** Perform volume ray marching using the precomputed grid to supply the incident radiance term, skipping per-sample lighting evaluation [S1, unofficial].
    *   For each sample point along the camera ray, retrieve the precomputed $L_i$ value from the grid via trilinear interpolation [S3, unofficial].
    *   Use this interpolated value directly in the volume rendering integral, skipping the evaluation of the lighting term $L_i$ at that sample point [S1, unofficial].
    *   In hybrid approaches, after a few real light sample steps (e.g., 2 steps), the renderer may sample the cached direct lighting value to approximate the remaining contribution [S4, unofficial].

**Formulas:**
The volume rendering integral is typically [G]:
$$ C = \int_{t_n}^{t_f} T(t) \sigma_s(t) L_i(t) dt $$
Where:
*   $T(t)$ is the transmittance from the camera to $t$ [G].
*   $\sigma_s(t)$ is the scattering coefficient [G].
*   $L_i(t)$ is the incident radiance at $t$ [G].

At render time, the precomputed illumination is retrieved via trilinear interpolation [S3, unofficial]:
$$ L_i^{\text{baked}}(\mathbf{p}) = \text{TrilinearInterpolate}(\text{Grid}, \mathbf{p}) $$
Where $\mathbf{p}$ is the 3D position of the sample point [S3, unofficial].

**Parameters:**
*   **Cache Resolution:** Can be lower than the simulation voxel resolution [S4, unofficial].
*   **Light Source Dependence:** The method is view-independent but scene and light source dependent [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Dynamic Changes:** The technique requires re-baking whenever the lighting or the simulation changes [S1, unofficial][S2].
*   **Performance:** The baking pass itself is computationally expensive and can take a significant amount of time, similar to the cost of evaluating lighting for every voxel during rendering [S1, unofficial].
*   **Precision:** When compressing textures (e.g., for distance fields or lighting caches), ensure values stay lower than the original to avoid overshooting/artifacts [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(grid, p):
    # grid layout: [z][y][x]
    nx, ny, nz = len(grid[0][0]), len(grid[0]), len(grid)
    x, y, z = p[0], p[1], p[2]
    # Clamp coordinates to valid grid range [0, res-1]
    x = max(0.0, min(float(nx - 1), x))
    y = max(0.0, min(float(ny - 1), y))
    z = max(0.0, min(float(nz - 1), z))
    x0, y0, z0 = int(x), int(y), int(z)
    x1, y1, z1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1), min(z0 + 1, nz - 1)
    fx, fy, fz = x - x0, y - y0, z - z0
    c00 = grid[z0][y0][x0] * (1 - fx) + grid[z0][y0][x1] * fx
    c01 = grid[z0][y1][x0] * (1 - fx) + grid[z0][y1][x1] * fx
    c10 = grid[z1][y0][x0] * (1 - fx) + grid[z1][y0][x1] * fx
    c11 = grid[z1][y1][x0] * (1 - fx) + grid[z1][y1][x1] * fx
    c0 = c00 * (1 - fy) + c01 * fy
    c1 = c10 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz

def bake_lighting(grid_res, light_sources, medium_sigma_t_func):
    cache = [[[vec3(0.0) for _ in range(grid_res[0])] for _ in range(grid_res[1])] for _ in range(grid_res[2])]
    # Iterate x-fastest, z-slowest for cache-friendly memory access [S1, unofficial]
    for z in range(grid_res[2]):
        for y in range(grid_res[1]):
            for x in range(grid_res[0]):
                voxel_pos = vec3(float(x) + 0.5, float(y) + 0.5, float(z) + 0.5)
                li = vec3(0.0)
                for light in light_sources:
                    light_dir = normalize(light.position - voxel_pos)
                    dist_to_light = distance(voxel_pos, light.position)
                    optical_depth = 0.0
                    sample_t = 0.0
                    step = 0.1
                    while sample_t < dist_to_light:
                        sample_t += step
                        sigma_t_at_sample = medium_sigma_t_func(voxel_pos + light_dir * sample_t)
                        optical_depth += sigma_t_at_sample * step
                    transmittance_to_light = math.exp(-optical_depth)
                    li += light.intensity * transmittance_to_light
                cache[z][y][x] = li
    return cache

def render_with_baked_lighting(ray_origin, ray_direction, t_min, t_max, step_size, sim_grid, cache):
    color = vec3(0.0)
    transmittance = 1.0
    t = t_min
    while t < t_max:
        sample_pos = ray_origin + ray_direction * t
        sigma_t = sim_grid.get_sigma_t(sample_pos)
        if sigma_t == 0.0:
            t += step_size
            continue
        sigma_s = sim_grid.get_sigma_s(sample_pos)
        li_baked = trilinear_interpolate(cache, sample_pos)
        attenuation = math.exp(-sigma_t * step_size)
        # Standard front-to-back accumulation with albedo factor [G]
        contribution = transmittance * (1.0 - attenuation) * (sigma_s / sigma_t) * li_baked
        color += contribution
        transmittance *= attenuation
        if transmittance < 1e-4:
            break
        t += step_size
    return color
```

## Subtopics

### [Hybrid Preshading with Postclassification](2171-hybrid-preshading-with-postclassification.md)
Decouples classification from shading to balance fidelity and performance, performing shading before interpolation using a precomputed reflectance map. Choose when material assignment accuracy is critical but shading cost is prohibitive.

### [Pre-computation](2330-pre-computation.md)
Calculates intermediate radiance variables and their derivatives as voxels to avoid redundant calculations during ray marching. Distinguished by its hybrid Monte Carlo/diffusion approach for direct/indirect light. Choose for optimizing complex light transport integrals per sample.

### [Precomputed Radiance Transfer (PRT)](9429-precomputed-radiance-transfer-prt.md)
Models light interaction with surfaces using transfer functions, allowing arbitrary dynamic lighting at runtime. Choose when dynamic lighting changes are required and higher runtime computational cost is acceptable.

## Operating characteristics
*   **Time Complexity:** The baking pass is $O(V \cdot L \cdot S)$, where $V$ is the number of voxels, $L$ is the number of light sources, and $S$ is the number of samples per light for the precomputation [S1, unofficial][S2]. The runtime rendering pass is $O(R \cdot S_r)$, where $R$ is the number of rays and $S_r$ is the number of samples per ray, but with a significantly reduced constant factor due to the skipped lighting evaluation [S1, unofficial].
*   **Memory Complexity:** $O(V)$, where $V$ is the number of voxels in the lighting cache. The cache resolution can be lower than the simulation grid, reducing memory usage [S4, unofficial].
*   **Measured Performance:** Speeds up rendering by skipping the evaluation of $L_i$ at each raymarching step [S1, unofficial]. However, the initial baking pass takes a while [S1, unofficial].
*   **Strengths:** Significantly reduces per-frame computational load for static lighting scenarios [S1, unofficial][S2].
*   **Limitations:** Requires re-baking for any changes in lighting or simulation [S1, unofficial][S2]. View-independent but scene and light source dependent [S3, unofficial].
*   **When to use:** Not given in the sources. The technique is primarily mentioned for reference and historical reasons rather than current practical utility [S1, unofficial].

## Background
Nishita et al. [71] proposed precomputing the intensity of first-order scattering of sky light at each voxel based on optical depth [S2]. Harris and Lastra [39] proposed a cloud shading algorithm for flight simulators where multiple forward scattering is approximated in a preprocessing step [S2]. The "Method [11]" approach for outdoor scenes with clouds and lightning precomputes direct and indirect intensities at basic light source points in a grid [S2]. The technique is often mentioned for reference and historical reasons rather than current practical utility in modern real-time engines, which may prefer other PRT or neural methods [S1, unofficial].

## Sources
[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S3] PDF CS 519: Scientific Visualization - University of Illinois Urbana-Champaign, https://courses.grainger.illinois.edu/cs519/fa2017/Lecture%2012%20-%20Volume%20Visualization.pdf, fetched 2026-10-27 (unofficial)
[S4] Volumetric Cloud Rendering - Jack Tollenaar, https://www.jacktollenaar.top/articles/clouds.html, fetched 2026-10-29 (unofficial)
