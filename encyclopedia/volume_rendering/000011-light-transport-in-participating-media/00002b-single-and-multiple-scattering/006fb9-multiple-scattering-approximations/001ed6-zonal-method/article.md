# Zonal Method

Also called: Isotropic Volume Radiosity, Radiosity Method for Volumes, Method of diffuse radiosity for volumes

## Overview
The Zonal Method is a deterministic technique for computing multiple scattering in participating media by extending classical diffuse radiosity from surfaces to volumetric elements (voxels) [S1][S2, book][S3, unofficial][S4]. It assumes isotropic scattering, transforming the radiative transfer equation into a linear system for voxel source terms, and is distinct from sibling methods like [Unidirectional Importance Sampling for Double-Scattering](2151-unidirectional-importance-sampling-for-double-scattering.md) or [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md) by relying on explicit form factors between all voxel pairs [S1][S2, book]. It targets high-albedo media like atmospheric clouds where multiple scattering dominates [S4].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset discretized into $N$ voxels (typically a regular grid of $n \times n \times n$ voxels). For each voxel $i$, the albedo $a(X_i)$ (fraction of intercepted flux scattered) and emissivity $E(X_i)$ (first bounce of external illumination) are required [S3, unofficial][S4].
*   **Output:** The source term $g(X_i)$ for each voxel, representing self-emitted plus scattered energy, and a final view-dependent image [S1][S2, book][S3, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array of voxels, each treated as a unit volume element for simplicity [S3, unofficial][S4].
*   **Form Factor Matrix:** An $N \times N$ matrix storing $F_{ij}$, the fraction of flux originating at voxel $X_j$ intercepted by voxel $X_i$ [S1][S2, book][S3, unofficial].
*   **Source Vector:** A vector $g$ of size $N$ storing the unknown source terms $g(X_i)$ [S3, unofficial].

**Formulas:**
The core equation relates the source term $g(X_i)$ to the emissivity $E(X_i)$ and the scattering from all other voxels [S3, unofficial][S4]:

$$ g(X_i) = E(X_i) + a(X_i) \sum_{j} F_{ij} g(X_j) $$

Where:
*   $g(X_i)$ is the source term (voxel radiosity) for voxel $i$, defined as the self-emitted plus scattered energy [S1][S2, book].
*   $E(X_i)$ is the emissivity, including the first bounce of external illumination propagated as in the first pass of Kajiya and Von Herzen [S3, unofficial][S4].
*   $a(X_i)$ is the albedo of voxel $i$, the portion of intercepted flux that is scattered [S3, unofficial][S4].
*   $F_{ij}$ is the form factor representing the fraction of flux from voxel $X_j$ intercepted by voxel $X_i$ [S3, unofficial][S4].
*   The scattering contribution is defined as $S(X_i) = a(X_i) \sum_{j} F_{ij} g(X_j)$ [S3, unofficial][S4].

The form factor $F_{ij}$ is theoretically a 7-dimensional integral over the volumes of $X_i$, $X_j$, and the rays between them, accounting for transmittance $\tau$ across intervening voxels [S3, unofficial][S4]. Rushmeier approximates this using a single 1D integral along the ray connecting the centers of the two voxels [S3, unofficial][S4].

**Steps:**
1.  **Propagate External Illumination:** Compute the first bounce of external light onto the volume using a method analogous to Kajiya and Von Herzen, storing results as emissivity $E(X_i)$ for each voxel [S3, unofficial][S4].
2.  **Compute Form Factors:** Calculate $F_{ij}$ for all voxel pairs by approximating the 7D integral with a 1D integral along the ray between voxel centers [S3, unofficial][S4]. For an $n \times n \times n$ grid, there are $n^6$ form factors, each computed in $O(n)$ time due to $O(n)$ intervening voxels, totaling $O(n^7)$ [S1][S2, book][S3, unofficial][S4].
3.  **Solve Linear System:** Solve the system $g_i = E_i + a_i \sum_j F_{ij} g_j$ using the Gauss-Seidel iterative method [S1][S2, book]. Convergence is guaranteed in $O(1)$ iterations if albedos $a(X_i)$ are bounded by a constant $r < 1$ [S3, unofficial][S4].
4.  **Final Rendering Pass:** Generate the view-dependent image by ray casting and compositing radiosity values along view rays, interpolating constant voxel values for smoothness [S3, unofficial][S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def zonal_method(voxels, external_light):
    n = len(voxels)
    # Step 1: Propagate External Illumination [G]
    for i in range(n):
        voxels[i].emissivity = compute_first_bounce_illumination(voxels[i], external_light)

    # Step 2: Compute Form Factors [S3, unofficial][S4]
    F = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                F[i][j] = 0.0
            else:
                F[i][j] = compute_1d_transmittance_integral(voxels[j].center, voxels[i].center, voxels)

    # Step 3: Solve Linear System via Gauss-Seidel [S1][S2, book]
    g = [voxels[i].emissivity for i in range(n)]
    for _ in range(10):  # Converges in O(1) iterations if albedo < 1 [S3, unofficial][S4]
        for i in range(n):
            scattering_sum = 0.0
            for j in range(n):
                if i != j:
                    scattering_sum += F[i][j] * g[j]
            g[i] = voxels[i].emissivity + voxels[i].albedo * scattering_sum

    # Step 4: Final Rendering Pass [S3, unofficial][S5, unofficial]
    return g

def compute_first_bounce_illumination(voxel, external_light):
    # Standard ray marching from light sources to voxel center [G]
    return external_light.intensity_at(voxel.center)

def compute_1d_transmittance_integral(start, end, voxels):
    # Approximate 7D integral with 1D integral along ray between centers [S3, unofficial][S4]
    steps = 10
    transmittance = 1.0
    for k in range(steps):
        t = k / steps
        point = (start[0] + t*(end[0]-start[0]), start[1] + t*(end[1]-start[1]), start[2] + t*(end[2]-start[2]))
        tau = find_voxel_density_at(point, voxels)
        transmittance *= (1.0 - tau * (1.0/steps))
    return transmittance

def find_voxel_density_at(point, voxels):
    # Find voxel containing point and return its extinction coefficient [G]
    for v in voxels:
        if v.contains(point):
            return v.extinction
    return 0.0
```

**Edge Cases and Pitfalls:**
*   **Cost:** The direct application has a prohibitive cost of $O(n^7)$ for form factor computation [S1][S2, book][S3, unofficial][S4].
*   **Albedo Bound:** Iterative convergence requires albedos $a(X_i)$ to be bounded by a constant $r < 1$ [S3, unofficial][S4].
*   **Isotropy Assumption:** The method assumes isotropic scattering. If scattering is anisotropic, the source term depends on direction, and this method is not directly applicable without modification [S3, unofficial][S4].

## Subtopics

### [Sobierajski’s method](12284-sobierajski-s-method.md)
A hierarchical extension that reduces form factor computation cost by dynamically determining interaction levels, avoiding the quadratic link phase of classical radiosity.

## Operating characteristics
*   **Time Complexity:** $O(n^7)$ for form factor computation in a direct application on an $n \times n \times n$ grid [S1][S2, book][S3, unofficial][S4]. The linear system solution is $O(1)$ iterations if albedo $< 1$, but each iteration is $O(N^2) = O(n^6)$, which is dominated by form factor computation [S3, unofficial][S4].
*   **Memory Complexity:** $O(N^2) = O(n^6)$ to store the form factor matrix [S1][S2, book].
*   **Strengths:** Provides a deterministic solution for multiple scattering in isotropic media. Extends well-established surface radiosity concepts to volumes [S1][S2, book][S3, unofficial].
*   **Limitations:** Prohibitive computational cost for large volumes due to $O(n^7)$ form factor calculation and $O(n^6)$ memory usage [S1][S2, book][S3, unofficial][S4]. Limited to isotropic scattering [S3, unofficial][S4].
*   **When to Use:** Suitable only for small volumes or low-resolution grids where isotropic scattering is valid, due to the $O(n^7)$ form factor cost [S1][S2, book].
*   **When Not to Use:** Not suitable for large-scale scenes or anisotropic scattering, as the method fundamentally assumes isotropic scattering [S3, unofficial][S4].

## Background
The Zonal Method was introduced by Rushmeier and Torrance [23] and Hottel and Sarofim [24] as an extension of the classical diffuse radiosity method to isotropic participating media [S3, unofficial][S4]. It was originally developed in the field of thermal radiation heat transport [S4]. Rushmeier extended it to include surface-to-volume and volume-to-surface interactions [S3, unofficial][S4]. Sobierajski [26] generalized it to include diffuse hemisphere scattering [S3, unofficial][S4]. Hanrahan et al. [27] proposed hierarchical grouping to reduce the number of form factors [S3, unofficial][S4].

## Sources
[S1] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S2] Global Illumination Techniques for the Simulation of Participating Media, https://inria.hal.science/inria-00510096v1, fetched 2026-10-26 (book)
[S3] [PDF] Optical Models for Direct Volume Rendering - Duke Computer Science, https://courses.cs.duke.edu/spring03/cps296.8/papers/max95opticalModelsForDirectVolumeRendering.pdf, fetched 2026-10-26 (unofficial)
[S4] Optical models for direct volume rendering (PDF) - Academia.edu, https://www.academia.edu/49467168/Optical_models_for_direct_volume_rendering, fetched 2026-10-27
[S5] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
