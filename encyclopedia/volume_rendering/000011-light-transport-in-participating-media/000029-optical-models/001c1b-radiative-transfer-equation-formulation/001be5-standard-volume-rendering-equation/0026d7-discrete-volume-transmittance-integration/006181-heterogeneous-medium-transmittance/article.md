# Heterogeneous Medium Transmittance

Also called: Heterogeneous Medium Transmittance Evaluation, Transmittance Computation, Transmittance Rendering, computeTransmittance

## Overview
Heterogeneous Medium Transmittance computes the probability that light travels between two points through a medium with spatially varying optical properties, solving the visibility problem in participating media where extinction coefficients are not uniform [S1, S3, unofficial]. Unlike [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) which relies on closed-form solutions for simple geometries, or [Unbiased Line Integration](9583-unbiased-line-integration.md) which samples continuously, this method discretizes the ray path into segments and evaluates transmittance piecewise [S1, S3, unofficial]. It sets itself apart by explicitly handling material heterogeneity, allowing different transparent materials or varying densities within a single traversal path [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two endpoints $p_1$ and $p_2$ defining the ray segment; a representation of the heterogeneous medium (e.g., a voxel grid storing optical coefficients and geometric data) [S1, S3, unofficial].
*   **Outputs:** A scalar transmittance value $T \in [0, 1]$ representing the fraction of light energy surviving the traversal [S3, unofficial].

**Data Structures:**
The medium is typically represented as a voxel grid. Each voxel stores:
*   Transmittance or extinction coefficient (scalar or vector) [S3, unofficial].
*   Surface normal at voxel boundaries [S3, unofficial].
*   Refraction index [S3, unofficial].

**Steps:**
1.  **Ray Definition:** Compute the direction vector $\vec{d}$ and total distance $L$ between $p_1$ and $p_2$ [S1, unofficial]:
    $$ \vec{d} = p_2 - p_1 $$
    $$ L = \|\vec{d}\| $$
    $$ \hat{u} = \frac{\vec{d}}{L} $$
2.  **Discretization:** Subdivide the ray segment into $N$ sub-segments $d_i$ corresponding to the traversal through distinct material regions or voxels [S1, S3, unofficial]. Identify intersection points with voxel boundaries or refraction surfaces [S3, unofficial].
3.  **Local Transmittance Evaluation:** For each segment $i$ of length $d_i$, determine the local extinction coefficient $\sigma_i$ [S2, S3, unofficial]. In refraction-aware models, $\sigma_i$ calculates the transparent attenuation of the specific material traversed [S3, unofficial].
4.  **Accumulation:** Compute the transmittance for each segment and multiply them together [S1, S3, unofficial]:
    $$ T = \prod_{i=0}^{N} e^{-\sigma_i d_i} $$
    Source [S3, unofficial] presents the product form as $\prod_{i=0}^{N} e^{\sigma(d_i)}$ where $\sigma(d_i)$ calculates transparent attenuation; standard radiative transfer uses a negative exponent for positive extinction coefficients.
5.  **Refraction Handling (Optional):** If the medium involves refraction, the traversal distance $d_i$ between refraction points is estimated using the voxel thickness and the angle of incidence $\theta$ [S3, unofficial]:
    $$ d_i = \left\| \frac{\text{thickness} \times T_{\text{voxel}}(T_i)}{\cos \theta} \right\| $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_heterogeneous_transmittance(p1, p2, voxel_grid):
    direction = p2 - p1
    total_dist = length(direction)
    if total_dist == 0:
        return 1.0
    unit_dir = direction / total_dist
    transmittance = 1.0
    t = 0.0
    current_pos = p1
    while t < total_dist:
        # [G] Standard 3D DDA: compute distance to next voxel boundary along unit_dir
        t_boundary = voxel_grid.next_boundary(current_pos, unit_dir)
        step_dist = min(t_boundary - t, total_dist - t)
        if step_dist > 0:
            sigma = voxel_grid.query(current_pos)
            transmittance *= exp(-sigma * step_dist)
            if transmittance < 1e-6:
                return 0.0
        t += step_dist
        current_pos = p1 + unit_dir * t
    return transmittance
```

**Parameters:**
*   $\mu_a$: Absorption coefficient [S2, unofficial].
*   $\mu_s$: Scattering coefficient [S2, unofficial].
*   $\sigma_t = \mu_a + \mu_s$: Extinction coefficient [S1, unofficial].
*   $n$: Refraction index (for refraction-aware transmittance) [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Multiplying many small transmittance values can lead to underflow; early exit or logarithmic summation is recommended [S1, unofficial].
*   **Boundaries:** Incorrectly calculating traversal length $d_i$ at voxel boundaries (especially with refraction) leads to inaccurate transmittance [S3, unofficial].

## Subtopics

### [Transmittance Mapping](7461-transmittance-mapping.md)
Transmittance Mapping is a differentiable method for approximating volume transmittance using bounds derived from the theory of moments. It solves the problem of computing visibility in inverse rendering tasks, such as pose recovery and 3D reconstruction, where gradients with respect to scene parameters are required. Unlike shadow mapping variants, which fail in empty space and suffer from geometric inaccuracies, Transmittance Mapping provides a principled, volume-based approximation that correctly reports constant 1 transmittance in free space while maintaining efficiency comparable to shadow mapping. It builds on [Heterogeneous Medium Transmittance](4909-heterogeneous-medium-transmittance.md) by providing a differentiable, moment-based approximation of the transmittance integral.

### Aggregated Interior Visibility (AIV)
AIV is a global visibility function $\hat{V}(\omega)$ representing the average visibility from points on the surfaces inside a voxel through the entire scene along direction $\omega$ [S4, unofficial]. It is used to model spatial correlation between voxels, which traditional Beer-Lambert law fails to do [S4, unofficial]. Traditional volumetric models assume transmittance is exponential and cannot model spatial correlation, producing incorrect results when voxels are positively or negatively correlated even if per-voxel visibilities are identical [S4, unofficial]. AIV accumulates voxel contributions using the product of their individual AIV values to correctly handle these correlations [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Depends on the medium representation. Voxel grids require $O(V)$ memory where $V$ is the number of voxels [S3, unofficial].
*   **Strengths:** Handles heterogeneous media with different materials in a single object [S3, unofficial]; efficient for real-time rendering when voxelized [S3, unofficial]; differentiable variants exist for inverse rendering [S1, unofficial].
*   **Limitations:** Discretization error if segments are too coarse [S1, unofficial]; requires pre-computed voxel data or ray marching overhead [S3, unofficial]; traditional exponential models fail to capture spatial correlation without extensions like AIV [S4, unofficial].
*   **When to use:** When rendering transparent or participating media with varying material properties; when differentiability is required for inverse rendering [S1, unofficial]; when real-time performance is needed with voxelized data [S3, unofficial].
*   **When not to use:** For homogeneous media where analytic solutions are faster and more accurate [S1, unofficial].

## Background
The concept of transmittance in heterogeneous media is rooted in the Radiative Transfer Equation (RTE) and the Beer-Lambert law [S2, S3, unofficial]. Early methods focused on homogeneous materials [S3, unofficial]. The voxelization approach for real-time GPU-based rendering of heterogeneous transparent objects was developed to allow multiple materials within a single object, storing surface normal, transmittance coefficient, and refraction index per voxel [S3, unofficial]. The Aggregated Interior Visibility (AIV) method was introduced to address the limitation of traditional volumetric models in handling spatial correlation between voxels, which is a long-range effect not captured by local extinction coefficients [S4, unofficial]. Transmittance Mapping was developed to provide differentiable transmittance approximations for inverse rendering tasks [S1, unofficial].

## Sources
[S1] Volume Rendering: Implementation, https://computergraphics.stackexchange.com/questions/5220/volume-rendering-implementation, fetched 2026-10-26 (unofficial)
[S2] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S3] Real-time GPU-Based Voxelization and Applications, https://minds.wisc.edu/items/e8fdcf0a-3edc-4603-82ef-f91f70900877, fetched 2026-10-29 (unofficial)
[S4] Efficient Scene Appearance Aggregation for Level-of-Detail Rendering, https://core.ac.uk/works/391729893, fetched 2026-11-01 (unofficial)
