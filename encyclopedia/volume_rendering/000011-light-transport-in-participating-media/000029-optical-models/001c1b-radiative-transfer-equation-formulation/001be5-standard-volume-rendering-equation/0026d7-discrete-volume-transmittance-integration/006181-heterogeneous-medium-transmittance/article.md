# Heterogeneous Medium Transmittance

Also called: Heterogeneous Medium Transmittance Evaluation, Transmittance Computation, Transmittance Rendering, computeTransmittance

## Overview
Heterogeneous Medium Transmittance computes the probability that light travels between two points through a medium with spatially varying optical properties, solving the visibility problem in participating media where extinction coefficients are not uniform [S1, S2, S3, S4, unofficial]. Unlike [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) which relies on closed-form solutions for simple geometries, or [Unbiased Line Integration](9583-unbiased-line-integration.md) which samples continuously, this method discretizes the ray path into segments (often aligned with voxel boundaries or refraction points) and evaluates transmittance piecewise [S1, S3, unofficial]. It sets itself apart by explicitly handling material heterogeneity, allowing different transparent materials or varying densities within a single traversal path [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two endpoints $p_1$ and $p_2$ defining the ray segment; a representation of the heterogeneous medium (e.g., voxel grid storing extinction coefficients, surface normals, or transmittance coefficients) [S2, S3, unofficial].
*   **Outputs:** A scalar transmittance value $T \in [0, 1]$ representing the fraction of light energy surviving the traversal [S3, unofficial].

**Data Structures:**
The medium is typically represented as a voxel grid. Each voxel $i$ stores:
*   $\sigma_i$: Extinction or transmittance coefficient (scalar or vector depending on wavelength handling) [S2, S3, unofficial].
*   $n_i$: Refraction index (optional, for refraction-aware transmittance) [S3, unofficial].
*   Normal vectors at voxel boundaries (optional, for precise traversal length calculation) [S3, unofficial].

**Steps:**
1.  **Ray Definition:** Compute the direction vector $\vec{d}$ and total distance $L$ between $p_1$ and $p_2$ [S2, unofficial]:
    $$ \vec{d} = p_2 - p_1 $$
    $$ L = \|\vec{d}\| $$
    $$ \hat{u} = \frac{\vec{d}}{L} $$
2.  **Discretization:** Subdivide the ray segment into $N$ sub-segments $d_i$ corresponding to the traversal through distinct material regions or voxels [S1, S3, unofficial]. If using voxel-based traversal, identify intersection points with voxel boundaries or refraction surfaces [S3, unofficial].
3.  **Local Transmittance Evaluation:** For each segment $i$ of length $d_i$, determine the local extinction coefficient $\sigma_i$ [S2, S3, unofficial].
    *   In simple voxel traversal, $\sigma_i$ is the extinction coefficient of the voxel containing segment $i$ [S2, unofficial].
    *   In refraction-aware models, $\sigma_i$ may account for the specific transparent attenuation of the material traversed [S3, unofficial].
4.  **Accumulation:** Compute the transmittance for each segment as $T_i = e^{-\sigma_i d_i}$ (or equivalent attenuation formula) and multiply them together [S1, S3, unofficial]:
    $$ T = \prod_{i=0}^{N} T_i = \prod_{i=0}^{N} e^{-\sigma_i d_i} $$
    *Note: Source [S3, unofficial] presents the formula as $\prod e^{\sigma(d_i)}$ where $\sigma$ calculates "transparent attenuation." In standard radiative transfer, attenuation is negative exponentiation. If $\sigma$ in [S3, unofficial] represents a positive attenuation factor, the formula holds. If $\sigma$ is the standard extinction coefficient, the exponent is negative. We assume standard physical definition where $\sigma_t > 0$ implies decay [S2, unofficial].*
5.  **Refraction Handling (Optional):** If the medium involves refraction, the traversal distance $d_i$ between refraction points is estimated using the thickness of the voxel and the angle of incidence $\theta$ [S3, unofficial]:
    $$ d_i = \left\| \frac{\text{thickness} \times T_{\text{voxel}}(T_i)}{\cos \theta} \right\| $$
    This accounts for the increased path length through tilted voxel boundaries [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_heterogeneous_transmittance(p1, p2, voxel_grid):
    """
    Computes transmittance between p1 and p2 through a voxel grid.
    Assumes voxel_grid provides extinction coefficient sigma(x) for any point x.
    """
    direction = p2 - p1
    total_dist = length(direction)
    
    if total_dist == 0:
        return 1.0

    # Normalize direction
    unit_dir = direction / total_dist
    
    # Discretize the ray. 
    # In a full implementation, this involves marching through the voxel grid
    # to find segment lengths d_i and corresponding sigma_i.
    # Here we assume a helper 'march_ray' that yields (segment_length, sigma) tuples.
    segments = march_ray(p1, p2, unit_dir, voxel_grid)
    
    transmittance = 1.0
    
    for segment_length, sigma in segments:
        # Avoid numerical issues with very small sigma or length
        if segment_length <= 0:
            continue
            
        # Standard Beer-Lambert law: T = exp(-sigma * distance)
        # Note: Source [S3, unofficial] uses product of exp(sigma(di)). 
        # If sigma is defined as positive extinction, exponent is negative.
        # If sigma is defined as "attenuation factor" (positive), exponent is positive?
        # Standard physics: T = exp(-sigma_t * d).
        # We follow standard physics [S2, unofficial] unless sigma is explicitly defined as negative extinction.
        segment_transmittance = exp(-sigma * segment_length)
        
        transmittance *= segment_transmittance
        
        # Early exit if transmittance is negligible
        if transmittance < 1e-6:
            return 0.0
            
    return transmittance

def march_ray(p1, p2, unit_dir, voxel_grid):
    """
    [G] Placeholder for specific voxel traversal algorithm (e.g., 3D DDA).
    Yields tuples of (distance_traveled_in_voxel, extinction_coefficient_in_voxel).
    """
    # Implementation depends on specific voxel traversal technique (e.g., Amanatides & Woo)
    # This function is not defined in the sources but is required for the method.
    pass
```

**Parameters:**
*   $\sigma_a$: Absorption coefficient [S2, unofficial].
*   $\sigma_s$: Scattering coefficient [S2, unofficial].
*   $\sigma_t = \sigma_a + \sigma_s$: Extinction coefficient [S2, unofficial].
*   $n$: Refraction index (for refraction-aware transmittance) [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Multiplying many small transmittance values can lead to underflow. Early exit or logarithmic summation ($\ln T = \sum \ln T_i$) is recommended [S2, unofficial].
*   **Boundaries:** Incorrectly calculating traversal length $d_i$ at voxel boundaries (especially with refraction) leads to inaccurate transmittance [S3, unofficial].
*   **Degenerate Input:** Zero-length segments should be skipped to avoid division by zero or undefined behavior in angle calculations [S3, unofficial].

## Subtopics

### [Transmittance Mapping](7461-transmittance-mapping.md)
Transmittance Mapping is a differentiable method for approximating volume transmittance using bounds derived from the theory of moments. It solves the problem of computing visibility in inverse rendering tasks, such as pose recovery and 3D reconstruction, where gradients with respect to scene parameters are required. Unlike shadow mapping variants, which fail in empty space and suffer from geometric inaccuracies, Transmittance Mapping provides a principled, volume-based approximation that correctly reports constant 1 transmittance in free space while maintaining efficiency comparable to shadow mapping. It builds on [Heterogeneous Medium Transmittance](4909-heterogeneous-medium-transmittance.md) by providing a differentiable, moment-based approximation of the transmittance integral.

### Aggregated Interior Visibility (AIV)
AIV is a global visibility function $\hat{V}(\omega)$ representing the average visibility from points on the surfaces inside a voxel through the entire scene along direction $\omega$ [S4, unofficial]. It is used to model spatial correlation between voxels, which traditional Beer-Lambert law fails to do [S4, unofficial]. Traditional volumetric models assume transmittance is exponential and cannot model spatial correlation, producing incorrect results when voxels are positively or negatively correlated even if per-voxel visibilities are identical [S4, unofficial]. AIV accumulates voxel contributions using the product of their individual AIV values to correctly handle these correlations [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of segments $N$ (or voxels traversed) $O(N)$ [S1, S3, unofficial].
*   **Memory Complexity:** Depends on the medium representation. Voxel grids require $O(V)$ memory where $V$ is the number of voxels [S3, unofficial].
*   **Strengths:** Handles heterogeneous media with different materials in a single object [S3, unofficial]; efficient for real-time rendering when voxelized [S3, unofficial]; differentiable variants exist for inverse rendering [S1, unofficial].
*   **Limitations:** Discretization error if segments are too coarse [S1, unofficial]; requires pre-computed voxel data or ray marching overhead [S3, unofficial]; traditional exponential models fail to capture spatial correlation without extensions like AIV [S4, unofficial].
*   **When to use:** When rendering transparent or participating media with varying material properties; when differentiability is required for inverse rendering [S1, unofficial]; when real-time performance is needed with voxelized data [S3, unofficial].
*   **When not to use:** For homogeneous media where analytic solutions are faster and more accurate [S1, unofficial]; when high-fidelity spatial correlation is critical and AIV is not implemented [S4, unofficial].

## Background
The concept of transmittance in heterogeneous media is rooted in the Radiative Transfer Equation (RTE) and the Beer-Lambert law [S2, S3, unofficial]. Early methods focused on homogeneous materials [S3, unofficial]. The voxelization approach for real-time GPU-based rendering of heterogeneous transparent objects was developed to allow multiple materials within a single object, storing surface normal, transmittance coefficient, and refraction index per voxel [S3, unofficial]. The Aggregated Interior Visibility (AIV) method was introduced to address the limitation of traditional volumetric models in handling spatial correlation between voxels, which is a long-range effect not captured by local extinction coefficients [S4, unofficial]. Transmittance Mapping was developed to provide differentiable transmittance approximations for inverse rendering tasks [S1, unofficial].

## Sources
[S1] Volume Rendering: Implementation, https://computergraphics.stackexchange.com/questions/5220/volume-rendering-implementation, fetched 2026-10-26 (unofficial)
[S2] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S3] Real-time GPU-Based Voxelization and Applications, https://minds.wisc.edu/items/e8fdcf0a-3edc-4603-82ef-f91f70900877, fetched 2026-10-29 (unofficial)
[S4] Efficient Scene Appearance Aggregation for Level-of-Detail Rendering, https://core.ac.uk/works/391729893, fetched 2026-11-01 (unofficial)
