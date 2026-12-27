# Optically Thin Approximation Correction

Also called: Exospheric Optical Depth Correction, Self-absorption and Secondary Scattering Correction

## Overview
This method applies first-order correction terms to the optically thin approximation to account for photon loss due to self-absorption and secondary scattering in participating media [S1]. It improves accuracy by modeling the attenuation of solar photons traveling to a scattering point and the attenuation of scattered photons traveling to the observer [S1]. It is specifically designed for tomographic retrieval in low-density, optically thin environments like planetary exospheres, differing from generic volume rendering by its focus on inverse problem regularization and parametric spherical harmonic bases [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Density distribution $\rho$, line-of-sight (LOS) parameterization $S$, voxel grid geometry, cross-section $\sigma$ (dependent on local temperature), and the forward tomographic operator $F$.
*   **Outputs:** Corrected radiance $I_{corr}$.

**Data Structures:**
*   **Voxel Grid:** 3D array of density values $\rho$.
*   **Index Arrays:** $r, e, a$ defining the ray traversal path through the voxel grid.
*   **Length Array:** $\Delta l$ containing the path length segments within each voxel along the LOS.
*   **Cumulative Sum Array:** Used to compute optical depths efficiently.

**Formulas:**
The corrected radiance is defined as [S1]:
$$ I_{corr} = \int F \rho e^{-\tau_1} e^{-\tau_2} dl $$
where $S$ is the LOS parameterized by $l \in [0, \infty]$ [S1].

1.  **Self-Absorption Correction ($\tau_1$):** Accounts for the loss of solar photons as they travel from the Sun to the scattering point $P_s$ along path $S_1$ [S1]. The reduction factor is $e^{-\tau_1}$ [S1].
2.  **Secondary Scattering Correction ($\tau_2$):** Accounts for the loss of photons due to secondary scattering between the scattering point $P_s$ and the spacecraft along path $S_2$ [S1]. The reduction factor is $e^{-\tau_2}$ [S1].
3.  **Optical Depth Calculation:** $\tau_1$ and $\tau_2$ depend on the cross-section $\sigma$, which is a function of the local exospheric temperature [S1].

**Algorithm Steps:**
1.  **Discretize the Integral:** Convert the integral into an inner product form [S1]:
    $$ I_{corr} = F_1 \rho \cdot \text{cumsum}(...) $$
    where $F_1$ is a custom raytracer operator [S1].
2.  **Compute $\tau_1$ (Self-Absorption):**
    *   Define LOS $S_1$ originating at each voxel centroid and propagating sunwards [S1].
    *   Calculate the optical depth $\tau_1$ along $S_1$ using the cumulative sum of density and cross-section [S1].
    *   Apply the reduction factor $e^{-\tau_1}$ to the density $\rho$ [S1].
    *   *Note:* $F_1$ is an approximation because voxel centroids do not lie directly on the continuous path $S_1$ [S1].
3.  **Compute $\tau_2$ (Secondary Scattering):**
    *   Calculate $\tau_2$ along the primary LOS $S$ (from scattering point to spacecraft) [S1].
    *   Factor the term $e^{-\tau_2}$ out of the product with $\rho$ by only considering points along LOS $S$ [S1].
    *   Reuse the existing index arrays $r, e, a$ and length array $\Delta l$ associated with the primary LOS $S$, as $S_2$ lies along $S$ [S1].
4.  **Combine Corrections:** Multiply the density $\rho$ by both correction factors $e^{-\tau_1}$ and $e^{-\tau_2}$ before applying the tomographic operator $F$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_optically_thin_correction(density, voxel_centroids, sun_direction, spacecraft_position, cross_section_func, temperature_field):
    """
    Computes corrected radiance using self-absorption and secondary scattering corrections.
    
    Args:
        density: 3D array of density values rho.
        voxel_centroids: List of 3D coordinates for each voxel centroid.
        sun_direction: Unit vector pointing from the scattering point to the Sun.
        spacecraft_position: 3D coordinate of the spacecraft/observer.
        cross_section_func: Function sigma(T) returning cross-section based on temperature.
        temperature_field: 3D array of temperature values.
        
    Returns:
        corrected_radiance: Scalar or array of corrected radiance values.
    """
    # Step 1: Compute Self-Absorption Optical Depth (tau_1)
    # For each voxel, trace a ray sunwards from its centroid
    tau_1_values = []
    for centroid in voxel_centroids:
        # Define path S1 from centroid towards the Sun
        # Note: This is an approximation as centroids may not lie exactly on the ideal photon path [S1]
        path_S1 = trace_ray_sunwards(centroid, sun_direction, voxel_grid_bounds)
        
        # Calculate optical depth along S1
        # tau_1 = integral(sigma * rho) along S1
        # Use cumulative sum for efficiency
        sigma_S1 = [cross_section_func(temperature_field[v]) for v in path_S1.voxels]
        rho_S1 = [density[v] for v in path_S1.voxels]
        delta_l_S1 = path_S1.segment_lengths
        
        # Cumulative sum of optical depth
        tau_1_segment = [sigma * rho * dl for sigma, rho, dl in zip(sigma_S1, rho_S1, delta_l_S1)]
        tau_1 = sum(tau_1_segment) # Or use cumsum if intermediate values are needed
        tau_1_values.append(tau_1)
    
    # Apply self-absorption correction factor
    corrected_density_self_abs = density * exp(-array(tau_1_values))
    
    # Step 2: Compute Secondary Scattering Optical Depth (tau_2)
    # tau_2 is calculated along the primary LOS S (from scattering point to spacecraft)
    # Reuse index arrays r, e, a and length array delta_l from the primary LOS traversal [S1]
    
    # Assume primary LOS traversal data is available from the main tomographic projection
    # path_S contains voxels and segment lengths along the LOS to the spacecraft
    sigma_S2 = [cross_section_func(temperature_field[v]) for v in path_S.voxels]
    rho_S2 = [corrected_density_self_abs[v] for v in path_S.voxels] # Use corrected density for consistency
    delta_l_S2 = path_S.segment_lengths
    
    # Calculate tau_2
    tau_2_segment = [sigma * rho * dl for sigma, rho, dl in zip(sigma_S2, rho_S2, delta_l_S2)]
    tau_2 = sum(tau_2_segment)
    
    # Apply secondary scattering correction factor
    # Factor out e^(-tau_2) from the product with rho [S1]
    final_correction_factor = exp(-tau_2)
    
    # Step 3: Compute Corrected Radiance
    # Apply the forward tomographic operator F1 (or F) to the doubly corrected density
    # I_corr = F1 * (corrected_density_self_abs * final_correction_factor)
    # Note: The exact implementation of F1 involves a custom raytracer operator [S1]
    
    # Simplified representation of the inner product discretization
    # I_corr = dot(F1_operator, corrected_density_self_abs * final_correction_factor)
    
    # Since F1 is a custom operator, we represent the final step as applying the operator
    # to the fully corrected density field.
    corrected_radiance = apply_tomographic_operator(F1, corrected_density_self_abs * final_correction_factor)
    
    return corrected_radiance

def trace_ray_sunwards(centroid, sun_direction, bounds):
    """
    Traces a ray from a voxel centroid in the direction of the Sun.
    Returns a path object with voxels and segment lengths.
    """
    # Implementation details for ray-voxel intersection
    # This is an approximation as centroids do not lie directly on the path S [S1]
    pass

def apply_tomographic_operator(operator, density):
    """
    Applies the forward tomographic operator to the density field.
    """
    # Implementation of the custom raytracer operator F1 [S1]
    pass
```

**Parameters:**
*   **Cross-section $\sigma$:** Function of local exospheric temperature [S1].
*   **Optical Depth $\tau_1, \tau_2$:** Derived from $\sigma$ and $\rho$ [S1].

**Edge Cases and Pitfalls:**
*   **Voxel Centroid Approximation:** The operator $F_1$ is an approximation because voxel centroids do not lie directly on the continuous path $S_1$ [S1].
*   **Temperature Dependence:** The cross-section $\sigma$ varies with temperature, requiring accurate temperature field data [S1].
*   **Array Reuse:** Correctly reusing index arrays $r, e, a$ and length array $\Delta l$ for $\tau_2$ is critical for efficiency, as $S_2$ lies along the primary LOS $S$ [S1].

## Subtopics

### [Exospheric Hydrogen Tomographic Retrieval](19333-exospheric-hydrogen-tomographic-retrieval.md)
This method retrieves the three-dimensional density distribution of atomic hydrogen in Earth's exosphere from Lyman-alpha (Lyα) photon radiance measurements. It solves the inverse problem of the single-scattering emission model, motivated by the Carruthers Geocorona Observatory mission. It differs from generic tomography by using a parametric spherical harmonic basis for angular variations and Tikhonov regularization for radial smoothness, specifically addressing the low-signal, optically thin nature of the exosphere.

## Operating characteristics
*   **Time Complexity:** The method involves ray tracing for each voxel (for $\tau_1$) and the primary LOS (for $\tau_2$). The use of cumulative sums and array reuse for $\tau_2$ optimizes the computation [S1].
*   **Memory Complexity:** Requires storage for density, temperature, index arrays, and length arrays [S1].
*   **Strengths:** Improves accuracy of optically thin approximations in planetary exospheres by accounting for self-absorption and secondary scattering [S1]. Efficient implementation through array reuse [S1].
*   **Limitations:** Approximation due to voxel centroid placement [S1]. Requires accurate temperature and density data [S1].
*   **When to Use:** Suitable for tomographic retrieval in optically thin, low-density media like planetary exospheres where self-absorption and secondary scattering are non-negligible [S1].
*   **When Not to Use:** Not suitable for optically thick media where multiple scattering dominates, or when high precision is required for ray paths not aligned with voxel centroids [S1].

## Background
The method was introduced by J. H. Zoennchen et al. (2024) in the context of the TomoSphero framework for fast differentiable projectors for planetary and solar tomography on spherical grids [S1]. It addresses limitations of the basic optically thin approximation described in earlier sections of their work [S1]. The motivation stems from the need for accurate radiance modeling in the Carruthers Geocorona Observatory mission [S1].

## Sources
[S1] TomoSphero: Fast Differentiable Projector for Planetary and Solar Tomography on Spherical Grids, https://doi.org/10.3847/1538-4357/ae6db5, fetched 2026-10-30
