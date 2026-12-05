# Multi-Scattering Cached

Also called: MSC

## Overview
Multi-Scattering Cached (MSC) is a real-time volumetric rendering algorithm that approximates multiple light scattering in participating media by introducing a local sampling cloud at a short distance from the primary ray's branching point [S1]. It builds on [Single-Scattering Cached](24226-single-scattering-cached.md) by using its precalculated photon map to simulate irradiance from the immediate vicinity of the sampled point, thereby producing details in shadowed areas that single-scattering methods lack [S1]. Unlike single-scattering approximations which fail to capture indirect illumination, MSC increases visual fidelity for dense clouds at the cost of higher computational complexity [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A volumetric density field (typically hierarchical, e.g., OpenVDB or similar leaf-cell array), a precalculated photon map from the Single-Scattering Cached (SSC) algorithm, scene parameters (one directional light source, single volumetric cloud), and rendering parameters (density multiplier, sphere of influence radius $R$, number of cloud points $N$, absorption coefficient adjustment).
*   **Outputs:** The final color and opacity of the volume at the current sample point.

**Data Structures:**
*   **Photon Map:** Inherited from SSC. Stores photon positions, flux, and scattering directions. [S1]
*   **Sampling Cloud:** A set of $N$ points $\{x_j\}_{j=1}^N$ defined relative to a local center. [S1]

**Parameters:**
*   $R$: Maximum radius of the sphere of influence for the local cloud. [S1]
*   $N$: Number of points in the sampling cloud. [S1]
*   $d$: Density multiplier. [S1]
*   $\sigma_a$: Absorption coefficient. In MSC, this is set higher than in standard SSC to effectively illuminate only directly illuminated parts of the cloud, increasing dynamic range deep in the cloud where MS plays a greater role [S1].
*   Phase Function: Isotropic. [S1]
*   Alpha Accumulation Limit: 95% (optimization threshold). [S1]

**Steps:**

1.  **Primary Ray Sampling:** Cast the primary ray through the volume. Sample the density at the current point $x$. Use the SSC algorithm to compute the single-scattering contribution. Note that the SSC algorithm is modified with a higher absorption coefficient $\sigma_a$ [S1].

2.  **Generate Local Sampling Cloud:**
    *   Define a local coordinate system centered at the branching point (or current sample point) $x$.
    *   Generate $N$ points $x_j$ for $j=1 \dots N$.
    *   For each point $x_j$:
        *   Assign a uniformly random scattering direction vector. [S1]
        *   Calculate the distance $r_x$ from the local center:
            $$ r_x = \frac{R}{\sqrt{N}} $$
            where $R$ is the maximum radius of the sphere of influence. [S1]
        *   Position $x_j$ at distance $r_x$ from the center in the random direction. [S1]
    *   *Note:* In each frame of an animation, the position of these sampling points is randomized. For high-performance settings, randomization may be disabled to speed up image stabilization [S1].

3.  **Compute Multi-Scattering Integral:**
    *   For each point $x_j$ in the cloud, compute the multi-scattering contribution. The integral between the initial sampling point $x$ and the cloud point $x_j$ is approximated by taking the density value at both points.
    *   The multi-scattering term $tx_{ms}$ is calculated as [S1]:
        $$ tx_{ms} = \sum_{j=1}^{n} \frac{|x - x_j|}{dx + dx_j} + tx_{j}^{ss} $$
        Where:
        *   $|x - x_j|$ is the distance between the initial point and the cloud point.
        *   $dx$ and $dx_j$ are the density values at the initial point and the cloud point, respectively.
        *   $tx_{j}^{ss}$ is the single-scattering contribution computed for the cloud point $x_j$ using the underlying SSC algorithm with the photon map.
        *   $n$ is the number of points in the cloud (typically $N$). [S1]

4.  **Color Transformation:**
    *   Transform the obtained intensity into cloud color using an isotropic phase function. [S1]

5.  **Composite:**
    *   Combine the single-scattering result from step 1 and the multi-scattering result from step 3 to produce the final color.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multi_scattering_cached(point_x, density_field, photon_map, R, N, sigma_a_high, is_high_performance):
    """
    Computes multi-scattering contribution for a point in a volumetric cloud.
    
    Args:
        point_x: Current 3D position on the primary ray.
        density_field: Object providing density queries.
        photon_map: Pre-calculated photon map from SSC.
        R: Maximum radius of the sphere of influence.
        N: Number of points in the sampling cloud.
        sigma_a_high: Higher absorption coefficient for SSC to limit illumination to direct light.
        is_high_performance: Boolean; if True, disable randomization.
        
    Returns:
        Multi-scattering color contribution.
    """
    # 1. Get density at current point
    density_x = density_field.query(point_x)
    
    # 2. Generate sampling cloud points
    cloud_points = []
    # Distance from center for all points in the cloud
    rx = R / math.sqrt(N)
    
    for j in range(N):
        # Random direction
        if is_high_performance:
            # Deterministic or cached position for stabilization
            # Implementation detail: [G] Use a fixed hash-based position for reproducibility if randomization is off
            direction = get_deterministic_direction(j)
        else:
            direction = random_unit_vector()
            
        # Position relative to local center (point_x)
        # Note: The source defines rx as distance from local center.
        # We assume the cloud is centered at point_x or a nearby branching point.
        # For simplicity, we center at point_x.
        point_xj = point_x + direction * rx
        
        cloud_points.append(point_xj)
        
    # 3. Compute MS integral
    ms_contribution = 0.0
    
    for xj in cloud_points:
        density_xj = density_field.query(xj)
        
        # Approximate integral term: |x - xj| / (dx + dxj)
        # Note: Source formula (7) is txms = sum( |x-xj| / (dx + dxj) + txj_ss )
        # This implies the term is added to the SSC result.
        
        dist_x_xj = distance(point_x, xj)
        
        # Avoid division by zero
        denom = density_x + density_xj
        if denom < 1e-6:
            denom = 1e-6
            
        integral_term = dist_x_xj / denom
        
        # Compute SSC contribution for the cloud point xj
        # Using the modified SSC with higher absorption
        ss_contribution_xj = compute_ssc_cached(xj, density_field, photon_map, sigma_a_high)
        
        ms_contribution += integral_term + ss_contribution_xj
        
    # 4. Apply Isotropic Phase Function
    # Note: Source states MS factor uses isotropic phase function for transforming intensity into cloud color.
    # [G] Assuming standard isotropic phase function value of 1/(4*pi) or normalized to 1 depending on convention.
    # Since the source doesn't specify the exact scaling factor for the isotropic function in the final color,
    # we apply a generic isotropic weighting.
    phase_value = 1.0 / (4.0 * math.pi) 
    
    final_color = ms_contribution * phase_value
    
    return final_color
```

## Subtopics

### Simplified Multi-Scattering with cached photon map
A multi-scattering algorithm created based on the Single-Scattering Cached algorithm and its photon map, with simplifications to achieve real-time interaction performance [S1]. It assumes the scene has one directional light source (sun), renders a single volumetric cloud, and considers only the properties of the cloud located at a short distance from the point under consideration as important [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The complexity is dominated by the generation of $N$ cloud points and the evaluation of the SSC algorithm for each point. Performance scales with $N$ and the cost of the SSC query. [S1]
*   **Memory:** Requires storing the photon map from the SSC algorithm. The size of the highest resolution cloud data was 239 Megabytes in the cited implementation, compared to the original 62 MB, due to unfavorable padding of the leaf cell array of the hierarchical structure [S1].

**Measured Performance:**
*   For a density multiplier of 1620:
    *   MS High Quality: 89.66 ms [S1]
    *   MS High Performance: 25.56 ms [S1]
*   For a density multiplier of 12.96:
    *   MS High Quality: 208.89 ms [S1]
    *   MS High Performance: 34.12 ms [S1]
*   Comparison with SSC for density 1620: SSC High Quality 4.24 ms, SSC High Performance 1.18 ms [S1].
*   Comparison with SSC for density 12.96: SSC High Quality 6.23 ms, SSC High Performance 1.42 ms [S1].

**Strengths and Limitations:**
*   **Strengths:** Produces details in dark/shadowed parts of the cloud structure, resulting in a visual effect less different from reference renderers than single-scattering methods [S1]. Increases dynamic range deep in the cloud [S1].
*   **Limitations:** Slow performance for thinner clouds. This is because the optimization samples the denser structure with the primary ray only to the point where it is profitable (alpha accumulation limit of 95%). Thinner clouds are less sensitive to step length, so increasing step length recovers performance [S1]. The use of multi-scattering is profitable only in the case of dense clouds; below a certain density, the capabilities are reduced [S1].

**When to Use:**
*   Use for dense volumetric clouds where real-time interaction is required and visual fidelity in shadowed areas is critical. [S1]
*   Do not use for very thin clouds or scenes with multiple light sources, as the algorithm assumes a single directional light and specific density thresholds [S1].

## Background
The Multi-Scattering Cached algorithm was developed by M. Bajkowski and D. Szajerman and presented in 2024 [S1]. It was created on the basis of the Single-Scattering Cached algorithm and the photon map used in it, aiming to achieve performance that allows real-time interaction while approximating multiple scattering effects [S1].

## Sources
[S1] Single-Scattering and Multi-Scattering in Real-time ..., https://www.iccs-meeting.org/archive/iccs2024/papers/148360159.pdf, fetched 2026-10-29
