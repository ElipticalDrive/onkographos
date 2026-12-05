# Transmitted Caustic Estimation via Local Space Path Tracing

Also called: Caustic Estimator, Two-Point Tracing for Caustics

## Overview
An unbiased estimator for transmitted caustics through glass panels with surface perturbations, bubbles, and heterogeneous refractive index (RIF) [S1]. It solves the difficulty of sampling Specular-Diffuse-Specular (SDS) paths in complex glass assemblies, which bidirectional path tracers struggle to capture effectively [S1]. Unlike bidirectional methods like Pediredla [12], this method transforms the problem into a local panel space to simplify intersection and estimation [S1].

## How it works
**Inputs:**
*   Ray origin and direction in world space [S1].
*   Composite glass panel geometry (mesh, surface perturbations, bubbles, RIF) [S1].
*   Transformation matrix $T$ mapping world space to local panel space $R_0$ [S1].

**Outputs:**
*   Radiance contribution of the transmitted caustic path [S1].
*   Intersection point $p$ in world space [S1].

**Data Structures:**
*   **Transformation $T$**: Rigid transformation (rotation and translation) from world space to local panel space $R_0$ [S1].
*   **Frame Vectors**: Tangent $e_x$, bitangent $e_y$, and normal $e_z$ at intersection point $p$ [S1].
*   **Points**: $x_0$ (receiver/end point), $x_n$ (source/end point) in world space [S1].

**Steps:**
1.  **World-to-Local Intersection**:
    *   Intersect the ray with the composite object mesh in world space to find intersection point $p$ and frame vectors $\{e_x, e_y, e_z\}$ [S1].
    *   Construct the rigid transformation $T$ using the frame vectors [S1].
    *   Transform the ray from world space to local space $R_0$ using $T$ [S1].
    *   Intersect the transformed ray with the source panel in local space to find intersection point $p'$ [S1].
    *   Transform $p'$ back to world space using $T^{-1}$ to obtain the final intersection point [S1].

2.  **Local Space Caustic Estimation**:
    *   Transform the two end points of the path, $x_0$ and $x_n$, from world space to local panel space using $T$ [S1].
    *   Estimate the caustic contribution in the local panel space [S1].
    *   Since $T$ is rigid, the contribution computed in local space can be used directly in world space [S1].

3.  **Local-to-World Transformation**:
    *   Transform the resulting path connecting the receiver to the source back to world space using $T^{-1}$ [S1].

**Formulas:**
*   Transformation: $p_{local} = T \cdot p_{world}$ [S1].
*   Inverse Transformation: $p_{world} = T^{-1} \cdot p_{local}$ [S1].
*   Note: The specific formula for the "generalized geometric factor" is not provided in the sources, but its regularization is critical for variance reduction [S1].

**Parameters:**
*   **Regularization**: Applied to the generalized geometric factor to reduce outliers. Trade-off: may cause local underestimation of the caustic [S1].

**Edge Cases and Pitfalls:**
*   **High Variance**: Occurs if the generalized geometric factor is not regularized, especially on panels with strong geometric displacement or RIF variations [S1].
*   **Low Convergence**: The solver has low convergence rates for strong geometric displacement or RIF variations, leading to high variance or darker-than-ground-truth caustics [S1].
*   **Outliers**: Implementation may produce outliers. Regularization can partially eliminate them but risks local underestimation [S1].
*   **Cost**: The number of possible connections increases dramatically for panels with finely detailed geometric displacements, making unbiased inverse probability estimation costly [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_caustic(ray_origin, ray_direction, panel, T, x0_world, xn_world):
    # Step 1: World-to-Local Intersection
    # [S1] Intersect ray with composite mesh in world space to find point p and frame {ex, ey, ez}
    # [S1] Construct rigid transformation T from frame vectors
    # [S1] Transform ray to local space R0 using T
    ray_origin_local = T @ ray_origin
    ray_direction_local = T @ ray_direction
    # [S1] Intersect with source panel in local space to find p'
    # [S1] Transform p' back to world space using T^-1
    # [S1] The exact ray-panel intersection routine is not provided in the sources
    p_local_prime = ray_panel_intersection(ray_origin_local, ray_direction_local, panel.source_panel)
    p_final = T.inverse() @ p_local_prime

    # Step 2: Local Space Caustic Estimation
    # [S1] Transform end points x0 and xn from world space to local panel space using T
    x0_local = T @ x0_world
    xn_local = T @ xn_world
    # [S1] Estimate caustic contribution in local panel space
    # [S1] The exact estimator algorithm is not provided in the sources
    contribution_local = compute_caustic_contribution(x0_local, xn_local, panel.local_geometry)

    # Step 3: Local-to-World Transformation
    # [S1] Transform the resulting path connecting receiver to source back to world space using T^-1
    # [S1] Since T is rigid, the contribution computed in local space can be used directly
    return contribution_local
```

## Subtopics

### Panel Modeling
Represents cylinder/crown blown glass, surface deformation, bubbles, and heterogeneous RIF [S1].

### Variance Reduction
Uses regularization of the generalized geometric factor to reduce outliers, trading off potential local underestimation [S1].

### Comparison with Bidirectional Methods
Unlike bidirectional methods like Pediredla [12], this method effectively samples SDS paths [S1].

## Operating characteristics
*   **Time Complexity**: High for complex panels. Rendering time was 20.69 hours for 4M samples per pixel on a 3D assembly of stained glass [S1].
*   **Memory Complexity**: Not given in the sources.
*   **Measured Performance**: On an Nvidia RTX A6000 GPU, 1 minute of rendering time produced a comparison image against Mitsuba3 native path tracing [S1].
*   **Strengths**: Unbiased; handles heterogeneous RIF and surface perturbations; effectively samples SDS paths [S1].
*   **Limitations**: High variance with strong geometric displacement or RIF variations; low convergence rates for complex panels; outliers; costly unbiased inverse probability estimation for detailed displacements [S1].
*   **When to Use**: For unbiased caustic estimation in complex glass assemblies with surface perturbations and RIF where bidirectional methods fail to sample SDS paths [S1].
*   **When Not to Use**: For simple glass panels where standard path tracing is sufficient [S1].

## Background
Originated from research on parabolic sphere tracing of signed distance fields for old glass modelling and rendering [S1]. Implemented as a plugin for the Mitsuba3 rendering engine [S1]. The method addresses the lack of unbiased methods capable of handling both specular interfaces and spatially varying refractive index [S1]. Future work includes generalizing to general sets of SDF, bubbles, and RIF voxel grids [S1].

## Sources
[S1] Parabolic Sphere Tracing of Signed Distance Fields for Old Glass Modelling and Rendering, https://doi.org/10.1109/tvcg.2025.3613853, fetched 2026-11-05
