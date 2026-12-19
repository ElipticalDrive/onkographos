# Transmitted Caustic Estimation via Local Space Path Tracing

Also called: Caustic Estimator, Two-Point Tracing for Caustics

## Overview
This method provides an unbiased estimator for transmitted caustics through glass panels characterized by surface perturbations, bubbles, and heterogeneous refractive index (RIF) [S1]. It solves the problem of efficiently sampling Specular-Diffuse-Specular (SDS) light paths in complex, non-planar glass geometries where standard bidirectional path tracing struggles [S1]. Unlike bidirectional methods, this approach operates by transforming path endpoints into a local panel space to estimate caustics, then transforming the result back to world space [S1].

## How it works
The method estimates the contribution of light paths passing through a composite glass object by leveraging a rigid transformation between world space and a local panel space [S1].

**Inputs:**
*   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ in world space [S1].
*   Composite object definition including mesh geometry, surface perturbations, bubbles, and RIF distribution [S1].
*   Transformation matrix $\mathbf{T}$ mapping world space to local panel space [S1].

**Outputs:**
*   Radiance contribution $L$ from the transmitted caustic path [S1].

**Data Structures:**
*   **Transformation $\mathbf{T}$:** A rigid transformation matrix (rotation and translation) that aligns the local panel frame $\mathcal{R}_0$ with the world frame [S1].
*   **Local Space Path:** Defined by endpoints $\mathbf{x}_0$ (receiver/source) and $\mathbf{x}_n$ (source/receiver) in the local panel space [S1].

**Steps:**
1.  **World-to-Local Intersection:** Intersect the composite object's mesh to find the intersection point $\mathbf{p}$ and the face tangent, bitangent, and normal vectors $\{\mathbf{e}_x, \mathbf{e}_y, \mathbf{e}_z\}$ [S1]. Construct the rigid transformation $\mathbf{T}$ and transform the ray from world space to the local frame $\mathcal{R}_0$ using $\mathbf{T}$ [S1].
2.  **Local Space Intersection:** Intersect the source panel in its local space using the transformed ray to determine the resulting intersection point $\mathbf{p}'$ in local space [S1].
3.  **Caustic Estimation in Local Space:** Transform the two end points $\mathbf{x}_0$ and $\mathbf{x}_n$ of the path to the local panel space using $\mathbf{T}$ [S1]. Estimate the caustic contribution in this local space by evaluating the generalized geometric factor [S1].
4.  **Local-to-World Transformation:** Transform the resulting path connecting the receiver to the source back to world space using $\mathbf{T}^{-1}$ [S1].
5.  **Contribution Calculation:** Since $\mathbf{T}$ is rigid, the contribution of the sampled path computed in local space can be used directly in the world space radiance accumulation [S1].

**Formulas:**
The transmittance and geometric factors are evaluated in the local space [S1]. The generalized geometric factor $G$ must be regularized to prevent high variance [S1]. The exact formula for the generalized geometric factor is not provided in the sources, but its regularization is critical [S1].

**Parameters:**
*   **Samples per pixel:** 4,000,000 (4M) for high-quality reference renders [S1].
*   **Hardware:** Nvidia RTX A6000 GPU [S1].

**Pitfalls and Edge Cases:**
*   **High Variance:** High variance occurs if the generalized geometric factor is not regularized, particularly on panels with strong geometric displacement or RIF variations [S1].
*   **Convergence Issues:** The solver has low convergence rates for strong geometric displacement or RIF variations, leading to high variance or darker-than-ground-truth caustics [S1].
*   **Outliers:** The implementation may produce outliers that can be partially eliminated by regularizing the generalized geometric factor, though this may cause local underestimation of the caustic [S1].
*   **Complexity:** The number of possible connections increases dramatically for panels with finely detailed geometric displacements, making unbiased inverse probability estimation costly [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_caustic_local_space(ray_o, ray_d, mesh, T, T_inv, x0_world, xn_world):
    # Step 1: Intersect mesh in world space to get intersection point and basis vectors
    p, ex, ey, ez = intersect_mesh(ray_o, ray_d, mesh)
    # Construct rigid transformation T from basis vectors {ex, ey, ez}
    T = construct_rigid_transform(ex, ey, ez)
    # Transform ray from world space to local frame R0
    ray_o_local = T @ ray_o
    ray_d_local = T @ ray_d
    # Step 2: Intersect source panel in local space
    p_local = intersect_panel_local(ray_o_local, ray_d_local, mesh)
    # Step 3: Transform path endpoints to local space using T
    x0_local = T @ x0_world
    xn_local = T @ xn_world
    # Estimate caustic in local space
    # Note: Exact geometric factor formula not provided in sources [S1]
    geo_factor = compute_generalized_geometric_factor(x0_local, xn_local, mesh)
    # Regularize to prevent outliers and high variance [S1]
    geo_factor = regularize_geometric_factor(geo_factor)
    radiance_local = evaluate_path_contribution(x0_local, xn_local, geo_factor)
    # Step 4: Transform resulting path back to world space using T_inv
    x0_world_out = T_inv @ x0_local
    xn_world_out = T_inv @ xn_local
    # Step 5: Contribution used directly since T is rigid
    return radiance_local

def intersect_mesh(ray_o, ray_d, mesh):
    # Standard ray-mesh intersection returning point and tangent/bitangent/normal
    pass # Implementation details not provided in sources [S1]

def construct_rigid_transform(ex, ey, ez):
    # Construct 4x4 rigid transformation matrix from basis vectors
    pass # Standard linear algebra operation [G]

def intersect_panel_local(ray_o_local, ray_d_local, mesh):
    # Intersect ray with panel geometry in local space
    pass # Implementation details not provided in sources [S1]

def compute_generalized_geometric_factor(x0_local, xn_local, mesh):
    # Compute geometric term for caustic estimation
    pass # Exact formula not provided in sources [S1]

def regularize_geometric_factor(geo_factor):
    # Apply regularization to reduce outliers
    pass # Implementation details not provided in sources [S1]

def evaluate_path_contribution(x0_local, xn_local, geo_factor):
    # Evaluate radiance contribution from the path
    pass # Implementation details not provided in sources [S1]
```

## Operating characteristics
*   **Time Complexity:** Rendering time is significant for complex assemblies [S1].
*   **Performance:** In a 1-minute equal-time comparison, this method produced results comparable to Mitsuba3's native path tracer for caustic estimation, but with the advantage of handling heterogeneous RIF and surface perturbations [S1].
*   **Strengths:** The method effectively samples Specular-Diffuse-Specular (SDS) paths often encountered in caustics, which bidirectional path tracers struggle with [S1]. It also handles complex geometries including surface deformation, bubbles, and heterogeneous RIF [S1].
*   **Limitations:** The method exhibits high variance and low convergence rates for strong geometric displacement or RIF variations [S1]. It is susceptible to outliers requiring regularization [S1]. Computational cost increases dramatically with finely detailed geometric displacements due to the increase in possible connections [S1].
*   **When to use:** The method should be used when rendering transmitted caustics through complex, non-planar glass objects with heterogeneous properties where standard path tracing fails to capture SDS paths efficiently [S1].
*   **When not to use:** The method should not be used for simple planar glass or when high performance is required at the cost of potential variance or outliers [S1].

## Background
The method is implemented as a plugin for the Mitsuba3 rendering engine [S1]. It addresses the lack of unbiased methods capable of handling both specular interfaces and spatially varying refractive index in caustic estimation [S1]. It contrasts with bidirectional path tracers like Pediredla [12], which cannot effectively sample SDS paths [S1]. Future work may generalize the method to general sets of SDF, bubbles, and RIF voxel grids [S1].

## Sources
[S1] Parabolic Sphere Tracing of Signed Distance Fields for Old Glass Modelling and Rendering, https://doi.org/10.1109/tvcg.2025.3613853, fetched 2026-11-05
