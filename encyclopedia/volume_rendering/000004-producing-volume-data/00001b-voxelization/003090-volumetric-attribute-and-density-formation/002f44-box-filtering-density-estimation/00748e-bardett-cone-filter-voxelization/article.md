# Bardett Cone Filter Voxelization

Also called: Cone filter voxelization, Filtered voxelization with Bardett cone filter

## Overview
Bardett Cone Filter Voxelization is a volume sampling technique that uses a cone-shaped filter to approximate object details during the voxelization of parametric surfaces [S1]. While it yields better results for small details and sharper edges than the oriented box filter, it is generally not preferred for general objects because it introduces a nonlinear density profile [S1]. This nonlinearity causes errors in surface normal estimation, leading to more serious artifacts than slightly smoother edges [S1].

## How it works
**Inputs:** Parametric surface definition; sampling points on the surface [S1].
**Outputs:** Voxel grid with density values [S1].

**Data Structures:**
*   **Voxel Grid:** 3D array of floating-point density values [G].
*   **Sampling Points:** Set of 3D coordinates $(x, y, z)$ on the surface [S1].

**Parameters:**
*   **Filter Radius ($r$):** The support radius of the cone filter. The sources do not specify an optimal radius for the cone filter alone, but note that a radius of 0.8 is used for thin objects [S1].

**Steps:**
1.  **Surface Sampling:** Uniformly sample the parametric surface using an adaptive technique to ensure sufficient density [S1].
2.  **Filter Application:** For each sample point, apply the Bardett cone filter oriented according to the local surface normal [S1].
3.  **Contribution Aggregation:** Instead of summing contributions within the filter domain, take only the minimum contribution of all samples into account [S1].
4.  **Voxel Update:** Write the computed minimum contribution to the voxel grid [S1]. This step fulfills the condition of linearity in the surface transition area [S1].

**Formulas:**
$$ V_{\text{voxel}} = \min_{i \in \mathcal{S}} C_i $$
where $\mathcal{S}$ is the set of samples within the filter domain and $C_i$ is the contribution of sample $i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bardett_cone_voxelize(surface, grid, radius):
    for point in surface.sample_adaptive():
        normal = surface.compute_normal(point) # [G]
        min_contribution = float('inf')
        for sample in surface:
            if is_in_cone_domain(sample, point, normal, radius): # Not given in the sources.
                contribution = compute_cone_weight(sample, point, normal, radius) # Not given in the sources.
                if contribution < min_contribution:
                    min_contribution = contribution
        grid.set_value(point, min_contribution)
```

**Edge Cases and Pitfalls:**
*   **Nonlinear Density Profile:** The cone filter introduces a nonlinear density profile, which causes error in surface normal estimation [S1].
*   **Artifacts:** This normal estimation error leads to more serious artifacts than slightly smoother edges [S1].
*   **Thin Objects:** For thin objects like curves, normal precision estimation is less critical, allowing the use of smaller support filters (radius 0.8) [S1].

## Subtopics

### Oriented Box Filter Voxelization
The voxelization method of choice for objects where details can be approximated by a sphere of radius not smaller than 2 voxel units [S1]. It uses forward and backward differences to compute the surface gradient, fitting the maximum of both into account [S1]. The optimal filter radius is 1.8 for general objects and 0.8 for thin objects like curves [S1]. Using the maximum of forward and backward differences deteriorates performance for thick transient regions [S1]. For a sphere with radius 15, using an oriented box filter with radius 0.8 and adaptive normal estimation, the surface position error is below 0.1 voxel unit and the surface normal is estimated with error lower than 10 degrees [S1].

## Operating characteristics
*   **Strengths:** Provides better results for small details and sharper edges compared to box filters [S1].
*   **Limitations:** Introduces nonlinear density profiles, leading to significant errors in surface normal estimation and more serious artifacts than slightly smoother edges [S1].
*   **When to use:** Objects with sharp details where edge sharpness is prioritized over normal accuracy, or thin objects like curves where normal precision is less critical [S1].
*   **When not to use:** General objects where accurate surface normal estimation is required, as the oriented box filter is preferred in those cases [S1].

## Background
The technique is described in the context of voxelization of parametric surfaces, where distance to the surface is estimated [S1]. The method was proposed to fulfill the condition of linearity in the surface transition area [S1]. It is part of a broader work on voxelization of volumetric data by ray tracing [S1].

## Sources
[S1] Object voxelization by filtering, https://doi.org/10.1145/288126.288178, fetched 2026-11-03
