# Fast Ray-Surface Intersection

Also called: Fast Intersection, Linear Interpolation Approximation for Ray-Surface Intersection, Linear Plane Approximation for Surface Reconstruction, Linear plane intersection

## Overview
Fast Ray-Surface Intersection is a method for approximating the intersection point between a ray and an implicit surface within a single voxel cell, prioritizing computational speed over geometric exactness [S2, S3, unofficial]. It solves the problem of determining the first-hit depth for volume rendering without the high cost of inverting trilinear interpolation [S2, unofficial]. It is distinguished from [Hitpoint Refinement](2712-hitpoint-refinement.md) by its specific application as a primary intersection estimator rather than a post-traversal correction, and from [Bisection Method for Surface Depth Refinement](1033-bisection-method-for-surface-depth-refinement.md) by its fixed single-step or two-step subdivision logic rather than iterative convergence [S2, unofficial].

## How it works
The method operates within a single voxel cell traversed by a ray [S2, S3, unofficial]. It approximates the surface geometry using linear segments or planes derived from the scalar field samples at the cell vertices, avoiding the solution of cubic polynomials required for exact trilinear inversion [S1][S2, S3, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   Ray parameter $t$ at entry ($t_{in}$) and exit ($t_{out}$) of the current voxel cell [S2, S3, unofficial].
    *   Scalar field values $\rho$ at the voxel vertices [S2, S3, unofficial].
    *   Iso-value $\rho_{iso}$ defining the surface [S2, S3, unofficial].
    *   Ray origin $\mathbf{O}$ and direction $\mathbf{D}$ to compute positions $\mathbf{P}(t) = \mathbf{O} + t\mathbf{D}$ [G].
*   **Outputs**:
    *   Intersection parameter $t_{hit}$ if an intersection is detected within $[t_{in}, t_{out}]$ [S2, S3, unofficial].
    *   Boolean flag indicating hit or miss [G].

### Data Structures
*   **Scalar Field**: A 3D grid of values. For a single cell, this requires 8 vertex values $\rho_{ijk}$ where $i,j,k \in \{0,1\}$ [S2, S3, unofficial].
*   **Ray State**: Current $t$ parameter [G].

### Steps
1.  **Evaluate Scalar Field at Cell Boundaries**: Determine the scalar field values at the ray's entry point $t_{in}$ and exit point $t_{out}$ within the current cell [S2, S3, unofficial]. Calculate $\rho_{in} = \rho(\mathbf{P}(t_{in}))$ and $\rho_{out} = \rho(\mathbf{P}(t_{out}))$ using trilinear interpolation of the 8 cell vertices [S2, S3, unofficial]. (Note: The Linear Plane Approximation variant instead interpolates surface heights at the positions where the projected ray intersects the cell faces using parameters from the run-based traversal technique [S1]).
2.  **Check for Intersection Sign Change**: Determine if the ray crosses the iso-surface within the cell [S2, S3, unofficial]. Compute the signed distances $d_{in} = \rho_{in} - \rho_{iso}$ and $d_{out} = \rho_{out} - \rho_{iso}$ [S3, unofficial]. An intersection exists if the signs differ: $\text{sign}(d_{in}) \neq \text{sign}(d_{out})$ [S1][S3, unofficial]. In the bisection variant, the cell path is first divided into two equal parts, and density values are calculated at the endpoints of each part to locate the intersecting sub-segment [S2, unofficial].
3.  **Compute Intersection Point**: If a sign change is detected, approximate the intersection parameter $t_{hit}$ [S2, S3, unofficial]. For standard linear interpolation, interpolate linearly between $t_{in}$ and $t_{out}$ based on the scalar values:
    $$ t_{hit} = t_{in} + \frac{\rho_{iso} - \rho_{in}}{\rho_{out} - \rho_{in}} (t_{out} - t_{in}) $$
    This assumes a linear variation of the scalar field along the ray segment [S3, unofficial]. For the Linear Plane Approximation variant, the intersection is found by interpolating using the connecting lines of the two surface heights and the two ray heights [S1].
4.  **Render**: Calculate the color value at $\mathbf{P}(t_{hit})$ and assign it to the pixel [S2, unofficial]. If no intersection exists for a part, continue voxel traversal [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_ray_surface_intersection(ray_origin, ray_direction, t_in, t_out, voxel_vertices, rho_iso):
    """
    Approximates ray-surface intersection within a voxel using linear interpolation.
    
    Args:
        ray_origin: (x, y, z)
        ray_direction: (dx, dy, dz)
        t_in: float, entry parameter
        t_out: float, exit parameter
        voxel_vertices: list of 8 floats, scalar values at cell corners [000, 100, 010, 110, 001, 101, 011, 111]
        rho_iso: float, iso-surface value
        
    Returns:
        t_hit: float, intersection parameter, or None if no hit
    """
    # 1. Compute ray positions at boundaries
    p_in = ray_origin + t_in * ray_direction
    p_out = ray_origin + t_out * ray_direction
    
    # 2. Interpolate scalar field at boundaries using trilinear interpolation
    # Assumes voxel bounds are [0,1]^3 for simplicity; normalize if needed [G]
    rho_in = trilinear_interpolate(p_in, voxel_vertices)
    rho_out = trilinear_interpolate(p_out, voxel_vertices)
    
    # 3. Check for sign change relative to iso-value
    dist_in = rho_in - rho_iso
    dist_out = rho_out - rho_iso
    
    # If signs are the same, no intersection in this segment
    if dist_in * dist_out > 0:
        return None
        
    # Handle edge case where one point is exactly on the surface
    if dist_in == 0:
        return t_in
    if dist_out == 0:
        return t_out
        
    # 4. Linear interpolation to find t_hit
    # Formula: t_hit = t_in + (rho_iso - rho_in) / (rho_out - rho_in) * (t_out - t_in)
    if abs(rho_out - rho_in) < 1e-9:
        # Avoid division by zero if scalar field is constant
        return None
        
    t_hit = t_in + (rho_iso - rho_in) / (rho_out - rho_in) * (t_out - t_in)
    
    # 5. Validate t_hit is within bounds
    if t_in <= t_hit <= t_out:
        return t_hit
    else:
        return None

def trilinear_interpolate(point, vertices):
    """
    Performs trilinear interpolation on 8 voxel vertices.
    Assumes vertices are ordered [000, 100, 010, 110, 001, 101, 011, 111]
    where bit i corresponds to axis i, and point is normalized to [0,1]^3.
    """
    fx, fy, fz = point
    
    v000, v100, v010, v110, v001, v101, v011, v111 = vertices
    
    # Interpolate along x
    v00 = v000 * (1 - fx) + v100 * fx
    v10 = v010 * (1 - fx) + v110 * fx
    v01 = v001 * (1 - fx) + v101 * fx
    v11 = v011 * (1 - fx) + v111 * fx
    
    # Interpolate along y
    v0 = v00 * (1 - fy) + v10 * fy
    v1 = v01 * (1 - fy) + v11 * fy
    
    # Interpolate along z
    return v0 * (1 - fz) + v1 * fz
```

### Parameters and Edge Cases
*   **Iso-value**: The threshold $\rho_{iso}$ defining the surface [S2, S3, unofficial].
*   **Precision**: Linear interpolation assumes the scalar field varies linearly along the ray, which is an approximation since the true field varies trilinearly [S2, S3, unofficial].
*   **Degenerate Input**: If $\rho_{in} \approx \rho_{out}$, the denominator in the interpolation formula approaches zero; the method returns no hit [S3, unofficial].
*   **Blocky Artifacts**: The simplistic midpoint variant sets $t_{hit} = (t_{in} + t_{out})/2$ regardless of values, leading to voxel-sized blocky artifacts [S3, unofficial].

## Subtopics

### Simple Midpoint Algorithm
A simplistic approximate intersection method that assumes an intersection for every voxel where the iso-value is within the range of data values at the vertices [S3, unofficial]. It sets the intersection point to the midpoint between the ray's entry point ($t_{in}$) and exit point ($t_{out}$) [S3, unofficial]. This method is fast but leads to blocky artifacts of the size of voxels, so it is typically used only as a reference for performance comparisons [S3, unofficial].

### Linear Plane Approximation
A surface reconstruction method that constructs a plane from three of the four height samples in a cell to determine ray intersection points [S1]. It offers higher quality than nearest neighbor by interpolating surface heights at the positions where the projected ray intersects the cell faces using parameters from the run-based traversal technique [S1]. It decides on intersection based on the algebraic signs of the distances of the ray and surface; if signs differ, the intersection point is linearly interpolated using the connecting lines of the two surface heights and the two ray heights [S1].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per cell intersection check [S2, S3, unofficial]. It avoids the iterative root-finding or polynomial inversion required by exact methods [S2, unofficial].
*   **Memory Complexity**: $O(1)$ auxiliary memory per cell [G].
*   **Measured Performance**: The fast intersection method is significantly faster than exact intersection which inverts trilinear interpolation [S2, unofficial]. In benchmarks, the visual differences between fast and exact intersection are present in some pixels but are not visible in the final visualization results, making the speed trade-off favorable [S2, unofficial].
*   **Strengths**: High speed, simple implementation, sufficient accuracy for many visualization tasks [S2, unofficial].
*   **Limitations**: Lower geometric accuracy compared to exact methods; potential for small errors if the surface curvature is high within the cell [S2, unofficial]. The Simple Midpoint variant produces visible blocky artifacts [S3, unofficial].

## Background
The method originates from early volume rendering research focusing on accelerating ray casting [S2, S3, unofficial]. The "Fast Intersection" approach is described in the context of Cell-Based First-Hit Ray Casting, contrasting with exact methods introduced by Lin et al. and Parker et al. that invert trilinear interpolation [S2, unofficial]. The Linear Plane Approximation is detailed in work on accelerating ray tracing of height fields, comparing it to nearest neighbor and polygon splitting methods [S1]. The Simple Midpoint Algorithm is cited as a baseline for performance comparison in studies of fast and accurate ray-voxel intersection techniques [S3, unofficial].

## Sources
[S1] Accelerating the ray tracing of height fields, https://doi.org/10.1145/988834.988878, fetched 2026-10-30
[S2] (PDF) Cell-Based First-Hit Ray Casting - ResearchGate, https://www.researchgate.net/publication/2521319_Cell-Based_First-Hit_Ray_Casting, fetched 2026-10-27 (unofficial)
[S3] PDF Fast and Accurate Ray-Voxel Intersection Techniques for Iso-Surface Ray ..., https://www.sci.utah.edu/~wald/Publications/2004/iso/IsoIsec_VMV2004.pdf, fetched 2026-10-29 (unofficial)
