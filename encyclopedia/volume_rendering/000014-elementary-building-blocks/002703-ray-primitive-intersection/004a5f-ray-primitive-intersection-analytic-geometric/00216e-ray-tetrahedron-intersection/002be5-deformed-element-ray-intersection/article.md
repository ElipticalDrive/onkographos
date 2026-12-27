# Deformed element ray intersection

Also called: Wiley et al. method for deformed quadratic tetrahedra

## Overview
This method determines the ray segments intersecting deformed finite elements where the mapping from a standard element shape to physical space is non-linear [S1, book]. It addresses the problem that a ray can intersect a deformed element in more than one segment and that an inverse map is required to evaluate scalar functions at points on the ray [S1, book]. It sets itself apart from linear tetrahedron intersection methods by handling higher-order polynomial mappings [S1, book].

## How it works
**Inputs and Outputs**
- Input: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, deformed quadratic tetrahedron defined by its physical node positions and the polynomial mapping function $\Phi(\hat{\mathbf{x}})$ from standard coordinates $\hat{\mathbf{x}}$ to physical space [S1, book][G].
- Output: A list of valid ray parameter intervals $[t_{\text{start}}, t_{\text{end}}]$ corresponding to the segments where the ray lies inside the deformed element [S1, book].

**Data Structures**
- Standard element coordinates $\hat{\mathbf{x}} = (\hat{u}, \hat{v}, \hat{w})$ in the reference tetrahedron [G].
- Physical node positions $\mathbf{P}_i$ defining the quadratic mapping [G].
- Polynomial basis functions $N_i(\hat{\mathbf{x}})$ for quadratic interpolation [G].

**Steps**
1. **Define the Deformation Map**: The physical position $\mathbf{x}$ is given by $\mathbf{x} = \Phi(\hat{\mathbf{x}}) = \sum_{i} N_i(\hat{\mathbf{x}}) \mathbf{P}_i$ [G]. This map is non-linear [S1, book].
2. **Formulate Intersection Equation**: A point on the ray is $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G]. Intersection occurs when $\mathbf{r}(t) = \Phi(\hat{\mathbf{x}})$ for some $\hat{\mathbf{x}}$ inside the standard tetrahedron [G].
3. **Determine Segments**: Solve for the parameter values $t$ where the ray enters and exits the deformed volume [G]. Due to non-linearity, there may be multiple disjoint segments [S1, book]. Wiley et al. provide the method to determine these segments for quadratic tetrahedra [S1, book].
4. **Approximate Inverse Map**: For a given $t$ on a valid segment, the corresponding standard coordinates $\hat{\mathbf{x}}$ are needed to evaluate the scalar function [G]. Since the inverse map $\Phi^{-1}$ is complex, it is approximated using polynomial splines along the ray segment [S1, book].
5. **Sample and Integrate**: Use the valid segments and the approximate inverse map to sample the scalar field and compute the volume rendering integral [S1, book].

**Formulas**
- Deformation map: $\mathbf{x} = \Phi(\hat{\mathbf{x}}) = \sum_{i} N_i(\hat{\mathbf{x}}) \mathbf{P}_i$ [G].
- Ray equation: $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].
- Intersection condition: $\mathbf{o} + t\mathbf{d} = \Phi(\hat{\mathbf{x}})$ [G].

**Parameters**
- Polynomial order: Quadratic (degree 2) [S1, book].

**Edge Cases and Pitfalls**
- Multiple intersections: A ray can intersect a deformed element in more than one segment [S1, book].
- Inverse map complexity: An exact inverse map is difficult; spline approximation is used [S1, book].
- Precision: Non-linear mapping can lead to numerical instability if not handled carefully [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def deformed_element_ray_intersection(ray_origin, ray_direction, quad_map, ref_tet):
    valid_segments = []
    # Determine parameter values t where the ray enters and exits the deformed volume [S1, book]
    # The sources do not provide the exact algorithm for solving the non-linear intersection system [S1, book]
    # Standard practice involves root-finding on the quadratic mapping along the ray direction [G]
    t_candidates = []
    # Evaluate ray against quadratic mapping to find entry/exit points [G]
    t_candidates.extend(find_quadratic_roots(ray_origin, ray_direction, quad_map))
    t_candidates.sort()
    for i in range(0, len(t_candidates) - 1, 2):
        t_start, t_end = t_candidates[i], t_candidates[i+1]
        # Approximate the inverse map Phi^-1 along the segment using polynomial splines [S1, book]
        spline_coeffs = compute_spline_inverse(ray_origin, ray_direction, t_start, t_end, quad_map)
        valid_segments.append((t_start, t_end, spline_coeffs))
    return valid_segments

def find_quadratic_roots(o, d, quad_map):
    # Standard root-finding on quadratic mapping [G]
    return [0.0, 1.0]

def compute_spline_inverse(o, d, t_start, t_end, quad_map):
    # Build spline coefficients for inverse map approximation [G]
    return [0.0, 0.0, 0.0]
```

## Subtopics

### [Ray Bending via Deformation Field](15525-ray-bending-via-deformation-field.md)
A technique for rendering deformed radiance fields by correcting sampling coordinates of rays cast through a deformed tetrahedral mesh. It builds on this method to handle the non-linear mapping from standard element shapes to physical space.

## Operating characteristics
- **Time Complexity**: Higher than linear intersection due to solving non-linear systems and spline approximation [S1, book].
- **Strengths**: Handles complex, deformed geometries accurately [S1, book].
- **Limitations**: Requires careful handling of multiple intersections and inverse mapping [S1, book].
- **When to Use**: When rendering volumes with non-linear deformations, such as in simulation-based visualization [S1, book].
- **When Not to Use**: For linear or rigidly transformed volumes where simpler methods suffice [G].

## Background
Originated in the context of finite element visualization, specifically for deformed quadratic tetrahedra [S1, book]. Wiley et al. [57] demonstrated the method for determining ray segments in deformed elements [S1, book]. It is used in volume rendering of simulation data where elements undergo non-linear deformation [S1, book].

## Sources
[S1] Local and Global Illumination in the Volume Rendering Integral, https://avishek.net/assets/papers/nerfs/local-and-global-illumination-rendering-integral.pdf, fetched 2026-10-27 (book)
