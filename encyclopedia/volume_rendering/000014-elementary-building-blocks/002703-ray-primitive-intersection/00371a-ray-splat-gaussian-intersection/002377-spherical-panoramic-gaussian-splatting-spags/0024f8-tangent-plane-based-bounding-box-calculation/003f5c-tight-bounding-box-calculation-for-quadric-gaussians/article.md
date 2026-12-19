# Tight Bounding Box Calculation for Quadric Gaussians

Also called: QGS Bounding Box, Quadric Gaussian Bounding Box

## Overview
This method computes a tight 2D axis-aligned bounding box (AABB) for quadratic Gaussian primitives (QGS) by using tangent planes, avoiding the loose approximation of projecting 3D bounding box vertices [S1]. Unlike standard 3D/2D Gaussian Splatting where primitives are convex and simple projection suffices, QGS primitives can be concave and defined by non-Euclidean geodesic distances, making analytical enclosure difficult [S1]. This method builds on [Tangent Plane-Based Bounding Box Calculation](3425-tangent-plane-based-bounding-box-calculation.md) by specifically addressing the quadratic nature of the primitives to provide a tighter culling volume [S1].

## How it works
**Inputs:** Quadratic Gaussian primitive parameters, including the coefficient $a$ (related to curvature) and the variance $\sigma_0(\theta_0)$ at specific directions [S1]. Directions for the major and minor axes: $\theta = 0$ and $\theta = \pi/2$ [S1].

**Outputs:** A 2D axis-aligned bounding box defined by extents $x_1$ and $x_2$ along the principal axes [S1]. Implicitly, a 3D truncated pyramid with top dimensions $\rho_1 \times \rho_2$ and bottom dimensions $x_1 \times x_2$ [S1].

**Data Structures:** The method operates on scalar values derived from the primitive's geometric parameters [S1].

**Numbered Steps:**
1. **Approximate the Geodesic Function:** The geodesic function $l(a, \rho)$ lacks an elementary inverse, making direct calculation of equipotential lines difficult [S1]. It is approximated by a quadratic polynomial function $\hat{l}(a, \rho)$ [S1]:
   $$\hat{l}(a, \rho) = \frac{4|a|\rho^2 + 6\rho}{7}$$
2. **Solve for Horizontal Distance ($\rho$):** For a given direction $\theta_0$ and corresponding variance $\sigma_0(\theta_0)$, solve for the horizontal distance $\rho$ from the primitive's vertex [S1]. Set $\hat{l}(a, \rho) - \sigma_0 = 0$ and solve the quadratic equation [S1]:
   $$\rho_{0,1} = \frac{-6 \pm \sqrt{36 + 112|a|\sigma_0}}{8|a|}$$
   Since the function passes through the origin, take the positive root to represent the physical distance [S1].
3. **Compute Axis Extents ($\rho_1, \rho_2$):** Calculate $\rho$ for the major axis ($\theta = 0$) and minor axis ($\theta = \pi/2$) using their respective variances $\sigma_0(0)$ and $\sigma_0(\pi/2)$ [S1]. Let these results be $\rho_1$ and $\rho_2$.
4. **Define Points on the Quadric Surface:** Construct four points on the quadric surface based on the computed axes [S1]:
   $$(\pm\rho_1, 0, \rho_1^2) \quad \text{and} \quad (0, \pm\rho_2, \rho_2^2)$$
5. **Compute Tangent Plane Intersections ($x_1, x_2$):** Calculate the slopes $s_1$ and $s_2$ of the tangent planes at the points $(\pm\rho_1, 0, \rho_1^2)$ and $(0, \pm\rho_2, \rho_2^2)$ respectively [S1]. The intersection of these tangent planes with the plane $z=0$ yields the bounding box extents $x_1$ and $x_2$ [S1]:
   $$x_1 = \pm \frac{\rho_1 s_1 - \rho_1^2}{s_1}, \quad x_2 = \pm \frac{\rho_2 s_2 - \rho_2^2}{s_2}$$

**Formulas & Symbol Definitions:**
* $a$: Curvature coefficient of the QGS primitive [S1].
* $\rho$: Horizontal distance from the primitive's vertex [S1].
* $\sigma_0(\theta_0)$: Variance of the Gaussian distribution at direction $\theta_0$ [S1].
* $\theta_0$: Direction angle, specifically $0$ (major axis) or $\pi/2$ (minor axis) [S1].
* $s_1, s_2$: Radial slopes of the tangent planes at the boundary points [S1]. For the parabolic surface $z=\rho^2$ implied by the point coordinates, $s = 2\rho$ [G].
* $x_1, x_2$: Intersection coordinates on the $z=0$ plane defining the bounding box extents [S1].

**Parameters:** Typical values for $a$ and $\sigma_0$ are Not given in the sources.

**Edge Cases and Pitfalls:**
* **Concave Cases:** QGS includes concave primitives, which standard convex bounding box methods fail to handle tightly [S1].
* **Geodesic Inverse:** The geodesic function lacks an elementary inverse, necessitating the polynomial approximation used here [S1].
* **Equipotential Enclosure:** In non-Euclidean space, equipotential lines may not fully enclose the primitive, requiring the extra boundary calculation provided by the tangent plane method [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_qgs_bounding_box(a, sigma_major, sigma_minor):
    """
    Computes the tight bounding box extents for a Quadratic Gaussian Primitive.
    
    Args:
        a (float): Curvature coefficient of the QGS.
        sigma_major (float): Variance at the major axis direction (theta = 0).
        sigma_minor (float): Variance at the minor axis direction (theta = pi/2).
        
    Returns:
        tuple: (x1_extent, x2_extent) representing the half-widths of the AABB.
    """
    abs_a = abs(a)
    
    # Step 1 & 2: Solve for rho using the positive root of the quadratic approximation
    # Equation: (4|a|r^2 + 6r)/7 = sigma  =>  4|a|r^2 + 6r - 7sigma = 0
    # Root: (-6 + sqrt(36 + 112|a|sigma)) / (8|a|)
    rho1 = (-6 + math.sqrt(36 + 112 * abs_a * sigma_major)) / (8 * abs_a)
    rho2 = (-6 + math.sqrt(36 + 112 * abs_a * sigma_minor)) / (8 * abs_a)
    
    # Step 4 & 5: Compute tangent plane intersections
    # Points are (rho1, 0, rho1^2) and (0, rho2, rho2^2).
    # For the surface z = rho^2, the radial slope at rho is s = 2*rho.
    s1 = 2 * rho1
    s2 = 2 * rho2
    
    # Guard against division by zero if rho is 0
    x1 = (rho1 * s1 - rho1**2) / s1 if s1 != 0 else 0.0
    x2 = (rho2 * s2 - rho2**2) / s2 if s2 != 0 else 0.0
    
    return abs(x1), abs(x2)
```

## Subtopics

### [Tight AABB Computation for SH Glyphs](24387-tight-aabb-computation-for-sh-glyphs.md)
Computes nearly exact Axis-Aligned Bounding Boxes (AABBs) for SH glyphs by finding tangent points where the normal vector components vanish, using Newton's method initialized by spherical Fibonacci points. Unlike this method which handles quadratic primitives, this method addresses the non-polynomial nature of SH glyphs.

## Operating characteristics
* **Time Complexity:** The method involves constant-time arithmetic operations (square roots, divisions) per primitive [S1].
* **Memory Complexity:** Minimal additional memory, requiring only a few scalar variables per primitive for the calculation [S1].
* **Performance:** On the Mip-NeRF360 dataset, using this tight bounding box (QGS w/ TB) reduced storage to 641MB and increased FPS to 14.15, compared to 688MB and 7.92 FPS for QGS without the tight bounding box optimization [S1]. On the TNT dataset, it reduced storage to 263MB and increased FPS to 25.36, compared to 274MB and 13.27 FPS [S1].
* **Strengths:** Provides a much tighter culling volume than projecting 3D vertices, improving rendering efficiency by reducing overdraw and rasterization cost [S1].
* **Limitations:** Relies on the accuracy of the quadratic approximation of the geodesic function [S1].

## Background
This method was introduced in the context of Quadratic Gaussian Splatting (QGS), a technique for high-quality surface reconstruction using second-order geometric primitives [S1]. Standard Gaussian Splatting (3DGS/2DGS) uses convex primitives, but QGS allows for concave shapes to better represent complex surfaces [S1]. The tight bounding box calculation was developed to address the inefficiency of loose bounding boxes when dealing with these more complex quadratic primitives [S1].

## Sources
[S1] Quadratic Gaussian Splatting: High Quality Surface Reconstruction with Second-Order Geometric Primitives, https://doi.org/10.1109/ICCV51701.2025.02624, fetched 2026-10-30
