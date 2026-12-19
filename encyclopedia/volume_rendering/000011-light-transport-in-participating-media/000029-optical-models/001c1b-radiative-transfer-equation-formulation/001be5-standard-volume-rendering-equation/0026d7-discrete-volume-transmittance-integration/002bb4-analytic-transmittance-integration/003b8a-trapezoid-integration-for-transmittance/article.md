# Trapezoid Integration for Transmittance

Also called: Linear Segment Integration

## Overview
Trapezoid Integration for Transmittance computes the transmittance integral over a linear segment within a participating medium by modeling the optical depth in a skewed coordinate system where the domain exhibits a linear slope [S1]. It solves the problem of accurately integrating radiance along a ray segment that intersects a box or facet, accounting for varying distances to the boundary and occlusion by surfaces [S1]. It is distinguished from its parent [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) by its specific handling of the geometric slope $c$ arising from the intersection of the camera ray and the medium boundary, and from its sibling [Trapezoid-based Radiance Integration in Box Coordinates](9001-trapezoid-based-radiance-integration-in-box-coordinates.md) by its focus on the transmittance component and the specific closed-form solution for the integral $\mathcal{I}_{\text{trapezoid}}$ [S1].

## How it works
**Inputs:**
*   Camera ray start distance $t_{C,S}$ and end distance $t_{C,E}$ along the ray [S1].
*   Exit distance at start $d_{E,S}$ and exit distance at end $d_{E,E}$ in the skewed coordinate system (distance to the box/facet boundary) [S1].
*   Extinction coefficient $\sigma_t$ [S1].
*   Surface occlusion distance $t_S$ (distance to the nearest opaque surface along the camera ray) [S1].
*   Numerical epsilon $\epsilon$ for degenerate case detection [S1].

**Outputs:**
*   Transmittance integral value $\mathcal{I}_{\text{trapezoid}}$ [S1].
*   Precomputed exponential terms $E_I$ and $E_u$ for optimization [S1].

**Data Structures:**
No complex data structures are required; the method operates on scalar values derived from ray-box intersection tests [S1].

**Steps:**

1.  **Calculate Slope $c$:**
    Compute the slope of the domain in the skewed coordinate system:
    $$ c = 1 + \frac{d_{E,E} - d_{E,S}}{t_{C,E} - t_{C,S}} $$
    [S1]

2.  **Clamp End Distance:**
    Determine the effective end distance $t_{C,B}$ by clamping the ray end distance $t_{C,E}$ against the surface occlusion distance $t_S$ and the ray start distance $t_{C,S}$:
    $$ t_{C,B} = \text{clamp}(t_S, t_{C,S}, t_{C,E}) $$
    [S1]

3.  **Check for Degenerate Cases:**
    If the slope $c$ approaches zero or the segment size $(t_{C,E} - t_{C,S})$ is less than $\epsilon$, use the linear approximation to avoid numerical instability:
    $$ T = (t_{C,B} - t_{C,S}) E_I $$
    [S1]
    Otherwise, proceed to the trapezoid integration formula [S1].

4.  **Compute Trapezoid Integral:**
    Calculate the integral $\mathcal{I}_{\text{trapezoid}}$ using the closed-form solution:
    $$ \mathcal{I}_{\text{trapezoid}} = e^{-(t_{C,S} + d_{E,S})\sigma_t} \left( 1 - e^{-\sigma_t (t_{C,B} - t_{C,S})^c} \right) $$
    [S1]
    
    This is optimized by defining:
    $$ E_I = e^{-(t_{C,S} + d_{E,S})\sigma_t} $$
    $$ E_u = e^{-\sigma_t (t_{C,B} - t_{C,S})^c} $$
    $$ \mathcal{I}_{\text{trapezoid}} = E_I (1 - E_u) $$
    [S1]

5.  **Optimization:**
    To reduce the number of exponential evaluations in iterative contexts, extract the product of the lower and upper bound parts ($E_I \cdot E_u$) outside the evaluation loop and assign $E_I$ as the lower bound part for each consecutive evaluation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trapezoid_integration(t_c_s, t_c_e, d_e_s, d_e_e, sigma_t, t_s, epsilon=1e-6):
    """
    Computes the transmittance integral over a linear segment.
    
    Args:
        t_c_s: Camera ray start distance.
        t_c_e: Camera ray end distance.
        d_e_s: Exit distance at start in skewed coordinates.
        d_e_e: Exit distance at end in skewed coordinates.
        sigma_t: Extinction coefficient.
        t_s: Distance to occluding surface.
        epsilon: Threshold for degenerate cases.
        
    Returns:
        I_trapezoid: The computed integral value.
    """
    # Step 2: Clamp end distance
    t_c_b = t_c_e
    if t_c_b < t_c_s:
        t_c_b = t_c_s
    if t_c_b > t_s:
        t_c_b = t_s
    
    # If the clamped end is before the start, the segment is invalid/empty
    if t_c_b <= t_c_s:
        return 0.0

    # Precompute lower bound exponential term
    e_i = exp(-(t_c_s + d_e_s) * sigma_t)

    # Step 3: Check for degenerate segment size
    delta_t = t_c_e - t_c_s
    if delta_t < epsilon:
        return (t_c_b - t_c_s) * e_i

    # Step 1: Calculate slope c
    c = 1.0 + (d_e_e - d_e_s) / delta_t

    # Step 3: Check for slope approaching zero
    if abs(c) < epsilon:
        return (t_c_b - t_c_s) * e_i

    # Step 4: Compute Trapezoid Integral
    exponent_upper = -sigma_t * ((t_c_b - t_c_s) ** c)
    e_u = exp(exponent_upper)
    
    return e_i * (1.0 - e_u)
```

**Edge Cases and Pitfalls:**
*   **Slope $c \to 0$:** When the slope approaches zero, the term $(t_{C,B} - t_{C,S})^c$ approaches 1, leading to $1 - 1 = 0$ in the numerator if not handled, or numerical instability in the exponent. The method switches to a linear equation $T = (t_{C,B} - t_{C,S})E_I$ [S1].
*   **Zero Segment Size:** If $t_{C,E} - t_{C,S} < \epsilon$, the same linear approximation is used to avoid numerical issues [S1].
*   **Occlusion:** The end distance must be clamped by the surface distance $t_S$ to account for occlusion along the camera ray [S1].

## Subtopics

### Box Integration for Parallel/Opposite Vectors
Handles special cases where incident ($\tilde{\omega}_i$) and outgoing ($\tilde{\omega}_o$) light vectors are parallel or opposite, requiring separate solutions without traversing the outline [S1].
*   **Opposite Directions:** If $\tilde{\omega}_i \cdot \tilde{\omega}_o < 0$, the end distance is set to zero. The box transmittance is computed using trapezoid integration with parameters $(0, t_C, d_L, 0)$ [S1].
*   **Same Direction:** If vectors face the same direction, the end distance is the sum of the distance to both exit points along the incident vector $d_L$ and outgoing vector $t_C$. The box transmittance is computed with parameters $(0, t_C, d_L, d_L + t_C)$ [S1].

### Gobo-Extended Integration
Extends integration to collimated light sources with a gobo (convex binary map or stencil) [S1].
*   **Method:** Offset the starting point of the integration to lie on the gobo edge and limit the integration to the far end of the gobo [S1]. The result is exponentially attenuated by the distance from the camera origin to the start of the gobo [S1].

### Analytic Integration of Bernstein Basis Functions
Computes the line integral of a Bernstein basis function along the intersection segment of a line of sight and a tetrahedron, from endpoint $p_0$ to $p_1$ [S2].
*   **Formula:** The integral of a single basis function is:
    $$ \int_{\mathbf{p}_0}^{\mathbf{p}_1} B_{\mathbf{k}}^d(\mathbf{u}) d\mathbf{u} = \frac{\|\mathbf{p}_1 - \mathbf{p}_0\|}{d + 1} \sum_{|\mathbf{l}| \subseteq \mathbf{k}} B_1^{\mathbf{l}}(\mathbf{u}_0) B_{\mathbf{k}-\mathbf{l}}^{|\mathbf{k}-\mathbf{l}|}(\mathbf{u}_1) $$
    Here $\mathbf{u}_0, \mathbf{u}_1$ are barycentric coordinates of endpoints, $d$ is degree, and $\mathbf{l} \subseteq \mathbf{k}$ means $l_i \leq k_i$ [S2].
*   **Total Integral:** The total integral for the density function is the sum of integrals of basis functions weighted by coefficients:
    $$ \int_{\mathbf{p}_0}^{\mathbf{p}_1} f^j(\mathbf{u}) d\mathbf{u} = \sum_{|\mathbf{k}|=d} \beta_{\mathbf{k}}^j \int_{\mathbf{p}_0}^{\mathbf{p}_1} B_{\mathbf{k}}^d(\mathbf{u}) d\mathbf{u} $$
    [S2]
*   **Pitfall:** The integral result does not depend on the order of intersections (which endpoint is near/far), allowing flexibility in thick endpoint assignment [S2].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per segment, involving a constant number of arithmetic operations and exponentials [S1].
*   **Memory Complexity:** $O(1)$, requiring only scalar storage for distances and coefficients [S1].
*   **Strengths:** Provides a closed-form solution for transmittance integration in skewed coordinates, compatible with distance sampling [S1]. Optimizable by reusing exponential terms [S1]. Handles occlusion and degenerate cases robustly [S1].
*   **Limitations:** Requires calculation of exit distances in a skewed coordinate system, which may be non-trivial for complex geometries [S1]. The linear approximation for $c \to 0$ is a simplification [S1].
*   **When to Use:** When rendering homogeneous media within box or tetrahedral primitives where accurate transmittance integration is needed and the geometry allows for the definition of a skewed coordinate system with a linear slope [S1, S2].

## Background
The method was introduced in research on collimated whole volume light scattering in homogeneous finite media [S1]. It was developed to provide an efficient and accurate estimator for light transport in participating media, specifically addressing the need to account for shadowing and varying absorption along ray segments intersecting box sections [S1]. The approach has been extended to handle parallel/opposite light vectors and gobo-extended integration for collimated light sources [S1]. Additionally, analytic integration of Bernstein basis functions for projected tetrahedra provides a related formulation for integrating density functions over tetrahedral intersections [S2].

## Sources
[S1] Collimated Whole Volume Light Scattering in Homogeneous Finite Media, https://doi.org/10.1109/tvcg.2021.3135764, fetched 2026-10-27
[S2] PDF Projected Tetrahedra Revisited: A Barycentric Formulation Applied to ..., https://www.cs.jhu.edu/~rht//RHT%20Papers/2006/Projected%20Tetrahedra%20Revisited.pdf, fetched 2026-10-27
