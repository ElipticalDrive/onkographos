# Inverse Isoparametric Mapping (2D)
Also called: Isoparametric Inversion, Natural Coordinate Computation

## Overview
Inverse Isoparametric Mapping (2D) computes the natural coordinates $(\xi, \eta)$ of a point $(x, y)$ from known vector grid coordinates for a 2D quadrilateral element to enable velocity field sampling [S1, unofficial]. It solves the bilinear forward mapping equations directly for the parametric space, distinguishing it from sibling methods like [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md) by handling arbitrarily distorted quadrilaterals without relying on linear interpolation assumptions [S1, unofficial].

## How it works
**Inputs:** Point coordinates $(x, y)$ in global space and the four nodal coordinates of the quadrilateral element $(x_1, y_1), (x_2, y_2), (x_3, y_3), (x_4, y_4)$ [S1, unofficial].

**Outputs:** Natural coordinates $(\xi, \eta)$ and the interpolated velocity vector $\mathbf{v}$ at $(x, y)$ [S1, unofficial].

**Data Structures:** Coefficients $a_i, b_i$ for $i=1..4$ derived from nodal coordinates, and shape functions $N_i(\xi, \eta)$ evaluated from the computed natural coordinates [S1, unofficial].

**Formulas:** The forward mapping from natural to global coordinates is $x = a_1 + a_2\xi + a_3\eta + a_4\xi\eta$ and $y = b_1 + b_2\xi + b_3\eta + b_4\xi\eta$ [S1, unofficial]. The coefficients are derived from the nodal coordinates as $a_1 = x_1$, $a_2 = -x_1+x_2$, $a_3 = -x_1+x_3$, $a_4 = x_1-x_2+x_3-x_4$, $b_1 = y_1$, $b_2 = -y_1+y_2$, $b_3 = -y_1+y_3$, $b_4 = y_1-y_2+y_3-y_4$ [S1, unofficial].

**Steps:**
1. Solve the quadratic equation for $\eta$ [S1, unofficial].
2. Substitute $\eta$ into the linear relation to compute $\xi = (b_1 - a_2\eta)/(a_1 + a_3\eta)$ [S1, unofficial].
3. Evaluate shape functions $N_i$ using $\xi$ and $\eta$ [S1, unofficial].
4. Evaluate the velocity vector $\mathbf{v} = \sum_{i=1}^4 N_i(\xi, \eta) \mathbf{v}_i$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def inverse_isoparametric_2d(x, y, nodes, velocities):
    """
    nodes: list of 4 tuples (x_i, y_i)
    velocities: list of 4 tuples (vx_i, vy_i)
    Returns: (xi, eta, vx, vy) or None if outside element bounds
    """
    x1, y1 = nodes[0]
    x2, y2 = nodes[1]
    x3, y3 = nodes[2]
    x4, y4 = nodes[3]

    a1, a2, a3, a4 = x1, -x1+x2, -x1+x3, x1-x2+x3-x4
    b1, b2, b3, b4 = y1, -y1+y2, -y1+y3, y1-y2+y3-y4

    A = b3 * a4 - b4 * a3
    B = y * a4 - b1 * a4 - b2 * a3 + b3 * a2 + b4 * x - b4 * a1
    C = y * a2 - b1 * a2 - b2 * x + b2 * a1

    disc = B * B - 4 * A * C
    if disc < 0:
        return None

    sqrt_disc = math.sqrt(disc)
    eta1 = (-B + sqrt_disc) / (2 * A)
    eta2 = (-B - sqrt_disc) / (2 * A)

    for eta in (eta1, eta2):
        denom = a1 + a3 * eta
        if abs(denom) < 1e-9:
            continue
        xi = (b1 - a2 * eta) / denom
        if -1.0 <= xi <= 1.0 and -1.0 <= eta <= 1.0:
            N1 = 0.25 * (1 - xi) * (1 - eta)
            N2 = 0.25 * (1 + xi) * (1 - eta)
            N3 = 0.25 * (1 + xi) * (1 + eta)
            N4 = 0.25 * (1 - xi) * (1 + eta)
            vx = N1*velocities[0][0] + N2*velocities[1][0] + N3*velocities[2][0] + N4*velocities[3][0]
            vy = N1*velocities[0][1] + N2*velocities[1][1] + N3*velocities[2][1] + N4*velocities[3][1]
            return (xi, eta, vx, vy)
    return None
```

**Parameters:** The 2D case uses a closed-form quadratic solution, while the 3D extension requires Newton's method with quadratic convergence and typically 3-4 iterations to reach a residual below a small epsilon [S1, unofficial].

**Edge Cases and Pitfalls:** If the computed natural coordinates are not bounded by $[-1, 1]$, the point is not inside the candidate element and the next candidate must be used [S1, unofficial]. If natural coordinates exceed bounds during solution, the particle has crossed an element face, requiring a hash-based search for adjacent elements via a master surface list [S1, unofficial]. Degenerate elements with zero area cause division by zero in the denominator $a_1 + a_3\eta$ [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per element for the 2D closed-form solution [G].
- **Memory Complexity:** $O(1)$ auxiliary space for coefficients and temporary variables [G].
- **Strengths:** Handles arbitrarily distorted quadrilateral elements without iterative convergence overhead in 2D [S1, unofficial].
- **Limitations:** Restricted to quadrilateral elements; requires explicit bounding box checks to reject points outside the element [S1, unofficial].
- **When to use:** Sampling vector fields on structured or mapped 2D grids with distorted quadrilateral elements [S1, unofficial].
- **When not to use:** For general unstructured triangular meshes or when points are known to lie outside the element's bounding box [G].

## Background
The method originates from finite element simulations for visualizing high-resolution, transient, 3-D data [S1, unofficial]. It was developed to support particle tracing and continuous trace construction by enabling accurate velocity field sampling at arbitrary grid coordinates within quadrilateral elements [S1, unofficial].

## Sources
[S1] Visualization methods for high-resolution, transient, 3-D, finite element situations, https://digital.library.unt.edu/ark:/67531/metadc686501/?q=tensor field visualization volume, fetched 2026-10-29 (unofficial)
