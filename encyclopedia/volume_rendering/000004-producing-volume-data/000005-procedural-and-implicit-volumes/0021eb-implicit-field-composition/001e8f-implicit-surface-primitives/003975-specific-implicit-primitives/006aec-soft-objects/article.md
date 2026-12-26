# Soft Objects

Also called: Wyvill Soft Objects

## Overview
Soft Objects are implicit surface primitives defined by a bounded field function attributed to the Wyvill brothers [S1, unofficial]. They generate smooth, continuously changing surfaces by summing contributions from control primitives, differing from Meta balls by truncating influence at a fixed radius and avoiding square roots through squared-distance evaluation [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A query point $\vec{x} \in \mathbb{R}^3$, a control primitive center $\vec{c}$, a scaling factor $a$, and a maximum influence radius $b$ [S1, unofficial].
*   **Output:** A scalar field value $f(\vec{x})$ representing the density or distance contribution of the primitive at $\vec{x}$ [S1, unofficial].

**Data Structures**
The primitive is defined by the following parameters:
*   $\vec{c}$: Center position (3 floats) [G].
*   $a$: Scaling factor (1 float) [S1, unofficial].
*   $b$: Maximum influence radius (1 float) [S1, unofficial].

**Method**
The field function is derived from a truncated series expansion of an exponential function [S1, unofficial]. The calculation proceeds as follows:

1.  Compute the squared Euclidean distance between the query point $\vec{x}$ and the primitive center $\vec{c}$:
    $$ d^2 = (\vec{x} - \vec{c}) \cdot (\vec{x} - \vec{c}) $$
2.  Check if the point is within the influence radius $b$. If $d^2 > b^2$, the contribution is zero:
    $$ \text{if } d^2 > b^2: \text{ return } 0 $$
3.  Calculate the normalized squared distance ratio:
    $$ s = \frac{d^2}{b^2} $$
4.  Evaluate the field function using the polynomial form derived from the truncated exponential series [S1, unofficial]:
    $$ f(\vec{x}) = a \left( 1 - 3s + 3s^2 - s^3 \right) $$
    *Note: This formulation uses only squared distances, eliminating the need to compute square roots [S1, unofficial].*

**Parameters**
*   $a$: Scaling factor. Scales the field amplitude [S1, unofficial].
*   $b$: Maximum influence radius. The distance beyond which the primitive has no effect [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Center:** At $d=0$, $s=0$, and $f(\vec{x}) = a$ [G].
*   **Boundary:** At $d=b$, $s=1$, and $f(\vec{x}) = 0$. The function and its first derivative are continuous at the boundary $b$ [S1, unofficial].
*   **Negative Scaling:** Setting $a < 0$ turns the primitive into a subtractive volume (a hole) [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def soft_object_field(x, c, a, b):
    """
    Evaluate the Soft Object field function and return (value, normal).
    
    Args:
        x: Query point (tuple/list of 3 floats)
        c: Primitive center (tuple/list of 3 floats)
        a: Scaling factor (float)
        b: Maximum influence radius (float)
        
    Returns:
        Tuple of (scalar field value, normalized gradient vector)
    """
    # Unpack coordinates
    px, py, pz = x
    cx, cy, cz = c
    
    # Compute squared distance and difference vector
    dx = px - cx
    dy = py - cy
    dz = pz - cz
    d_sq = dx*dx + dy*dy + dz*dz
    
    # Check influence radius using squared values to avoid square roots
    if d_sq > b * b:
        return 0.0, (0.0, 0.0, 0.0)
    
    # Normalized squared distance
    s = d_sq / (b * b)
    
    # Evaluate polynomial: 1 - 3s + 3s^2 - s^3
    s2 = s * s
    s3 = s2 * s
    value = a * (1.0 - 3.0 * s + 3.0 * s2 - s3)
    
    # Compute analytical normal (gradient of f)
    # df/ds = -3 + 6s - 3s^2
    # df/dx = df/ds * ds/dx = df/ds * (2*dx / b^2)
    ds_ds = -3.0 + 6.0 * s - 3.0 * s2
    scale = ds_ds * (2.0 / (b * b))
    
    nx = scale * dx
    ny = scale * dy
    nz = scale * dz
    
    # Normalize gradient
    norm_len = (nx*nx + ny*ny + nz*nz) ** 0.5
    if norm_len > 1e-8:
        inv_len = 1.0 / norm_len
        nx *= inv_len
        ny *= inv_len
        nz *= inv_len
    else:
        nx, ny, nz = 0.0, 0.0, 0.0
        
    return value, (nx, ny, nz)
```

## Subtopics

### [Coral Growth Algorithm](20863-coral-growth-algorithm.md)
A procedural method for generating organic, branching volume data by constructing a hierarchical tree of spheres. It uses soft object contouring where the final shape is defined by the sum of spherically symmetric density functions, governed by collision constraints based on genealogical proximity.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per primitive evaluation [G].
*   **Memory Complexity:** $O(1)$ per primitive [G].
*   **Strengths:** Smooth, continuous surfaces with continuous first derivatives [S1, unofficial]. Local support (bounded influence) allows for efficient culling and sparse data structures [G]. The squared-distance formulation avoids expensive square root operations [S1, unofficial].
*   **Limitations:** The truncation at $b$ can introduce artifacts if not handled carefully during rendering, such as lighting discontinuities if normals are not computed correctly [G].
*   **When to use:** When organic, smooth blending is required [G].

## Background
Soft Objects were investigated by the Wyvill brothers and their graduate students in Canada and New Zealand [S1, unofficial]. They explored approximations of Gaussians, animation, and other ideas similar to those being pursued by Max and Blinn [S1, unofficial]. While the Western community referred to these shapes as "blobbies" or "metaballs," the Wyvill group called their creations "soft objects" [S1, unofficial]. The work is part of the broader history of implicit surface rendering, alongside contributions from Ricci, Max, Blinn, and Bloomenthal [S1, unofficial].

## Sources
[S1] Implicit surfaces - Paul Bourke, https://paulbourke.net/geometry/implicitsurf/, fetched 2026-10-28 (unofficial)
