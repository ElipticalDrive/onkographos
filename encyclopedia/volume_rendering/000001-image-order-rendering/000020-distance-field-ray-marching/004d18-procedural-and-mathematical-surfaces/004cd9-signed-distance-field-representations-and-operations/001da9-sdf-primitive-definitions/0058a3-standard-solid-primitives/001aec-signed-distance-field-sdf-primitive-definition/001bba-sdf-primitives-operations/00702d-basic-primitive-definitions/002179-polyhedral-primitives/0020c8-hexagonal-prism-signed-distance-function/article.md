# Hexagonal Prism Signed Distance Function

Also called: Hexagonal Prism SDF, Signed Hexagonal Prism, sdHexPrism

## Overview
Computes the Euclidean signed distance from a query point to the surface of a hexagonal prism aligned with the Z-axis [S2, unofficial]. It differs from the [Triangular Prism SDF](2865-triangular-prism-signed-distance-function.md) by using a six-fold symmetry folding operation to handle the hexagonal cross-section [S1, unofficial].

## How it works
**Inputs:**
- $p \in \mathbb{R}^3$: Query point $(p_x, p_y, p_z)$.
- $h \in \mathbb{R}^2$: Prism dimensions. $h_x$ is the circumradius (distance from center to vertex) of the hexagon. $h_y$ is the half-height of the prism [S1, unofficial].

**Outputs:**
- $d \in \mathbb{R}$: Signed distance. Negative inside, positive outside [G].

**Data Structures:**
- No persistent structures. Computed per query.

**Steps:**
1.  **Symmetry Folding:** Reflect the point into the fundamental domain of the hexagon [S1, unofficial].
    -   Define constant vector $k = (-\frac{\sqrt{3}}{2}, \frac{1}{2}, \frac{1}{\sqrt{3}}) \approx (-0.8660254, 0.5, 0.57735)$ [S1, unofficial].
    -   Take absolute values of $p$: $q = |p|$ [S1, unofficial].
    -   Project $q_{xy}$ onto $k_{xy}$ and reflect if the dot product is negative:
        $$ t = 2 \cdot \max(0, -\text{dot}(k_{xy}, q_{xy})) $$
        $$ q_{xy} \leftarrow q_{xy} + t \cdot k_{xy} $$
        [S1, unofficial]
2.  **2D Distance Calculation:** Calculate the distance to the hexagonal cross-section [S1, unofficial].
    -   Clamp the x-coordinate: $x_c = \text{clamp}(q_x, -k_z h_x, k_z h_x)$ [S1, unofficial].
    -   Compute 2D distance:
        $$ d_{2D} = \text{length}(q_{xy} - (x_c, h_x)) \cdot \text{sign}(q_y - h_x) $$
        [S1, unofficial]
3.  **3D Distance Composition:** Combine the 2D distance with the height constraint using the extrusion formula from [Polyhedral Primitives](2529-polyhedral-primitives.md) [S1, unofficial].
    -   Calculate distance to the caps: $d_{cap} = q_z - h_y$ [S1, unofficial].
    -   Combine:
        $$ d = \min(\max(d_{2D}, d_{cap}), 0.0) + \sqrt{\max(d_{2D}, 0.0)^2 + \max(d_{cap}, 0.0)^2} $$
        [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sd_hex_prism(p: np.ndarray, h: np.ndarray) -> float:
    """
    Compute signed distance to a hexagonal prism.
    p: (3,) query point
    h: (2,) [radius, half_height]
    """
    # Constants
    k = np.array([-np.sqrt(3)/2.0, 0.5, 1.0/np.sqrt(3)])
    
    # 1. Absolute value for symmetry
    q = np.abs(p)
    
    # 2. Reflect into fundamental domain
    dot_kq = np.dot(k[:2], q[:2])
    t = 2.0 * max(0.0, -dot_kq)
    q[:2] = q[:2] + t * k[:2]
    
    # 3. 2D distance to hexagon boundary
    clamp_x = np.clip(q[0], -k[2]*h[0], k[2]*h[0])
    d_2d = np.linalg.norm(q[:2] - np.array([clamp_x, h[0]])) * np.sign(q[1] - h[0])
    
    # 4. 1D distance to caps
    d_cap = q[2] - h[1]
    
    # 5. Combine using extrusion formula
    d = min(max(d_2d, d_cap), 0.0) + np.sqrt(max(d_2d, 0.0)**2 + max(d_cap, 0.0)**2)
    
    return d
```

**Parameters:**
- $h_x$: Hexagon circumradius. Typical value: Not given in the sources.
- $h_y$: Half-height. Typical value: Not given in the sources.

**Edge Cases:**
- If $h_x = 0$, the shape degenerates to a line segment [G].
- Precision issues may occur if $p$ is very close to the boundary; using `float` precision is standard [G].

## Operating characteristics
- **Time Complexity:** $O(1)$. Constant number of arithmetic operations [S1, unofficial].
- **Memory Complexity:** $O(1)$. No auxiliary storage [S1, unofficial].
- **Strengths:** Fast evaluation, suitable for real-time ray marching. Analytical gradient can be derived for normal calculation [G].
- **Limitations:** Only applies to perfect hexagonal prisms. CSG operations with other primitives may require careful handling of the distance field continuity [G].

## Background
The hexagonal prism SDF is a standard primitive in the family of signed distance functions for ray marching [S1, unofficial]. The reflection-based method [S1, unofficial] is geometrically rigorous for the specified orientation. A simpler approximation exists [S2, unofficial], but it does not compute a true Euclidean signed distance for all query points.

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
