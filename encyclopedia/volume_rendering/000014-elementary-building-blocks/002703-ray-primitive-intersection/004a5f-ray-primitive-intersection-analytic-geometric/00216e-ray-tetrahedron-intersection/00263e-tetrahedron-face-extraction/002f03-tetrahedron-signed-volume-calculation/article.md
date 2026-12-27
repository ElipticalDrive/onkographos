# Tetrahedron Signed Volume Calculation
Also called: tetrahedron signed volume
## Overview
Calculates the signed volume of a tetrahedron defined by four input vertices [S1, unofficial]. Positive volume indicates a specific winding order, while a negative result indicates the opposite orientation [S1, unofficial]. This method serves as a foundational geometric primitive for orientation checks and volume denominators, differing from general polyhedral methods by operating directly on the simplest 3D simplex [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Four vertices $p_a, p_b, p_c, p_d$ defining the tetrahedron [S1, unofficial].
- Output: A scalar signed volume $V$ [S1, unofficial].

**Data Structures:**
Not given in the sources [S1, unofficial].

**Formula:**
The signed volume $V$ is calculated using the scalar triple product of the edge vectors originating from $p_a$ [S1, unofficial]:

$$
V = \frac{1}{6} \left( (p_b - p_a) \cdot ((p_c - p_a) \times (p_d - p_a)) \right)
$$

Expanding this into coordinates:

$$
V = \frac{1}{6} \begin{vmatrix}
x_b - x_a & y_b - y_a & z_b - z_a \\
x_c - x_a & y_c - y_a & z_c - z_a \\
x_d - x_a & y_d - y_a & z_d - z_a
\end{vmatrix}
$$

**Steps:**
1. Compute edge vectors: $e_1 = p_b - p_a$, $e_2 = p_c - p_a$, $e_3 = p_d - p_a$ [G].
2. Compute the cross product $c = e_2 \times e_3$ [G].
3. Compute the dot product $d = e_1 \cdot c$ [G].
4. Divide by 6 to get the signed volume: $V = d / 6$ [G].

**Parameters:**
Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Degenerate Tetrahedra:** If vertices are coplanar or coincident, the volume is zero [G].
- **Winding Order:** The sign of the volume depends on the vertex order [S1, unofficial]. A negative volume indicates the opposite orientation, and swapping any two vertices flips the sign [S1, unofficial]. The implementation example swaps vertices if the result is negative to ensure positive volume [S1, unofficial].
- **Precision:** For very small or very large coordinates, floating-point precision issues may arise [G]. Use double precision if high accuracy is required for small volumes [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tetrahedron_signed_volume(pa, pb, pc, pd):
    # Edge vectors from pa
    e1 = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
    e2 = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
    e3 = (pd[0] - pa[0], pd[1] - pa[1], pd[2] - pa[2])
    
    # Cross product e2 x e3
    cross = (
        e2[1] * e3[2] - e2[2] * e3[1],
        e2[2] * e3[0] - e2[0] * e3[2],
        e2[0] * e3[1] - e2[1] * e3[0]
    )
    
    # Dot product e1 . (e2 x e3)
    dot = e1[0] * cross[0] + e1[1] * cross[1] + e1[2] * cross[2]
    
    # Signed volume
    return dot / 6.0
```
## Subtopics

### [Pyramidal Frustum Volume Calculation](24429-pyramidal-frustum-volume-calculation.md)
Calculates the exact volume of a pyramidal frustum by applying the divergence theorem to sum surface integrals over its triangularized faces. It differs from general polyhedral methods by explicitly leveraging the frustum's geometric structure and from analytical EIPE methods by providing the volume scalar itself rather than integrated positional encoding values. Choose it when a precise volume denominator is required for volumetric parameterizations like Exact-NeRF.

## Operating characteristics
- Time complexity is not given in the sources [S1, unofficial].
- Memory complexity is not given in the sources [S1, unofficial].
- Measured performance is not given in the sources [S1, unofficial].
- Strengths and limitations are not given in the sources [S1, unofficial].
- When to use is not given in the sources [S1, unofficial].
- When not to use is not given in the sources [S1, unofficial].
## Background
The method is implemented as `r3du_orient` within the `r3d` library, which provides 3D geometric utilities [S1, unofficial].
## Sources
[S1] devonmpowell/r3d, https://github.com/devonmpowell/r3d, fetched 2026-10-27 (unofficial)
