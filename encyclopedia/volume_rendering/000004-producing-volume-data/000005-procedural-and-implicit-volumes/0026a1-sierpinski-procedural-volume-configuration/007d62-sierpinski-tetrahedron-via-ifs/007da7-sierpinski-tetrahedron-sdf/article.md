# Sierpinski Tetrahedron SDF

Also called: Koch Snowflake SDF, Koch3D SDF, Sierpinski Tetrahedron via IFS SDF

## Overview
Computes the signed distance to a Sierpinski tetrahedron fractal by iteratively folding space across tetrahedron faces and scaling [S1, S2, unofficial]. It differs from its parent [Sierpinski Tetrahedron via IFS](25104-sierpinski-tetrahedron-via-ifs.md) by using a distance estimation approach that folds the query point through reflection planes rather than explicitly generating mesh vertices or voxel data, allowing for efficient ray marching [S1, S2, unofficial].

## How it works
**Inputs:** Query point $p$ in world space; inverse transformation matrix $M^{-1}$ (translation, rotation, scale); fractal recursion depth $L$ (integer); tetrahedron vertex configuration `verts` [S1, unofficial].
**Outputs:** Signed distance $d$ from $p$ to the fractal surface [S1, unofficial].

**Data Structures:**
*   `verts`: Array of 4 vertices defining the base tetrahedron.
    *   Layout: `vec3[4]`.
    *   Default values (from [S1, unofficial]): $v_0=(1,1,1)$, $v_1=(-1,1,-1)$, $v_2=(-1,-1,1)$, $v_3=(1,-1,-1)$.
*   `constants`:
    *   `BASE_SCALE_FACTOR`: $0.5$ [S2, unofficial].
    *   `HEIGHT`: $4 / \sqrt{6}$ [S2, unofficial].
    *   `ONE_OVER_SQRT_3`: $1 / \sqrt{3}$ [S2, unofficial].
    *   `SIDE_LENGTH`: $3$ [S2, unofficial].
    *   `HALF_SIDE_LENGTH`: $1.5$ [S2, unofficial].
    *   `SIDE_LENGTH_SQRT`: $\sqrt{3}$ [S2, unofficial].
    *   `OFFSET`: $\sqrt{SIDE\_LENGTH^2 - HALF\_SIDE\_LENGTH^2} - SIDE\_LENGTH\_SQRT$ [S2, unofficial].

**Steps:**
1.  **Transform to Local Space:** Compute $p_1 = M^{-1} \cdot (p, 1)$. This removes global translation, rotation, and non-uniform scaling [S1, unofficial].
2.  **Initialize Iteration State:** Set scale accumulator $s = 1.0$ [S1, unofficial].
3.  **Iterative Folding:** For each iteration $i$ from $0$ to $L-1$:
    a.  **Shift and Scale:** Shift $p_1$ relative to $v_0$, scale by 2, shift back:
        $$p_1 \leftarrow p_1 - v_0$$
        $$p_1 \leftarrow p_1 \times 2.0$$
        $$p_1 \leftarrow p_1 + v_0$$
        $$s \leftarrow s \times 2.0$$
    b.  **Fold Across Faces:** For each remaining vertex $v_k$ ($k \in \{1, 2, 3\}$):
        i.  Calculate normal $n_k = \text{normalize}(v_0 - v_k)$ [S1, unofficial].
        ii. Fold $p_1$ across the plane defined by $v_k$ and $n_k$:
            $$d_{tp} = \text{dot}(p_1 - v_k, n_k)$$
            $$d_{tp} = \min(d_{tp}, 0.0)$$
            $$p_1 \leftarrow p_1 - 2.0 \times d_{tp} \times n_k$$
4.  **Final Distance:** Return the distance to the base tetrahedron scaled by the accumulated factor:
    $$d = \frac{\text{sdTetra}(p_1)}{s}$$

**Helper: `sdTetra(p)`**
Computes the signed distance from point $p$ to a unit tetrahedron centered at the origin with vertices at $(\pm 1, \pm 1, \pm 1)$ with an odd number of negative signs [S1, unofficial].
$$d = \frac{\max(|p_x + p_y| - p_z, |p_x - p_y| + p_z) - 1.0}{\sqrt{3}}$$

**Alternative Implementation (Variant from [S2, unofficial]):**
Some implementations use a different folding sequence based on a Koch-like snowflake pattern [S2, unofficial].
1.  Define vertices relative to `TOP` $(0, \text{HEIGHT} \times \text{BASE\_SCALE\_FACTOR}, 0)$ using `scale_factor` [S2, unofficial].
2.  Shift $p.y$ by $\text{HEIGHT} \times \text{BASE\_SCALE\_FACTOR} \times 0.5$ [S2, unofficial].
3.  Loop $i$ from $\text{parameters.num\_iterations} - 1$ down to $0$:
    a.  Calculate `distance` = $1 \ll i$.
    b.  Apply mirror operations for faces $a, b, c$ using `TOP + distance * (vertex - TOP)` and corresponding normals [S2, unofficial].
4.  Return distance from `tetrahedron(p, TOP, a, b, c)` [S2, unofficial].

**Pseudocode (Standard Implementation from [S1, unofficial]):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z

def normalize(v):
    l = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
    return vec3(v.x / l, v.y / l, v.z / l)

def vec3(x, y, z):
    class V:
        def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
        def __sub__(self, o): return vec3(self.x - o.x, self.y - o.y, self.z - o.z)
        def __mul__(self, s): return vec3(self.x * s, self.y * s, self.z * s)
        def __add__(self, o): return vec3(self.x + o.x, self.y + o.y, self.z + o.z)
    return V(x, y, z)

def sd_tetra(p):
    """Signed distance to a unit tetrahedron."""
    term1 = abs(p.x + p.y) - p.z
    term2 = abs(p.x - p.y) + p.z
    return (max(term1, term2) - 1.0) / math.sqrt(3)

def fold(p, pp, pn):
    """Fold point p across plane defined by point pp and normal pn."""
    dtp = dot(p - pp, pn)
    dtp = min(dtp, 0.0)
    return p - 2.0 * dtp * pn

def sierpinski_tetrahedron_sdf(p, M_inv, level, verts):
    """
    Compute SDF for Sierpinski Tetrahedron.
    
    Args:
        p: Query point (vec3)
        M_inv: Inverse transformation matrix (4x4)
        level: Recursion depth (int)
        verts: List of 4 vertices (vec3)
        
    Returns:
        Signed distance (float)
    """
    # Step 1: Transform to local space
    p1 = M_inv * vec4(p.x, p.y, p.z, 1.0)
    p1 = vec3(p1.x, p1.y, p1.z)
    
    # Step 2: Initialize
    s = 1.0
    v0 = verts[0]
    v1 = verts[1]
    v2 = verts[2]
    v3 = verts[3]
    
    # Step 3: Iterative folding
    for i in range(level):
        # Shift relative to v0, scale by 2, shift back
        p1 = p1 - v0
        p1 = p1 * 2.0
        p1 = p1 + v0
        s = s * 2.0
        
        # Fold across faces defined by v1, v2, v3
        n1 = normalize(v0 - v1)
        p1 = fold(p1, v1, n1)
        
        n2 = normalize(v0 - v2)
        p1 = fold(p1, v2, n2)
        
        n3 = normalize(v0 - v3)
        p1 = fold(p1, v3, n3)
        
    # Step 4: Return scaled distance
    return sd_tetra(p1) / s
```

## Subtopics

### Recursive Tetrahedron Distance Estimation
A variant that uses a different folding strategy involving coordinate swaps and scaling [S3, unofficial]. It initializes $z = (p, 1.0)$ and iteratively swaps coordinates based on sign conditions ($z_x+z_y<0$, etc.), scales, and translates [S3, unofficial]. Data structure: `RecursiveTetrahedron` struct with `vec3 offset`, `float scale`, `int iterations` [S3, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The Sierpinski tetrahedron is a 3D fractal formed by recursively subdividing a tetrahedron into four smaller tetrahedra [S1, S2, unofficial]. The method leverages the self-similarity of the fractal to fold space, a technique also applied to other fractals like the Koch snowflake [S2, unofficial].

## Sources
[S1] 458elma/RayMarcher, https://github.com/458elma/RayMarcher, fetched 2026-11-02 (unofficial)
[S2] MariusDoe/fractal-ray-marching, https://github.com/MariusDoe/fractal-ray-marching, fetched 2026-11-03 (unofficial)
[S3] takah29/ray-marching, https://github.com/takah29/ray-marching, fetched 2026-11-03 (unofficial)
