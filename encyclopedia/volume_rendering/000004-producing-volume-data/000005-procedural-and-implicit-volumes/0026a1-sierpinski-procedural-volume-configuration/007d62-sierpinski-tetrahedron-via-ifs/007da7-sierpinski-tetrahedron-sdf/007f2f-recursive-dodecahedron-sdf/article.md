# Recursive Dodecahedron SDF
Also called: Gijs's Dodecahedron SDF, Recursive Fractal Dodecahedron

## Overview
The Recursive Dodecahedron SDF computes the signed distance to a dodecahedron with recursive holes by iteratively reflecting a point across specific planes and scaling the space [S1, unofficial]. It solves the problem of creating complex, fractal-like geometry from a simple primitive using ray marching [S1, unofficial].

## How it works
**Inputs:**
- `p`: The query point in world space ($\mathbb{R}^3$) [S1, unofficial].
- `position`: Translation vector ($\mathbb{R}^3$) [S1, unofficial].
- `rot`: Rotation angles in radians around the X, Y, and Z axes ($\mathbb{R}^3$) [S1, unofficial].
- `scl`: Scaling factor for each axis ($\mathbb{R}^3$) [S1, unofficial].
- `level`: Integer controlling the depth of recursion ($\mathbb{Z}^+$) [S1, unofficial].

**Outputs:**
- `d`: The signed distance to the fractal surface [S1, unofficial].

**Data Structures:**
- `phi`: The golden ratio constant, $1.61803398875$ [S1, unofficial].
- `n1`, `n2`, `n3`: Normalized normal vectors defining the reflection planes [S1, unofficial].

**Steps:**
1. **Transform to Local Space:** Construct the model matrix $M_3$ by translating by `position`, rotating by `rot.x` around $(1,0,0)$, `rot.y` around $(0,1,0)$, `rot.z` around $(0,0,1)$, and scaling by `scl` [S1, unofficial]. Transform the point $p$ to local space:
   $$ p_1 = M_3^{-1} \begin{bmatrix} p \\ 1 \end{bmatrix} $$
   The $w$ component is discarded after transformation [G].

2. **Initialize Scale Factor:** Set $s = 1$ [S1, unofficial].

3. **Recursive Folding:** Loop $i$ from $0$ to `level` - 1:
   a. Reflect $p_1$ across the plane defined by $n_1$:
      $$ p_1 \leftarrow p_1 - 2 \cdot \min(0, p_1 \cdot n_1) \cdot n_1 $$
   b. Reflect $p_1$ across the plane defined by $n_2$:
      $$ p_1 \leftarrow p_1 - 2 \cdot \min(0, p_1 \cdot n_2) \cdot n_2 $$
   c. Reflect $p_1$ across the plane defined by $n_3$:
      $$ p_1 \leftarrow p_1 - 2 \cdot \min(0, p_1 \cdot n_3) \cdot n_3 $$
   d. Reflect $p_1$ across the plane defined by $n_2$ again:
      $$ p_1 \leftarrow p_1 - 2 \cdot \min(0, p_1 \cdot n_2) \cdot n_2 $$
   e. Reflect $p_1$ across the plane defined by $n_1$ again:
      $$ p_1 \leftarrow p_1 - 2 \cdot \min(0, p_1 \cdot n_1) \cdot n_1 $$
   f. Reflect $p_1$ across the plane defined by $n_2$ again:
      $$ p_1 \leftarrow p_1 - 2 \cdot \min(0, p_1 \cdot n_2) \cdot n_2 $$
   g. Reflect $p_1$ across the plane defined by $n_3$ again:
      $$ p_1 \leftarrow p_1 - 2 \cdot \min(0, p_1 \cdot n_3) \cdot n_3 $$
   h. Scale and translate $p_1$:
      $$ p_1 \leftarrow p_1 \cdot (\phi + 1) - \begin{bmatrix} 1 \\ 1 \\ 1 \end{bmatrix} $$
   i. Update scale factor:
      $$ s \leftarrow s \cdot (\phi + 1) $$

4. **Compute Distance:** Return the final distance:
   $$ d = \frac{\|p_1\| - 1}{s} $$

**Parameters:**
- `phi`: $1.61803398875$ [S1, unofficial].
- `level`: Integer controlling recursion depth; typically $6$ in the source implementation [S1, unofficial].
- `position`, `rot`, `scl`: Standard transformation parameters; default `scl` is $(2, 2, 2)$ and `rot` is $(0, 0, 0)$ in the source [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec3(x, y, z):
    return (x, y, z)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def length(v):
    return math.sqrt(dot(v, v))

def normalize(v):
    l = length(v)
    return (v[0]/l, v[1]/l, v[2]/l)

def recursive_dodecahedron_sdf(p, position, rot, scl, level):
    phi = 1.61803398875
    
    n1 = normalize(vec3(-1.0, phi - 1.0, phi))
    n2 = normalize(vec3(phi - 1.0, phi, -1.0))
    n3 = normalize(vec3(phi, -1.0, phi - 1.0))
    
    # Inverse translation
    x, y, z = p[0] - position[0], p[1] - position[1], p[2] - position[2]
    
    # Inverse rotation (reverse order of source: Z, Y, X)
    cos_z, sin_z = math.cos(-rot[2]), math.sin(-rot[2])
    x, y = x * cos_z - y * sin_z, x * sin_z + y * cos_z
    
    cos_y, sin_y = math.cos(-rot[1]), math.sin(-rot[1])
    x, z = x * cos_y + z * sin_y, -x * sin_y + z * cos_y
    
    cos_x, sin_x = math.cos(-rot[0]), math.sin(-rot[0])
    y, z = y * cos_x - z * sin_x, y * sin_x + z * cos_x
    
    # Inverse scale
    p1 = vec3(x / scl[0], y / scl[1], z / scl[2])
    
    s = 1.0
    
    for _ in range(level):
        # 7 reflections per iteration
        d = dot(p1, n1)
        if d < 0: p1 = vec3(p1[0] - 2*d*n1[0], p1[1] - 2*d*n1[1], p1[2] - 2*d*n1[2])
        d = dot(p1, n2)
        if d < 0: p1 = vec3(p1[0] - 2*d*n2[0], p1[1] - 2*d*n2[1], p1[2] - 2*d*n2[2])
        d = dot(p1, n3)
        if d < 0: p1 = vec3(p1[0] - 2*d*n3[0], p1[1] - 2*d*n3[1], p1[2] - 2*d*n3[2])
        d = dot(p1, n2)
        if d < 0: p1 = vec3(p1[0] - 2*d*n2[0], p1[1] - 2*d*n2[1], p1[2] - 2*d*n2[2])
        d = dot(p1, n1)
        if d < 0: p1 = vec3(p1[0] - 2*d*n1[0], p1[1] - 2*d*n1[1], p1[2] - 2*d*n1[2])
        d = dot(p1, n2)
        if d < 0: p1 = vec3(p1[0] - 2*d*n2[0], p1[1] - 2*d*n2[1], p1[2] - 2*d*n2[2])
        d = dot(p1, n3)
        if d < 0: p1 = vec3(p1[0] - 2*d*n3[0], p1[1] - 2*d*n3[1], p1[2] - 2*d*n3[2])
        
        p1 = vec3(p1[0]*(phi+1) - 1.0, p1[1]*(phi+1) - 1.0, p1[2]*(phi+1) - 1.0)
        s *= (phi + 1)
        
    return (length(p1) - 1.0) / s
```

**Edge Cases and Pitfalls:**
- **Precision:** High `level` values may lead to floating-point precision issues due to repeated scaling and reflection [S1, unofficial].
- **Degenerate Input:** `level = 0` results in a simple sphere of radius $1/\text{scl}$, transformed by position and rotation [S1, unofficial].
- **Boundary Conditions:** The reflection logic assumes the point is outside the fundamental domain; the `min(0, dot(p, n))` term ensures reflection only occurs when the point is on the "inside" of the half-space defined by the normal [G].

## Operating characteristics
- **Time Complexity:** $O(\text{level})$ per SDF evaluation, as the loop runs exactly `level` times [G].
- **Memory Complexity:** $O(1)$ auxiliary space [G].
- **Performance:** Not given in the sources.
- **Strengths:** Generates complex fractal geometry with minimal code [S1, unofficial].
- **Limitations:** The fractal structure is specific to the dodecahedron symmetry [S1, unofficial].
- **When to use:** When a fractal dodecahedron shape is desired in a ray-marched scene [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
The Recursive Dodecahedron SDF was introduced by Gijs in a ShaderToy example [S1, unofficial]. The source code explicitly credits the ShaderToy implementation as inspiration [S1, unofficial]. The method is part of the broader family of procedural fractal SDFs used in real-time graphics [G].

## Sources
[S1] 458elma/RayMarcher, https://github.com/458elma/RayMarcher, fetched 2026-11-02 (unofficial)
