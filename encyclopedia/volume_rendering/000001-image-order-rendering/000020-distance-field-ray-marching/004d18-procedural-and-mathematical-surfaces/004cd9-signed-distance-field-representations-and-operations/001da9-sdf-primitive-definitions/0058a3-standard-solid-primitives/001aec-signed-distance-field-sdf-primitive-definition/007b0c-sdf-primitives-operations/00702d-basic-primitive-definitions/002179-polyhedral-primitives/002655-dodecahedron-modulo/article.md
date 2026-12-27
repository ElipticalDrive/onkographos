# Dodecahedron Modulo


## Overview
The Dodecahedron Modulo method computes the Euclidean signed distance from a query point $p$ to the surface of a regular dodecahedron centered at the origin [S1, unofficial]. It folds 3D space into a fundamental domain using a sequence of reflections and rotations, distinguishing it from sibling primitives that rely on simpler axis-aligned reflections or 2D cross-section extrusions [S1, unofficial].

## How it works
### Inputs and Outputs
- **Input**: A 3D query point $p = (x, y, z)$.
- **Output**: The folded point $p'$ in the fundamental domain. The source returns this folded point directly; an explicit final distance formula from the folded point to the dodecahedron surface is not provided in the evidence [S1, unofficial]. The sign is negative inside and positive outside [G].

### Data Structures
The computation is stateless and operates on the input coordinates directly [G].

### Parameters
- **PHI**: The golden ratio, $\phi = \frac{1 + \sqrt{5}}{2} \approx 1.6180339887$.
- **sides**: The number of sides of the pentagonal faces, fixed at $5$ [S1, unofficial].
- **faceAngle**: The angle subtended by one side of the pentagon at the center of the face, $2\pi/5$ [S1, unofficial].
- **dihedral**: The dihedral angle between adjacent faces, $\arccos(\mathbf{v}_1 \cdot \mathbf{v}_2)$ [S1, unofficial].
- **halfDdihedral**: Half of the dihedral angle [S1, unofficial].

### Steps
1. **Define Basis Vectors**:
   Calculate two vectors that define the symmetry of the dodecahedron:
   $$ \mathbf{v}_1 = \text{normalize}(0, \phi, 1) $$
   $$ \mathbf{v}_2 = \text{normalize}(\phi, 1, 0) $$
   Compute the dihedral angle and its half:
   $$ \text{dihedral} = \arccos(\mathbf{v}_1 \cdot \mathbf{v}_2) $$
   $$ \text{halfDdihedral} = \text{dihedral} / 2 $$
   Compute the face angle:
   $$ \text{faceAngle} = 2\pi / 5 $$
2. **Fold Space**:
   Apply a specific sequence of reflections and rotations to map $p$ into the fundamental domain [S1, unofficial]. The operations are applied sequentially to the components of $p$:
   1. $p.z = |p.z|$
   2. Rotate $p$ in the $xz$-plane by $-\text{halfDdihedral}$ [S1, unofficial].
   3. Rotate $p$ in the $xy$-plane by $\text{faceAngle} / 4$ [S1, unofficial].
   4. $p.x = -|p.x|$
   5. Rotate $p$ in the $zy$-plane by $\text{halfDdihedral}$ [S1, unofficial].
   6. $p.y = -|p.y|$
   7. Rotate $p$ in the $zy$-plane by $-\text{halfDdihedral}$ [S1, unofficial].
   8. Rotate $p$ in the $xy$-plane by $\text{faceAngle}$ [S1, unofficial].
   9. Rotate $p$ in the $zy$-plane by $\text{halfDdihedral}$ [S1, unofficial].
   10. $p.y = -|p.y|$
   11. Rotate $p$ in the $zy$-plane by $-\text{halfDdihedral}$ [S1, unofficial].
   12. Rotate $p$ in the $xy$-plane by $\text{faceAngle}$ [S1, unofficial].
   13. Rotate $p$ in the $zy$-plane by $\text{halfDdihedral}$ [S1, unofficial].
   14. $p.y = -|p.y|$
   15. Rotate $p$ in the $zy$-plane by $-\text{halfDdihedral}$ [S1, unofficial].
   16. Rotate $p$ in the $xy$-plane by $\text{faceAngle}$ [S1, unofficial].
   17. Rotate $p$ in the $zy$-plane by $\text{halfDdihedral}$ [S1, unofficial].
   18. $p.y = -|p.y|$
   19. Rotate $p$ in the $zy$-plane by $-\text{halfDdihedral}$ [S1, unofficial].
   20. $p.z = -p.z$
   21. Apply polar modulo to the $yx$-components with `sides` = 5 [S1, unofficial]. This maps the point into a wedge of angle $2\pi/5$ [G].
   22. Reflect $p$ across the plane defined by normal $(-1, 0, 0)$ at distance 0 [S1, unofficial]. This effectively sets $p.x = -|p.x|$, ensuring the point is in the final canonical region [G].
3. **Return Folded Point**:
   Return the transformed point $p$. The source does not provide an explicit distance formula from the folded point to the dodecahedron surface [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dodecahedron_sdf(p):
    x, y, z = p[0], p[1], p[2]
    
    phi = 1.6180339887
    v1 = (0.0, phi, 1.0)
    v2 = (phi, 1.0, 0.0)
    len_v1 = math.sqrt(v1[0]**2 + v1[1]**2 + v1[2]**2)
    len_v2 = math.sqrt(v2[0]**2 + v2[1]**2 + v2[2]**2)
    v1 = (v1[0]/len_v1, v1[1]/len_v1, v1[2]/len_v1)
    v2 = (v2[0]/len_v2, v2[1]/len_v2, v2[2]/len_v2)
    
    dot_v = v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]
    dihedral = math.acos(dot_v)
    half_dihedral = dihedral / 2.0
    face_angle = 2.0 * math.pi / 5.0
    
    # 1. p.z = abs(p.z)
    z = abs(z)
    
    # 2. pR(p.xz, -halfDdihedral)
    cos_t = math.cos(-half_dihedral)
    sin_t = math.sin(-half_dihedral)
    x, z = x * cos_t - z * sin_t, x * sin_t + z * cos_t
    
    # 3. pR(p.xy, faceAngle/4)
    cos_t = math.cos(face_angle / 4.0)
    sin_t = math.sin(face_angle / 4.0)
    x, y = x * cos_t - y * sin_t, x * sin_t + y * cos_t
    
    # 4. p.x = -abs(p.x)
    x = -abs(x)
    
    # 5. pR(p.zy, halfDdihedral)
    cos_t = math.cos(half_dihedral)
    sin_t = math.sin(half_dihedral)
    z, y = z * cos_t - y * sin_t, z * sin_t + y * cos_t
    
    # 6. p.y = -abs(p.y)
    y = -abs(y)
    
    # 7. pR(p.zy, -halfDdihedral)
    cos_t = math.cos(-half_dihedral)
    sin_t = math.sin(-half_dihedral)
    z, y = z * cos_t - y * sin_t, z * sin_t + y * cos_t
    
    # 8. pR(p.xy, faceAngle)
    cos_t = math.cos(face_angle)
    sin_t = math.sin(face_angle)
    x, y = x * cos_t - y * sin_t, x * sin_t + y * cos_t
    
    # 9. pR(p.zy, halfDihedral)
    cos_t = math.cos(half_dihedral)
    sin_t = math.sin(half_dihedral)
    z, y = z * cos_t - y * sin_t, z * sin_t + y * cos_t
    
    # 10. p.y = -abs(p.y)
    y = -abs(y)
    
    # 11. pR(p.zy, -halfDihedral)
    cos_t = math.cos(-half_dihedral)
    sin_t = math.sin(-half_dihedral)
    z, y = z * cos_t - y * sin_t, z * sin_t + y * cos_t
    
    # 12. pR(p.xy, faceAngle)
    cos_t = math.cos(face_angle)
    sin_t = math.sin(face_angle)
    x, y = x * cos_t - y * sin_t, x * sin_t + y * cos_t
    
    # 13. pR(p.zy, halfDihedral)
    cos_t = math.cos(half_dihedral)
    sin_t = math.sin(half_dihedral)
    z, y = z * cos_t - y * sin_t, z * sin_t + y * cos_t
    
    # 14. p.y = -abs(p.y)
    y = -abs(y)
    
    # 15. pR(p.zy, -halfDihedral)
    cos_t = math.cos(-half_dihedral)
    sin_t = math.sin(-half_dihedral)
    z, y = z * cos_t - y * sin_t, z * sin_t + y * cos_t
    
    # 16. pR(p.xy, faceAngle)
    cos_t = math.cos(face_angle)
    sin_t = math.sin(face_angle)
    x, y = x * cos_t - y * sin_t, x * sin_t + y * cos_t
    
    # 17. pR(p.zy, halfDihedral)
    cos_t = math.cos(half_dihedral)
    sin_t = math.sin(half_dihedral)
    z, y = z * cos_t - y * sin_t, z * sin_t + y * cos_t
    
    # 18. p.y = -abs(p.y)
    y = -abs(y)
    
    # 19. pR(p.zy, -halfDihedral)
    cos_t = math.cos(-half_dihedral)
    sin_t = math.sin(-half_dihedral)
    z, y = z * cos_t - y * sin_t, z * sin_t + y * cos_t
    
    # 20. p.z = -p.z
    z = -z
    
    # 21. pModPolar(p.yx, sides)
    angle = math.atan2(y, x)
    if angle < 0:
        angle += 2.0 * math.pi
    angle = angle % (2.0 * math.pi / 5.0)
    r = math.sqrt(x*x + y*y)
    x = r * math.cos(angle)
    y = r * math.sin(angle)
    
    # 22. pReflect(p, (-1,0,0), 0)
    x = -x
    
    return (x, y, z)
```

## Subtopics

### Icosahedron Modulo
The Icosahedron Modulo method computes the signed distance to a regular icosahedron using a similar folding strategy with different symmetry parameters: `sides=3`, `faceAngle=2π/3`, and basis vectors $\mathbf{v}_1 = \text{normalize}(1,1,1)$ and $\mathbf{v}_2 = \text{normalize}(0,1,\phi+1)$ [S1, unofficial]. The folding sequence involves fewer rotations and reflections compared to the dodecahedron, reflecting the icosahedron's different symmetry group [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per query, as it involves a fixed number of arithmetic operations and trigonometric functions [G].
- **Memory Complexity**: $O(1)$, requiring only a few temporary variables [G].
- **Strengths**: Exact analytical distance, no mesh discretization errors, efficient for ray marching [G].
- **Limitations**: The folding sequence is complex and computationally expensive compared to simpler primitives like spheres or boxes [G]. The lack of an explicit final distance formula in the source requires careful implementation [S1, unofficial].
- **When to use**: When rendering a regular dodecahedron with high precision [G].
- **When not to use**: When performance is critical and an approximate distance is acceptable, or when the primitive is not a regular dodecahedron [G].

## Background
The method originates from the work of tdhooper in the `glsl-marching-cubes` repository, which provides GLSL implementations of various SDF primitives [S1, unofficial]. The approach is based on the mathematical property that the symmetry group of the dodecahedron can be used to fold space into a fundamental domain [S1, unofficial].

## Sources
[S1] tdhooper/glsl-marching-cubes, https://github.com/tdhooper/glsl-marching-cubes, fetched 2026-10-26 (unofficial)
