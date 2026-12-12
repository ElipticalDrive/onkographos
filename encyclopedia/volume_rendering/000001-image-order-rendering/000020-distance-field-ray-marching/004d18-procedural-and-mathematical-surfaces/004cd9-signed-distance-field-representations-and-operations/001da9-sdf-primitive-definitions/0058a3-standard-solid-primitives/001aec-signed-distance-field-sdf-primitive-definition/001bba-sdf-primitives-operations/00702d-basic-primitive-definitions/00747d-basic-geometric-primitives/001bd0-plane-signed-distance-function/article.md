# Plane Signed Distance Function

Also called: Plane SDF, Plane distance, Signed Distance Function (SDF) for Plane, Signed Plane, sdPlane

## Overview
The Plane Signed Distance Function (SDF) computes the Euclidean distance from a query point to an infinite plane defined by a unit normal vector and an offset [S1, S3, S5, unofficial]. It serves as a fundamental building block for procedural geometry in ray marching, providing a constant gradient that simplifies normal calculation [G]. Unlike bounded primitives such as the [Sphere Signed Distance Function](1237-sphere-signed-distance-function.md) or [Signed Box Distance Function](1092-signed-box-distance-function.md), the plane extends infinitely, making it ideal for ground planes, clipping boundaries, and constructive solid geometry (CSG) operations [S5, unofficial][S6].

## How it works
**Inputs and Outputs:**
- Input: Query point $\mathbf{p} \in \mathbb{R}^3$, plane normal $\mathbf{n} \in \mathbb{R}^3$ (unit length), and offset $h \in \mathbb{R}$ (or plane equation coefficients) [S1, S3, S5, unofficial].
- Output: Signed distance $d \in \mathbb{R}$ [S2, S3, unofficial].

**Data Structures:**
The plane is typically represented by:
1.  **Normal-Offset Form**: A unit normal vector $\mathbf{n}$ and a scalar offset $h$ [S1, S3, S5, unofficial].
2.  **Plane Equation Form**: A 4D vector $\mathbf{n}_{eq} = (n_x, n_y, n_z, n_w)$ where $\mathbf{n}_{xyz}$ is the normal and $n_w$ is the offset [S2, unofficial].

**Formula:**
The signed distance $d(\mathbf{p})$ is calculated as the projection of the point onto the normal, adjusted by the offset [S6]. Two common equivalent formulations exist:

1.  Using explicit normal and offset [S1, S3, S5, unofficial]:
    $$ d(\mathbf{p}) = \mathbf{p} \cdot \mathbf{n} + h $$
    Here, $h$ is the signed distance from the origin to the plane along the direction $-\mathbf{n}$ [S1, S5, unofficial]. If the plane passes through the origin, $h=0$ [G]. Note that some sources define the offset with a negative sign, yielding $d(\mathbf{p}) = \mathbf{p} \cdot \mathbf{n} - h$ [S5, unofficial].

2.  Using plane equation coefficients [S2, unofficial]:
    $$ d(\mathbf{p}) = \mathbf{n}_{xyz} \cdot \mathbf{p} + n_w $$
    where $\mathbf{n}_{eq} = (n_x, n_y, n_z, n_w)$ represents the plane equation $n_x x + n_y y + n_z z + n_w = 0$ [S2, unofficial].

3.  Using a point on the plane [S6]:
    If the plane is defined by a unit normal $\mathbf{n}$ and a point $\mathbf{r}$ on the plane, the offset is $h = -\mathbf{r} \cdot \mathbf{n}$ [S6]. Substituting this into the first formula yields:
    $$ d(\mathbf{p}) = \mathbf{p} \cdot \mathbf{n} - \mathbf{r} \cdot \mathbf{n} = (\mathbf{p} - \mathbf{r}) \cdot \mathbf{n} $$

**Parameters:**
- $\mathbf{n}$: Unit normal vector. Must be normalized for the distance to be correct [S2, unofficial][S6].
- $h$: Offset. Defines the relative placement of the plane with respect to the plane perpendicular to $\mathbf{n}$ intersecting the origin [S5, unofficial].
- $\mathbf{r}$: A point lying on the plane [S6].

**Steps:**
1.  Ensure the normal vector $\mathbf{n}$ is normalized. If using plane equation coefficients, normalize $\mathbf{n}_{xyz}$ [S2, unofficial].
2.  Compute the dot product of the query point $\mathbf{p}$ and the normal $\mathbf{n}$ [S1, S3, unofficial].
3.  Add the offset $h$ (or $n_w$) to the result [S1, S3, unofficial].
4.  Return the result as the signed distance [S2, S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def length(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def normalize(v):
    l = length(v)
    return (v[0]/l, v[1]/l, v[2]/l)

def is_normalized(v, eps=1e-6):
    return abs(length(v) - 1.0) < eps

def sd_plane(p, n, h):
    """Computes the signed distance from point p to a plane defined by unit normal n and offset h."""
    if not is_normalized(n):
        n = normalize(n)
    return dot(p, n) + h

def sphere_trace_plane(o, d, n, h, max_iter=64, eps=1e-6):
    """Sphere traces a ray against the plane SDF to find intersection distance t."""
    t = 0.0
    for _ in range(max_iter):
        p = (o[0] + t*d[0], o[1] + t*d[1], o[2] + t*d[2])
        dist = sd_plane(p, n, h)
        if abs(dist) < eps:
            break
        t += max(eps, dist)
    return t
```

**Edge Cases and Pitfalls:**
- **Unnormalized Normal**: If $\mathbf{n}$ is not normalized, the result is not the Euclidean distance but a scaled projection [S2, unofficial].
- **Sign Convention**: The sign of the distance depends on the direction of $\mathbf{n}$ [S2, S3, unofficial]. $d < 0$ implies the point is on the side opposite to the normal direction (inside the half-space defined by $-\mathbf{n}$), and $d > 0$ implies it is on the side of the normal [G]. Consistency with the rest of the scene's SDFs is required for CSG operations [Parent].
- **Infinite Extent**: The plane is infinite and does not have edges or corners [S3, unofficial][S6]. For bounded planes, other primitives or CSG intersections must be used [G].

## Subtopics

### [Plane Representation for Dual Contouring](8400-plane-representation-for-dual-contouring.md)
A geometric data structure used in dual contouring algorithms. It exposes the distance parameter and shortest distance vector calculation for iterative constraint solving, differing from the standard SDF by its explicit interface for constraint handling.

## Operating characteristics
- **Time Complexity**: $O(1)$ for SDF evaluation, as the calculation involves a single dot product and an addition [S1, S3, unofficial].
- **Memory Complexity**: $O(1)$, requiring storage for the normal vector (3 floats) and the offset (1 float), or 4 floats for the plane equation [G].
- **Strengths**: Extremely fast evaluation; constant gradient ($\nabla d = \mathbf{n}$) simplifies normal calculation for shading; numerically stable [G].
- **Limitations**: Represents an infinite surface; cannot represent bounded planar regions directly without CSG or other primitives [G].
- **When to use**: Ground planes, infinite clipping planes, background surfaces, and as a component in CSG operations (e.g., cutting other primitives) [S5, unofficial][S6].
- **When not to use**: When a bounded planar surface is required (use a box or triangle primitive instead) [G].

## Background
The plane SDF is one of the most basic implicit surface primitives [S6]. It appears in foundational ray marching literature, such as Hart's "Sphere Tracing: A Geometric Method for the Antialiased Ray Tracing of Implicit Surfaces" [S6], where it is used to demonstrate the simplicity of SDF evaluation. It is implemented in GLSL-based SDF libraries, such as the `sdPlane` function in marklundin/glsl-sdf-primitives [S2, unofficial], and is used in differentiable rendering frameworks [S1, S4, unofficial]. The formulation $f(\mathbf{x}) = \mathbf{x} \cdot \mathbf{n} - h$ is also cited in academic works on GPU ray marching of distance fields [S5, unofficial].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
[S3] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S4] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
[S5] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S6] Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces, http://graphics.cs.illinois.edu/sites/default/files/zeno.pdf, fetched 2026-10-29
