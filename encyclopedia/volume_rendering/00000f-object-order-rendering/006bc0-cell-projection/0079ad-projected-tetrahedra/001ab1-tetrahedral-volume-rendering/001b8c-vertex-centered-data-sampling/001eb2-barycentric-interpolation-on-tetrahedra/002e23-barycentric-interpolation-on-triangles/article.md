# Barycentric Interpolation on Triangles

Also called: Barycentric Interpolation of Mesh Attributes, Barycentric weighting, Smooth interpolation, smoothColor, smoothNormal, smoothUV

## Overview
Barycentric interpolation on triangles computes vertex attributes (normals, colors, UVs) at a ray-mesh intersection point using barycentric coordinates derived from the hit [S3, unofficial]. It provides $C^0$ continuous linear interpolation across the triangle surface, distinguishing it from higher-order methods like [Clough–Tocher Bézier Patch Interpolation](9134-clough-tocher-b-zier-patch-interpolation.md) which guarantee $C^1$ continuity [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray-mesh intersection hit record containing the primitive ID (`triID`) and barycentric coordinates ($u, v$) [S1, unofficial]. A mesh data structure providing access to vertex attributes indexed by vertex ID [S1, unofficial].
*   **Output:** The interpolated attribute value $A$ at the intersection point.

**Data Structures:**
The method assumes a mesh structure where `mesh.triangles()` returns an array of triangle definitions, each containing three vertex indices (`tri[0]`, `tri[1]`, `tri[2]`), and vertex attributes are stored in arrays indexed by vertex ID [S1, unofficial].

**Steps:**
1.  **Retrieve Vertex Indices:** Access the triangle definition using the primitive ID from the hit record: `tri = mesh.triangles()[hit.primitive().triID]` [S1, unofficial].
2.  **Extract Barycentric Coordinates:** Get the $u$ and $v$ coordinates from the hit record: `u = hit.barycentricCoord().u`, `v = hit.barycentricCoord().v` [S1, S2, S3, unofficial].
3.  **Compute Third Coordinate:** Calculate the third barycentric coordinate $w$ using the constraint $u + v + w = 1$:
    $$ w = 1.0 - u - v $$
4.  **Clamp for Precision:** Clamp $w$ to the range $[0.0, 1.0]$ to handle floating-point precision errors that may cause $w$ to slightly exceed valid barycentric bounds [S1, S2, S3, unofficial].
    $$ w = \max(0.0, \min(1.0, w)) $$
5.  **Interpolate Attribute:** Compute the weighted sum of the vertex attributes:
    $$ A = w \cdot A_0 + u \cdot A_1 + v \cdot A_2 $$
    where $A_0, A_1, A_2$ are the attributes at vertices `tri[0]`, `tri[1]`, and `tri[2]` respectively [S1, S2, S3, unofficial].
6.  **Normalize Normals (Optional):** If the attribute being interpolated is a normal vector, normalize the resulting vector to ensure unit length [S2, S3, unofficial].

**Formula:**
$$ A = w \cdot A_0 + u \cdot A_1 + v \cdot A_2, \quad \text{where } w = 1 - u - v \text{ clamped to } [0, 1] \text{ [S1, S2, S3, unofficial].} $$
For normals, the result is normalized:
$$ \hat{N} = \frac{w \cdot N_0 + u \cdot N_1 + v \cdot N_2}{\|w \cdot N_0 + u \cdot N_1 + v \cdot N_2\|} \text{ [S1, unofficial].} $$

**Parameters:**
*   `u` (float): Barycentric $u$ coordinate from the ray hit [S2, unofficial].
*   `v` (float): Barycentric $v$ coordinate from the ray hit [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Floating-Point Precision:** Due to floating-point arithmetic, $u + v$ may slightly exceed 1.0, resulting in a negative $w$. Explicit clamping to $[0, 1]$ is required to prevent invalid interpolation weights [S1, S2, S3, unofficial].
*   **Missing Attributes:** If the mesh lacks the requested attribute (normals, colors, or UVs), the function logs an error and returns undefined behavior or fails gracefully depending on the caller [S1, unofficial].
*   **Normal Interpolation:** Linear interpolation of normals produces non-unit vectors, requiring normalization for correct lighting calculations [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def barycentric_interpolate_triangle(hit, mesh, attr_type):
    # 1. Retrieve triangle vertex indices
    tri_id = hit.primitive().triID
    tri = mesh.triangles()[tri_id]
    
    # 2. Extract barycentric coordinates
    u = hit.barycentricCoord().u
    v = hit.barycentricCoord().v
    
    # 3. Compute w
    w = 1.0 - u - v
    
    # 4. Clamp w to [0.0, 1.0] to handle floating-point precision errors
    w = max(0.0, min(1.0, w))
    
    # 5. Retrieve vertex attributes
    attr0 = mesh.get_vertex_attribute(tri[0], attr_type)
    attr1 = mesh.get_vertex_attribute(tri[1], attr_type)
    attr2 = mesh.get_vertex_attribute(tri[2], attr_type)
    
    # 6. Compute weighted sum
    result = w * attr0 + u * attr1 + v * attr2
    
    # 7. Normalize if normal
    if attr_type == 'normal':
        result = result / math.sqrt(sum(c * c for c in result))
        
    return result
```

## Subtopics

### [Clough–Tocher Bézier Patch Interpolation](9134-clough-tocher-b-zier-patch-interpolation.md)
Replaces standard linear barycentric interpolation with a cubic Bézier patch construction to interpolate feature values and gradients over a triangle. It solves the problem of visible seam artifacts and high-frequency noise that arise from gradient discontinuities ($C^0$ continuity) across triangle edges in fully opaque meshes. Unlike its sibling [Component-wise Tensor Interpolation](12137-component-wise-tensor-interpolation.md), which may handle tensor fields or different continuity requirements, this method specifically guarantees $C^1$ continuity everywhere and $C^\infty$ within each triangle by utilizing vertex gradients to define 10 Bézier control points.

### [Component-wise Tensor Interpolation](12137-component-wise-tensor-interpolation.md)
Reconstructs second-order tensor fields at arbitrary points within a discretized domain by treating the tensor as a linear combination of surrounding edge tensors. It solves the problem of orientation ambiguities and non-unit vector issues that arise when interpolating derived quantities like eigenvectors directly. Unlike interpolating raw MRI data, which is computationally enormous, or interpolating eigenvectors, which suffers from orientation discontinuities, this method preserves tensor symmetry and reduces computational effort by operating on tensor components directly.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per intersection, involving a constant number of arithmetic operations and array lookups [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Extremely fast, simple to implement, and numerically stable with clamping.
*   **Limitations:** Only provides $C^0$ continuity. Normals interpolated linearly are not accurate representations of the true surface normal, leading to shading artifacts if vertex normals are not pre-computed [G]. It does not preserve gradients.
*   **When to Use:** Standard rendering pipelines, basic ray tracing, and texture coordinate mapping where performance is prioritized over geometric smoothness [G].
*   **When Not to Use:** When $C^1$ continuity is required for smooth shading (use Bézier patches), or when interpolating tensor fields (use component-wise tensor interpolation) [G].

## Background

## Sources
[S1] 3DGS-FLoD/flod, https://github.com/3DGS-FLoD/flod, fetched 2026-10-27 (unofficial)
[S2] whoiszzj/FDS-GS, https://github.com/whoiszzj/FDS-GS, fetched 2026-10-27 (unofficial)
[S3] whu-lyh/flod, https://github.com/whu-lyh/flod, fetched 2026-10-27 (unofficial)
