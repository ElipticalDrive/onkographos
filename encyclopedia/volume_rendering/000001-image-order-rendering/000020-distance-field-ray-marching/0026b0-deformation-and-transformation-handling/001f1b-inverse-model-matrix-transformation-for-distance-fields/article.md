# Inverse Model Matrix Transformation for Distance Fields

Also called: Inverse Transformation for Rotation/Translation, SDF Model Transformations, Transforming SDFs, Transforming SDFs via Inverse Matrix

## Overview
This method applies rigid transformations (rotation and translation) to Signed Distance Field (SDF) primitives during ray marching by evaluating the base distance function in the primitive's local coordinate space rather than world space [S1, S2, unofficial]. It enables animating or positioning individual scene objects without modifying the underlying geometric definitions or voxel grids [S1, S2, unofficial]. Unlike approaches that modify geometry data, this technique transforms the query point using the inverse of the object's model matrix [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{p}$ in world/camera space; a $4 \times 4$ inverse model matrix $M^{-1}$ representing the object's transformation (Translation, Rotation, Scale) [S2, unofficial].
*   **Output:** The signed distance value $d$ at point $\mathbf{p}$ for the transformed object [S1, S2, unofficial].

**Data Structures:**
*   **Inverse Model Matrix ($M^{-1}$):** A $4 \times 4$ homogeneous transformation matrix. In implementation, this is typically passed as a uniform variable to the shader or kernel [S2, unofficial]. The matrix encodes rotation, translation, and uniform scaling [S2, unofficial].

**Steps:**
1.  **Construct Model Matrix:** On the host side (e.g., CPU/scripting environment), construct the model matrix $M$ for the object using its current translation $\mathbf{t}$, rotation quaternion $\mathbf{q}$, and scale $s$ [S2, unofficial].
2.  **Compute Inverse:** Calculate the inverse of the model matrix $M^{-1}$ [S2, unofficial].
3.  **Transform Point:** In the distance evaluation function, transform the world-space query point $\mathbf{p}$ into the local space $\mathbf{q}$ by multiplying $\mathbf{p}$ (homogenized to $\mathbf{p}' = [\mathbf{p}, 1]^T$) by $M^{-1}$ [S2, unofficial]:
    $$ \mathbf{q} = M^{-1} \begin{bmatrix} \mathbf{p} \\ 1 \end{bmatrix} $$
    The resulting local point is $\mathbf{q}_{xyz}$ [S2, unofficial].
4.  **Evaluate Base SDF:** Pass $\mathbf{q}_{xyz}$ to the base, untransformed SDF function $f_{base}$ [S1, S2, unofficial]:
    $$ d = f_{base}(\mathbf{q}_{xyz}) $$
5.  **Handle Scaling:** If the model matrix includes uniform scaling by factor $s$, the distance value must be scaled to preserve the Euclidean distance property [S1, unofficial]:
    $$ d_{final} = s \cdot d $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def transform_point(p, inv_model_matrix):
    """Transforms a world-space point p using a 4x4 inverse model matrix."""
    x, y, z = p
    # Homogeneous multiplication: q = M_inv * [x, y, z, 1]^T
    qx = inv_model_matrix[0][0]*x + inv_model_matrix[0][1]*y + inv_model_matrix[0][2]*z + inv_model_matrix[0][3]
    qy = inv_model_matrix[1][0]*x + inv_model_matrix[1][1]*y + inv_model_matrix[1][2]*z + inv_model_matrix[1][3]
    qz = inv_model_matrix[2][0]*x + inv_model_matrix[2][1]*y + inv_model_matrix[2][2]*z + inv_model_matrix[2][3]
    return (qx, qy, qz)

def sphere_sdf(p):
    """Base SDF for a unit sphere at the origin."""
    return math.sqrt(p[0]**2 + p[1]**2 + p[2]**2) - 1.0

def ray_march(origin, direction, inv_model_matrix, scale_factor=1.0, max_steps=100, max_dist=100.0, epsilon=1e-4):
    """Standard SDF ray marcher using the inverse model matrix transformation."""
    t = 0.0
    for _ in range(max_steps):
        p = (origin[0] + direction[0]*t, origin[1] + direction[1]*t, origin[2] + direction[2]*t)
        q = transform_point(p, inv_model_matrix)
        dist = sphere_sdf(q)
        dist *= scale_factor
        if abs(dist) < epsilon:
            return t
        step = max(dist, epsilon)
        t += step
        if t > max_dist:
            return float('inf')
    return float('inf')
```

**Parameters:**
*   `_MatTorus_InvModel` (or generic `M_inv`): A uniform $4 \times 4$ matrix representing the inverse model transformation [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Homogeneous Coordinates:** Ensure the point is treated as a position ($w=1$) when multiplying by the transformation matrix, not a direction ($w=0$), to correctly apply translation [S2, unofficial].
*   **Non-Uniform Scaling:** Non-uniform scaling distorts the distance field metric and is generally avoided in standard SDF ray marching [G].

## Subtopics

### [Inverse Viewing Transformations for Volumes](2390-inverse-viewing-transformations-for-volumes.md)
Applies the inverse transform to the entire viewing ray system (camera, lights) rather than individual sample points, reducing complexity for large volumetric datasets.

### [Motion-Compensated Block Warping](4613-motion-compensated-block-warping.md)
Estimates rigid transforms per-block for temporal compression of TSDFs, minimizing prediction error between frames.

### [Mesh Transformation via Embree RTC](5669-mesh-transformation-via-embree-rtc.md)
Uses Embree's ray tracing kernel to handle mesh transformations, distinct from SDF evaluation.

### [Incremental Scaling Algorithm](7792-incremental-scaling-algorithm.md)
Handles scaling in distance fields through incremental adjustments.

### [Per-fragment Deformation Evaluation](9846-per-fragment-deformation-evaluation.md)
Evaluates deformations directly on fragments, potentially using vertex data.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample point evaluation, as it involves a single matrix-vector multiplication and one base SDF call [S1, S2, unofficial].
*   **Memory Complexity:** $O(1)$ additional memory for the inverse matrix uniform [S2, unofficial].
*   **Strengths:** Simple to implement; allows independent animation of scene parts; preserves the static nature of base SDF definitions [S1, S2, unofficial].
*   **Limitations:** Only supports rigid transformations (rotation, translation) and uniform scaling effectively [S1, S2, unofficial].
*   **When to use:** Ideal for animating rigid objects in SDF scenes [S1, S2, unofficial].
*   **When not to use:** For non-rigid deformations or non-uniform scaling where metric preservation is critical [S1, unofficial].

## Background
The technique originates from the foundational principles of ray marching and Signed Distance Functions, popularized by tutorials such as those by Jamie Wong and Adrian Booth [S1, S2, unofficial]. It is a standard practice in real-time graphics and procedural modeling to decouple geometry definition from scene layout [S1, S2, unofficial].

## Sources
[S1] Ray Marching and Signed Distance Functions, http://jamie-wong.com/2016/07/15/ray-marching-signed-distance-functions/, fetched 2026-10-26 (unofficial)
[S2] Raymarching Distance Fields: Concepts and Implementation ..., https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
