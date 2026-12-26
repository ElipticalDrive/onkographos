# Legolizer Subdivision

Also called: Subdivision Technique

## Overview
Legolizer Subdivision is a GPU-based iterative refinement strategy that subdivides a triangular mesh until all edge lengths are smaller than or equal to a user-defined cube size $r$ [S1]. It solves the problem of preparing boundary models for LEGOr (LEGO representation) voxelization by ensuring uniform sampling density required for watertight surface generation [S1]. It differs from static subdivision approaches by dynamically refining mesh topology based on geometric thresholds rather than fixed subdivision factors [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh $M$ consisting of vertices and triangles, and a scalar parameter $r$ representing the maximum allowed edge length (cube edge size) [S1].
*   **Output:** A refined triangle mesh where every edge length $|e| \le r$ [S1].

**Data Structures:**
*   **VBOs:** Two Vertex Buffer Objects, `vbo1` and `vbo2`, are used to store vertex data on the GPU [S1].

**Algorithm Steps:**
1.  Initialize two VBOs: `vbo1` and `vbo2` [S1].
2.  Upload the input mesh $M$ to `vbo1` [S1].
3.  Configure the graphics pipeline: set `vbo1` as the shader input and `vbo2` as the output target [S1].
4.  Enable the subdivision shader program [S1].
5.  Enter an iterative loop:
    a.  Draw the current input VBO, triggering the geometry shader to process triangles [S1].
    b.  Swap the roles of `vbo1` and `vbo2` (the output becomes the new input) [S1].
    c.  Check if the vertex count of the mesh changed during the draw call. The loop repeats as long as the vertex count changes, indicating further subdivision is needed [S1].
6.  Disable the subdivision shader [S1].
7.  Return the pointer to the VBO containing the final refined mesh (the last output buffer) [S1].

**Geometry Shader Logic:**
For each input triangle with vertices $v_1, v_2, v_3$, the geometry shader identifies edges with length greater than $r$ and applies one of four subdivision patterns [S1]:

1.  Identify the set of edges $e$ where $|e| > r$ [S1].
2.  If $|e| = 0$ (no edges exceed $r$):
    *   Emit the original triangle $v_1, v_2, v_3$ [S1].
3.  If $|e| = 1$ (one long edge $e_1$):
    *   Let $v_4, v_5$ be the endpoints of $e_1$ [S1].
    *   Compute $v_6$ as the midpoint of $e_1$ [S1].
    *   Let $v_7$ be the vertex opposite to $e_1$ [S1].
    *   Emit triangles $(v_4, v_6, v_7)$ and $(v_5, v_7, v_6)$ [S1].
4.  If $|e| = 2$ (two long edges $e_1, e_2$):
    *   Let $v_4$ be the vertex shared by $e_1$ and $e_2$ [S1].
    *   Let $v_5$ be the vertex of $e_1$ distinct from $v_4$ [S1].
    *   Let $v_6$ be the vertex of $e_2$ distinct from $v_4$ [S1].
    *   Compute $v_7$ as a new vertex on one half of $e_1$ [S1].
    *   Compute $v_8$ as a new vertex on one half of $e_2$ [S1].
    *   Emit triangles $(v_4, v_7, v_8)$, $(v_7, v_6, v_8)$, and $(v_5, v_6, v_7)$ [S1].
5.  If $|e| = 3$ (three long edges $e_1, e_2, e_3$):
    *   Compute $v_4, v_5, v_6$ as new vertices on halves of $e_1, e_2, e_3$ respectively [S1].
    *   Let $v_7$ be the vertex shared by $e_1$ and $e_2$ [S1].
    *   Let $v_8$ be the vertex shared by $e_2$ and $e_3$ [S1].
    *   Let $v_9$ be the vertex shared by $e_3$ and $e_1$ [S1].
    *   Emit triangles $(v_4, v_5, v_6)$, $(v_7, v_4, v_5)$, $(v_9, v_5, v_6)$, and $(v_8, v_6, v_4)$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def length(v):
    return math.sqrt(sum(c**2 for c in v))

def midpoint(a, b):
    return tuple((a[i] + b[i]) / 2.0 for i in range(len(a)))

def legolizer_subdivision(mesh_vertices, mesh_triangles, r):
    # 1. Create two VBOs
    vbo1 = list(mesh_vertices)
    vbo2 = []

    # 2. Send input mesh to vbo1
    # (vbo1 already contains mesh_vertices)

    # 4. Enable subdivision shader (simulated by loop)
    while True:
        # 5a. Draw input VBO, triggering geometry shader
        new_triangles = []
        new_vertices = set(vbo1)

        for v1, v2, v3 in mesh_triangles:
            edges = [(v1, v2), (v2, v3), (v3, v1)]
            long_edges = [e for e in edges if length(e[1] - e[0]) > r]
            count = len(long_edges)

            if count == 0:
                new_triangles.append((v1, v2, v3))
            elif count == 1:
                e1 = long_edges[0]
                v4, v5 = e1
                v6 = midpoint(e1[0], e1[1])
                v7 = [v for v in (v1, v2, v3) if v not in e1][0]
                new_triangles.append((v4, v6, v7))
                new_triangles.append((v5, v7, v6))
                new_vertices.update([v4, v5, v6, v7])
            elif count == 2:
                e1, e2 = long_edges
                v4 = [v for v in (v1, v2, v3) if v in e1 and v in e2][0]
                v5 = [v for v in e1 if v != v4][0]
                v6 = [v for v in e2 if v != v4][0]
                v7 = midpoint(e1[0], e1[1])
                v8 = midpoint(e2[0], e2[1])
                new_triangles.append((v4, v7, v8))
                new_triangles.append((v7, v6, v8))
                new_triangles.append((v5, v6, v7))
                new_vertices.update([v4, v5, v6, v7, v8])
            elif count == 3:
                e1, e2, e3 = long_edges
                v4 = midpoint(e1[0], e1[1])
                v5 = midpoint(e2[0], e2[1])
                v6 = midpoint(e3[0], e3[1])
                v7 = [v for v in (v1, v2, v3) if v in e1 and v in e2][0]
                v8 = [v for v in (v1, v2, v3) if v in e2 and v in e3][0]
                v9 = [v for v in (v1, v2, v3) if v in e3 and v in e1][0]
                new_triangles.append((v4, v5, v6))
                new_triangles.append((v7, v4, v5))
                new_triangles.append((v9, v5, v6))
                new_triangles.append((v8, v6, v4))
                new_vertices.update([v4, v5, v6, v7, v8, v9])

        mesh_triangles = new_triangles

        # 5c. Check if vertex count changed (fixed source typo: "does not change" -> "changes")
        if len(new_vertices) == len(vbo1):
            break

        # 5b. Swap input and output VBOs
        vbo1 = list(new_vertices)
        vbo2 = []

    # 9. Disable subdivision shader
    # 10. Return result from the last output buffer
    return vbo1, mesh_triangles
```

**Parameters:**
*   $r$: The cube edge size (resolution), determining the maximum allowed triangle edge length [S1].

**Edge Cases and Pitfalls:**
*   **GPU Read-Write Limitation:** GPUs cannot read from and write to the same buffer simultaneously in this context. This necessitates the use of two VBOs and swapping them between passes [S1].
*   **Watertightness:** The subdivision must ensure that at least one vertex of the input mesh lies inside each brick of the resulting LEGOr surface to guarantee a watertight model without holes [S1].
*   **Infinite Loops:** The loop condition relies on the vertex count changing. If the shader logic is flawed or $r$ is too small relative to floating-point precision, the loop may not terminate correctly or may produce degenerate geometry [G].

## Subtopics

### [Triangle Subdivision Voxelization](21090-triangle-subdivision-voxelization.md)
A rasterization technique that subdivides triangle edges based on grid resolution and accuracy, sampling points and interpolated normals across the triangle surface to populate a 3D voxel grid. It differs from GPU-based iterative subdivision strategies like Legolizer Subdivision by using a fixed, resolution-dependent subdivision factor rather than refining until edge lengths meet a specific threshold, making it suitable for direct CPU-side or simple shader-based voxel generation where uniform sampling density is prioritized over adaptive mesh refinement [G].

## Operating characteristics
*   **Time Complexity:** The number of passes depends on the initial edge lengths and the target resolution $r$. Each pass halves the longest edges (in the worst case of 3 long edges), leading to logarithmic convergence with respect to the initial edge length relative to $r$ [G].
*   **Memory Complexity:** Requires storage for two full copies of the vertex buffer on the GPU [S1].
*   **Strengths:** Fully GPU-accelerated; adaptive refinement ensures no unnecessary subdivision for small triangles; guarantees edge length constraints for uniform voxelization [S1].
*   **Limitations:** Requires multiple draw calls and buffer swaps; dependent on GPU geometry shader support; cannot easily be implemented on CPU without significant performance penalty due to lack of parallelism [S1].
*   **When to use:** When generating LEGOr representations or other voxel-based models from boundary meshes where strict edge length constraints are required for watertightness and uniform sampling [S1].
*   **When not to use:** When CPU-only processing is required or when fixed-resolution sampling is sufficient and adaptive refinement overhead is unjustified [G].

## Background
The Legolizer Subdivision technique was introduced as part of the Legolizer system, a real-time system for modeling and rendering LEGO representations of boundary models [S1]. The method was developed to address the specific geometric requirements of creating watertight LEGO structures from 3D meshes, requiring a subdivision process that respects a discrete cube size parameter [S1].

## Sources
[S1] Legolizer: A Real-Time System for Modeling and Rendering LEGO Representations of Boundary Models, https://doi.org/10.1109/sibgrapi.2009.18, fetched 2026-11-02
