# 4D Tetrahedron Slicing (Geometry Shader)

Also called: Adjacency Primitive Slicing, gl4d Method

## Overview
A GPU-based method to compute the 3D cross-section of a 4D tetrahedron against a slicing hyperplane using the Geometry Shader [S1, unofficial]. It outputs 0, 1, or 2 triangles representing the intersection [S1, unofficial]. It sets itself apart from its sibling [4D Tetrahedron Slicing (Vertex Shader)](19631-4d-tetrahedron-slicing-vertex-shader.md) by using adjacency primitives to pass all four vertices simultaneously, avoiding the data replication required by the Vertex Shader method, at the cost of requiring Geometry Shader support [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 4D tetrahedron defined by four vertices $V_0, V_1, V_2, V_3$ in 4D space $(x, y, z, w)$ [S1, unofficial]. The slicing hyperplane is defined by a 4D normal vector $\mathbf{n}$ and a scalar distance $d$ from the origin, such that a point $\mathbf{p}$ satisfies $\mathbf{p} \cdot \mathbf{n} = d$ [G]. The input primitive type is an adjacency primitive (e.g., `gl_lines_adjacency` or equivalent) that allows passing all four vertices to the Geometry Shader in one invocation [S1, unofficial].
*   **Output:** A stream of 3D triangles (0, 1, or 2 triangles) representing the intersection of the tetrahedron with the slicing hyperplane [S1, unofficial].

**Data Structures:**
*   **Vertex Data:** Each vertex is a 4D vector [S1, unofficial]. In the context of the adjacency primitive, the geometry shader receives an array of four 4D vertices [S1, unofficial].
*   **Slicing Plane:** Defined by a 4D normal vector $\mathbf{n} = (n_x, n_y, n_z, n_w)$ and scalar $d$ [G].

**Steps:**
1.  **Receive Vertices:** The Geometry Shader receives the four vertices of the tetrahedron via the adjacency primitive input [S1, unofficial].
2.  **Evaluate Plane Side:** For each vertex $V_i$ ($i \in \{0, 1, 2, 3\}$), compute the signed distance to the slicing hyperplane:
    $$
    h_i = V_i \cdot \mathbf{n} - d
    $$
    Determine the side of the plane for each vertex: positive ($h_i > 0$), negative ($h_i < 0$), or on the plane ($h_i = 0$) [S1, unofficial].
3.  **Determine Intersection Type:** Count the number of vertices on each side of the plane [S1, unofficial]. If all vertices are on the same side (or on the plane), the intersection is empty (0 triangles) [S1, unofficial]. If exactly one vertex is on one side and three are on the other, the intersection is a triangle [S1, unofficial]. If exactly two vertices are on one side and two are on the other, the intersection is a quadrilateral, which is decomposed into two triangles [S1, unofficial].
4.  **Compute Intersection Points:** For each edge of the tetrahedron connecting vertices $V_i$ and $V_j$ where $h_i$ and $h_j$ have opposite signs (or one is zero), compute the intersection point $P_{ij}$ on the slicing hyperplane [S1, unofficial]. The intersection point lies on the line segment between $V_i$ and $V_j$:
    $$
    P_{ij} = V_i + \frac{-h_i}{h_j - h_i} (V_j - V_i)
    $$
    The resulting point $P_{ij}$ is a 4D point, but the cross-section is a 3D object embedded in 4D space [G]. To render it, the 4D coordinates are projected to 3D coordinates by dropping the $w$ component [G].
5.  **Output Triangles:** Order the intersection points consistently (e.g., counter-clockwise when viewed from the normal direction) to support back-face culling [S1, unofficial]. Output the three intersection points as a single triangle for the triangle case, or the four intersection points as two triangles for the quadrilateral case [S1, unofficial]. Output 0 triangles for the empty case [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_cross_section(vertices, plane_normal, plane_dist, epsilon=1e-6):
    # vertices: list of 4 tuples/lists of 4 floats (x,y,z,w)
    # plane_normal: tuple/list of 4 floats
    # plane_dist: float
    # Returns: list of triangles, each triangle is a list of 3 3D tuples (x,y,z)

    # Step 1: Evaluate signed distances
    h = [v[0]*plane_normal[0] + v[1]*plane_normal[1] + v[2]*plane_normal[2] + v[3]*plane_normal[3] - plane_dist for v in vertices]

    # Step 2: Find intersection points on edges
    edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
    intersections = []
    for i, j in edges:
        # Check if edge crosses plane or touches it at exactly one endpoint
        crosses = (h[i] > epsilon and h[j] < -epsilon) or (h[i] < -epsilon and h[j] > epsilon)
        touches_i = (abs(h[i]) <= epsilon and h[j] > epsilon)
        touches_j = (h[i] > epsilon and abs(h[j]) <= epsilon)
        if crosses or touches_i or touches_j:
            denom = h[j] - h[i]
            if abs(denom) < epsilon:
                continue
            t = -h[i] / denom
            # Interpolate 4D point
            p4 = [vertices[i][k] + t * (vertices[j][k] - vertices[i][k]) for k in range(4)]
            # Project to 3D by dropping w component [G]
            p3 = (p4[0], p4[1], p4[2])
            # Avoid duplicate points when a vertex lies exactly on the plane
            if not any(math.isclose(p3[k], q[k], abs_tol=epsilon) for k in range(3) for q in intersections):
                intersections.append(p3)

    # Step 3: Output based on intersection count
    if len(intersections) == 0:
        return []
    elif len(intersections) == 3:
        # Triangle case: return as single triangle with consistent winding [G]
        return [intersections]
    elif len(intersections) == 4:
        # Quadrilateral case: sort points angularly around centroid to form convex quad [G]
        centroid = (sum(p[0] for p in intersections)/4, sum(p[1] for p in intersections)/4, sum(p[2] for p in intersections)/4)
        def angle(p):
            dx, dy = p[0] - centroid[0], p[1] - centroid[1]
            return math.atan2(dy, dx)
        intersections.sort(key=angle)
        # Fan triangulate from first vertex to ensure consistent winding [G]
        return [intersections[:3], [intersections[0], intersections[2], intersections[3]]]
    else:
        return []
```

**Parameters:**
*   `plane_normal`: The normal vector of the slicing hyperplane [G].
*   `plane_dist`: The distance of the hyperplane from the origin [G].
*   `epsilon`: A small value for floating-point comparisons to handle vertices on the plane [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point errors may cause vertices to be incorrectly classified as being on one side or the other, leading to incorrect intersection points or missing intersections [G]. Use a small epsilon for comparisons [G].
*   **Degenerate Input:** If the tetrahedron is degenerate (e.g., all vertices are coplanar or coincident), the intersection may be degenerate (a line or point) [G]. The method should handle these cases gracefully, potentially outputting no triangles or handling them as special cases [G].
*   **Back-face Culling:** The Geometry Shader can perform back-face culling based on vertex order [S1, unofficial]. Ensure the output triangles have consistent winding (e.g., counter-clockwise) to support this [S1, unofficial].

## Subtopics

### [4D Tetrahedron Slicing (Vertex Shader)](19631-4d-tetrahedron-slicing-vertex-shader.md)
A GPU-based method to compute the 3D cross-section of a 4D tetrahedron against a slicing hyperplane using the Vertex Shader. It outputs 0, 1, or 2 triangles representing the intersection. It sets itself apart from its sibling [4D Tetrahedron Slicing (Geometry Shader)](19630-4d-tetrahedron-slicing-geometry-shader.md) by replicating vertex data four times to drive parallel computation in the Vertex Shader, at the cost of increased conditional branching.

### [4D Tetrahedron Slicing (Vertex Shader)](19631-4d-tetrahedron-slicing-vertex-shader.md)
A method using Compute Shaders to calculate 4D tetrahedron cross-sections in parallel, writing results to a large buffer. It is used by the Tesserxel engine and supported by WebGPU. Each work item processes one tetrahedron, calculates its intersection with the slicing plane, and determines the resulting 3D vertices (0-2 triangles). The resulting triangle vertices are written into a large output array. To handle concurrent writes from multiple compute units without data races, an atomic integer variable tracks the next free index in the array. The atomic operation locks the index, increments it, and unlocks it, ensuring each compute unit writes to a unique location. The filled array is passed to the standard Vertex Shader for rendering. Unlike the Geometry Shader method, this approach does not require Geometry Shader support and works on WebGPU, but requires managing a large buffer and atomic operations.

## Operating characteristics
*   **Time Complexity:** The computation per tetrahedron is constant time, as it involves a fixed number of arithmetic operations and comparisons [S1, unofficial].
*   **Memory Complexity:** Minimal additional memory is required per tetrahedron, as the Geometry Shader processes vertices in place [S1, unofficial].
*   **Performance:** Performance depends on the GPU's Geometry Shader support and efficiency [S1, unofficial]. On desktop GPUs, Geometry Shaders are generally supported and efficient, while on mobile GPUs they may have low performance or be unsupported [S1, unofficial].
*   **Strengths:** Avoids data replication of vertex data compared to the Vertex Shader method [S1, unofficial].
*   **Limitations:** Not supported on all mobile GPUs, WebGL, or WebGPU [S1, unofficial].
*   **When to Use:** When running on desktop GPUs with robust Geometry Shader support [S1, unofficial].
*   **When Not to Use:** When targeting mobile devices, WebGL, or WebGPU, or when Geometry Shader performance is known to be poor on the target hardware [S1, unofficial].

## Background
This method was developed as part of the gl4d four-dimensional graphics rendering library [S1, unofficial]. It leverages the Geometry Shader stage of the GPU pipeline, which was designed to allow programmers to output arbitrary primitives, making it suitable for computing cross-sections of 4D objects [S1, unofficial].

## Sources
[S1] 四维计算机图形学：渲染篇, https://wxyhly.github.io/archives/cg4d/, fetched 2026-10-30 (unofficial)
