# 4D Cell Complex Slicing

Also called: 4D Polytope Slicing, Hierarchical Slicing

## Overview
4D Cell Complex Slicing is a method for extracting the 3D cross-section of a four-dimensional object represented as a Cell Complex (CW-Complex) against a slicing hyperplane [S1, unofficial]. It solves the problem of rendering 4D volumes by reducing the primitive count compared to full tetrahedralization, as it processes polytopes directly rather than decomposing them into tetrahedra first [S1, unofficial]. It sets itself apart from its siblings by maintaining a hierarchical structure of vertices, edges, faces, and cells, avoiding the overhead of generating intermediate tetrahedral meshes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 4D Cell Complex defined by vertices, edges, faces, and cells, and a 4D slicing hyperplane $H$ [S1, unofficial].
*   **Output:** A 3D Cell Complex representing the cross-section, consisting of new vertices, edges, and faces [S1, unofficial].

**Data Structures:**
The complex is stored hierarchically [S1, unofficial]:
1.  **Vertices:** An array of 4D coordinate vectors [S1, unofficial].
2.  **Edges:** An array of pairs of indices referencing vertices [S1, unofficial].
3.  **Faces:** An array of lists of indices referencing edges [S1, unofficial].
4.  **Cells:** An array of lists of indices referencing faces [S1, unofficial].

**Algorithm Steps:**
The algorithm proceeds sequentially from lower to higher dimensions [S1, unofficial]:

1.  **Vertex Classification:** Check all vertices against the slicing hyperplane to determine which side they lie on [S1, unofficial].
2.  **Edge Intersection:** For each edge, check if its endpoints are on opposite sides of the plane [S1, unofficial]. If so, calculate the intersection point coordinate [S1, unofficial].
3.  **Face Slicing:** For each face, check if its edges produced intersection points in the previous step [S1, unofficial]. If yes, connect these points to form the edges of the cross-section face [S1, unofficial].
4.  **Cell Slicing:** For each cell, check if its faces produced intersection lines in the previous step [S1, unofficial]. If yes, connect these lines to form the faces of the cross-section cell [S1, unofficial]. Cells whose boundaries were not intersected are ignored [S1, unofficial].
5.  **Triangulation:** After slicing, triangulate non-triangular faces of the cross-section [S1, unofficial]. For convex shapes, select one vertex and connect it to all non-adjacent vertices to triangulate [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def slice_cell_complex(complex, hyperplane_normal, hyperplane_dist):
    """
    Slices a 4D Cell Complex against a 4D hyperplane n·x + d = 0.
    Returns a 3D Cell Complex representing the cross-section.
    """
    # Step 1: Vertex Classification
    vertex_signs = [dot(hyperplane_normal, v) + hyperplane_dist for v in complex.vertices]
    
    # Step 2: Edge Intersection
    new_vertices = []
    edge_intersections = {}
    for i, edge in enumerate(complex.edges):
        v0, v1 = complex.vertices[edge[0]], complex.vertices[edge[1]]
        s0, s1 = vertex_signs[edge[0]], vertex_signs[edge[1]]
        if s0 * s1 <= 0:
            denom = s1 - s0
            if abs(denom) > 1e-9:
                t = -s0 / denom
                p = [v0[j] + t * (v1[j] - v0[j]) for j in range(len(v0))]
                new_vertices.append(p)
                edge_intersections[i] = [p]
            else:
                edge_intersections[i] = [v0]
                
    # Step 3: Face Slicing
    new_faces = []
    face_edges = {}
    for i, face in enumerate(complex.faces):
        points = []
        for edge_idx in face:
            if edge_idx in edge_intersections:
                points.extend(edge_intersections[edge_idx])
        if len(points) >= 2:
            # Points must be ordered along the face boundary [G]
            ordered_points = sort_polygon_boundary(points, hyperplane_normal)
            new_faces.append(ordered_points)
            face_edges[i] = ordered_points
            
    # Step 4: Cell Slicing
    new_cells = []
    for i, cell in enumerate(complex.cells):
        intersecting_faces = []
        for face_idx in cell:
            if face_idx in face_edges:
                intersecting_faces.append(face_edges[face_idx])
        if intersecting_faces:
            new_cells.append(intersecting_faces)
            
    # Step 5: Triangulation
    triangulated_faces = []
    for face in new_faces:
        if len(face) < 3:
            continue
        if len(face) == 3:
            triangulated_faces.append(face)
        else:
            # Fan triangulation from first vertex for convex shapes [S1, unofficial]
            v0 = face[0]
            for k in range(1, len(face) - 1):
                triangulated_faces.append([v0, face[k], face[k+1]])
                
    return {'vertices': new_vertices, 'faces': triangulated_faces, 'cells': new_cells}

def sort_polygon_boundary(points, normal):
    # Project points to 2D plane basis and sort by angle around centroid [G]
    centroid = [sum(p[j] for p in points) / len(points) for j in range(4)]
    u, v = find_orthonormal_basis(normal)
    projected = []
    for p in points:
        proj = [p[j] - dot(p, normal) * normal[j] for j in range(4)]
        x = dot(proj, u)
        y = dot(proj, v)
        projected.append((atan2(y, x), p))
    projected.sort()
    return [pt[1] for pt in projected]

def find_orthonormal_basis(n):
    # Find two orthonormal vectors perpendicular to n using Gram-Schmidt [G]
    u = [1, 0, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0, 0]
    u = [u[j] - dot(u, n) * n[j] for j in range(4)]
    u_norm = sqrt(sum(x*x for x in u))
    u = [x/u_norm for x in u]
    v = [1, 0, 0, 0] if abs(n[1]) < 0.9 else [0, 1, 0, 0]
    v = [v[j] - dot(v, n) * n[j] - dot(v, u) * u[j] for j in range(4)]
    v_norm = sqrt(sum(x*x for x in v))
    v = [x/v_norm for x in v]
    return u, v

def dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))

def sqrt(x):
    return x ** 0.5

def atan2(y, x):
    import math
    return math.atan2(y, x)
```

**Parameters:**
*   **Hyperplane:** Defined by a 4D normal vector and a scalar distance [S1, unofficial].
*   **Convexity:** The algorithm assumes convexity [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-convex Objects:** If the object is non-convex, an edge might intersect the plane at more than two points, creating 'illegal' edges with more than two endpoints, breaking the algorithm [S1, unofficial].
*   **Parallelization:** The algorithm is sequential (vertices $\to$ edges $\to$ faces $\to$ cells) and difficult to parallelize efficiently due to varying boundary counts per face/cell [S1, unofficial]. It is best suited for CPU execution [S1, unofficial].
*   **Texture Coordinates:** The data structure does not natively store texture coordinates; rendering engines like Tesserxel convert the complex to tetrahedra to handle texture mapping [S1, unofficial].

## Subtopics

### [4D Tetrahedron Slicing (Geometry Shader)](19630-4d-tetrahedron-slicing-geometry-shader.md)
A GPU-based method to compute the 3D cross-section of a 4D tetrahedron against a slicing hyperplane using the Geometry Shader. It outputs 0, 1, or 2 triangles representing the intersection. It sets itself apart from its sibling [4D Tetrahedron Slicing (Vertex Shader)](19631-4d-tetrahedron-slicing-vertex-shader.md) by using adjacency primitives to pass all four vertices simultaneously, avoiding the data replication required by the Vertex Shader method, at the cost of requiring Geometry Shader support.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of vertices, edges, faces, and cells, but with significant constant factors due to the sequential nature of the algorithm [S1, unofficial].
*   **Memory Complexity:** Proportional to the size of the Cell Complex [S1, unofficial].
*   **Performance:** The algorithm is efficient for objects with few faces, such as regular polytopes (e.g., hypercubes, hyperspheres approximated by polytopes) [S1, unofficial]. It is not suitable for highly complex, non-convex meshes [S1, unofficial].
*   **Strengths:** Reduces primitive count compared to tetrahedralization; intuitive hierarchical structure [S1, unofficial].
*   **Limitations:** Requires convexity; difficult to parallelize; no native texture support; CPU-bound [S1, unofficial].
*   **When to Use:** Rendering simple, convex 4D objects on CPU where primitive count optimization is critical [S1, unofficial].
*   **When Not to Use:** Rendering complex, non-convex 4D objects; when GPU acceleration is required; when texture mapping is needed [S1, unofficial].

## Background
The method originates from the field of 4D computer graphics, specifically in the context of rendering 4D scenes [S1, unofficial]. It was proposed as an improvement over tetrahedralization methods, which can generate a large number of primitives for complex 4D shapes [S1, unofficial]. The author implemented this method in a software renderer called "4dViewer" and later in the "Tesserxel" engine, where it was used as a modeling tool before conversion to tetrahedra for rendering [S1, unofficial]. The approach leverages the properties of CW-Complexes to handle 4D geometry without explicit decomposition into 4D simplices [S1, unofficial].

## Sources
[S1] 四维计算机图形学：渲染篇, https://wxyhly.github.io/archives/cg4d/, fetched 2026-10-30 (unofficial)
