# Extended Marching Cubes

Also called: Feature Sensitive Surface Extraction

## Overview
Extended Marching Cubes (EMC) is an isosurface extraction algorithm that enhances the standard Marching Cubes method by preserving sharp geometric features such as edges and corners that are not aligned with the voxel grid [S1][S3, unofficial]. Unlike standard Marching Cubes, which produces smooth, planar approximations within cells, EMC detects sharp features by analyzing the angles between surface normals at intersection points and reconstructs these features using Quadratic Error Functions (QEFs) to place new vertices at precise feature locations [S1][S3, unofficial].

## How it works
**Inputs:** A 3D scalar field $f(x,y,z)$ defined on a structured grid [G].
**Outputs:** A triangle mesh representing the isosurface (typically $f(x,y,z) = 0$) [G].

### Data Structures
*   **Grid:** Structured 3D array of scalar values [G].
*   **Vertices:** List of 3D points $(x,y,z)$ [G].
*   **Indices:** List of integer triplets defining triangles [G].
*   **Feature Set:** A collection (e.g., `HashSet`) of vertex indices identified as sharp features [S2, unofficial].
*   **Tangent Planes:** For each edge crossing, a plane defined by the intersection point and the surface normal [S2, unofficial].

### Algorithm Steps

1.  **Traverse Grid:** Iterate over every voxel cell in the grid [G].
2.  **Classify Cell:** Determine the `cube_index` (0–255) by comparing the scalar values at the 8 corners of the cell against the isovalue [S2, unofficial].
3.  **Find Edge Crossings & Normals:** Identify which of the 12 edges of the cube intersect the isosurface. For each intersecting edge, compute the intersection point $P$ using linear interpolation of the scalar values at the edge endpoints [S3, unofficial]. Compute the normal vector $\mathbf{n}$ at each intersection point using the gradient of the scalar field: $\mathbf{n} = \nabla f$, where components are computed via forward differences: $n_x = f(x + E, y, z) - f(x, y, z)$, $n_y = f(x, y + E, z) - f(x, y, z)$, $n_z = f(x, y, z + E) - f(x, y, z)$ [S3, unofficial].
4.  **Detect Sharp Features:** For each cell, examine the normals of the intersection points. A sharp feature is detected if the angle between the normal vectors of adjacent intersection points is below a threshold (e.g., 90 degrees, corresponding to a dot product threshold) [S3, unofficial].
5.  **Construct Tangent Planes:** For each intersection point $P_i$ with normal $\mathbf{n}_i$, define a tangent plane equation: $\mathbf{n}_i \cdot (\mathbf{x} - P_i) = 0$ [S2, unofficial].
6.  **Solve for Feature Point (QEF):** If a sharp feature is detected, solve for a new vertex position $V_{feat}$ that minimizes the sum of squared distances to all tangent planes defined in the cell. This is a Quadratic Error Function (QEF) problem: $V_{feat} = \arg \min_{\mathbf{x}} \sum_i (\mathbf{n}_i \cdot (\mathbf{x} - P_i))^2$ [S1]. This yields a least-squares solution [S1].
7.  **Add Feature Vertex:** Insert $V_{feat}$ into the mesh vertex list. Mark this vertex as a "feature vertex" in the Feature Set [S2, unofficial].
8.  **Generate Triangles:** Standard MC topology is used for the base mesh. If a feature point exists, a triangle fan is created connecting the feature point to the edge intersection points for each loop of the cell configuration [S1][S2, unofficial].
9.  **Flip Feature Edges (Post-processing):** After traversing the entire grid, iterate over all mesh edges. Skip an edge if both its start and end vertices are in the Feature Set; otherwise, flip the edge by rotating the diagonal of the adjacent quadrilateral faces [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def extended_marching_cubes(grid, isovalue=0.0, angle_threshold_deg=90.0):
    """
    Extracts isosurface from grid using Extended Marching Cubes.
    grid: 3D array of scalar values.
    isovalue: The scalar value defining the surface.
    angle_threshold_deg: Degrees. If angle between normals < this, feature is sharp.
    """
    vertices = []
    indices = []
    feature_vertices = set()
    
    def add_vertex(pos):
        idx = len(vertices)
        vertices.append(pos)
        return idx

    def solve_qef(points, normals):
        # Minimize sum (n_i . (x - p_i))^2
        # A = sum(n_i * n_i^T), b = sum((n_i . p_i) * n_i)
        A = [[0.0]*3 for _ in range(3)]
        b = [0.0]*3
        for p, n in zip(points, normals):
            nx, ny, nz = n
            dot_np = nx*p[0] + ny*p[1] + nz*p[2]
            A[0][0] += nx*nx; A[0][1] += nx*ny; A[0][2] += nx*nz
            A[1][0] += ny*nx; A[1][1] += ny*ny; A[1][2] += ny*nz
            A[2][0] += nz*nx; A[2][1] += nz*ny; A[2][2] += nz*nz
            b[0] += dot_np * nx
            b[1] += dot_np * ny
            b[2] += dot_np * nz
        # Gaussian elimination for 3x3 system Ax = b
        for i in range(3):
            pivot = A[i][i]
            if abs(pivot) < 1e-9:
                return [0.0, 0.0, 0.0] # Fallback for singular/underdetermined systems
            for j in range(i, 3):
                A[i][j] /= pivot
            b[i] /= pivot
            for k in range(3):
                if k != i:
                    factor = A[k][i]
                    for j in range(i, 3):
                        A[k][j] -= factor * A[i][j]
                    b[k] -= factor * b[i]
        return b

    # Standard MC edge-to-vertex mapping (12 edges, 8 vertices)
    EDGE_VERTS = [
        (0,1), (1,2), (2,3), (3,0), # Bottom face
        (4,5), (5,6), (6,7), (7,4), # Top face
        (0,4), (1,5), (2,6), (3,7)  # Vertical edges
    ]
    
    N = len(grid)
    cos_threshold = math.cos(math.radians(angle_threshold_deg))

    for x in range(N-1):
        for y in range(N-1):
            for z in range(N-1):
                # 1. Get corner values
                corners = [
                    grid[x, y, z], grid[x+1, y, z], grid[x+1, y+1, z], grid[x, y+1, z],
                    grid[x, y, z+1], grid[x+1, y, z+1], grid[x+1, y+1, z+1], grid[x, y+1, z+1]
                ]
                
                # 2. Classify cube
                cube_index = 0
                for i, val in enumerate(corners):
                    if val < isovalue:
                        cube_index |= (1 << i)
                if cube_index == 0 or cube_index == 255:
                    continue
                
                # 3. Find edge crossings and normals
                intersections = [] # List of (point, normal, edge_idx)
                for e_idx, (v0, v1) in enumerate(EDGE_VERTS):
                    p0, p1 = corners[v0], corners[v1]
                    if (p0 < isovalue) != (p1 < isovalue):
                        t = (isovalue - p0) / (p1 - p0)
                        # Interpolate point coordinates (assuming unit grid spacing)
                        dx = (1 if v1&1 else 0) - (1 if v0&1 else 0)
                        dy = (1 if v1&2 else 0) - (1 if v0&2 else 0)
                        dz = (1 if v1&4 else 0) - (1 if v0&4 else 0)
                        P = (x + t*dx, y + t*dy, z + t*dz)
                        
                        # Compute normal using forward differences [S3, unofficial]
                        E = 1.0
                        nx = grid[min(x+E, N-1), y, z] - grid[x, y, z]
                        ny = grid[x, min(y+E, N-1), z] - grid[x, y, z]
                        nz = grid[x, y, min(z+E, N-1)] - grid[x, y, z]
                        len_g = math.sqrt(nx*nx + ny*ny + nz*nz)
                        n = (nx/len_g, ny/len_g, nz/len_g) if len_g > 1e-9 else (0, 0, 1)
                        intersections.append((P, n, e_idx))
                
                # 4. Detect sharp features
                is_feature = False
                if len(intersections) >= 2:
                    # Check dot product of normals for edges in the same loop [S3, unofficial]
                    for i in range(len(intersections)):
                        for j in range(i+1, len(intersections)):
                            n1 = intersections[i][1]
                            n2 = intersections[j][1]
                            dot = n1[0]*n2[0] + n1[1]*n2[1] + n1[2]*n2[2]
                            if dot < cos_threshold:
                                is_feature = True
                                break
                        if is_feature: break
                
                # 5. Solve QEF if feature detected
                feature_point = None
                if is_feature:
                    points = [p for p, n, _ in intersections]
                    normals = [n for p, n, _ in intersections]
                    feature_point = solve_qef(points, normals)
                    feat_idx = add_vertex(feature_point)
                    feature_vertices.add(feat_idx)
                
                # 6. Generate triangles
                if feature_point is not None:
                    # Create triangle fan from feature point to edge intersections [S1][S2, unofficial]
                    for i in range(len(intersections)):
                        v0 = add_vertex(intersections[i][0])
                        v1 = add_vertex(intersections[(i+1)%len(intersections)][0])
                        indices.append((feat_idx, v0, v1))
                else:
                    # Standard MC triangle generation [G]
                    # (Omitted for brevity; uses standard lookup table from parent article)
                    pass

    # 7. Flip feature edges (Post-processing) [S2, unofficial]
    # Iterate over all edges in the mesh. Skip if both endpoints are in feature_vertices, else flip.
    # [G] Mesh structure iteration assumed.
    # for edge in mesh.edges():
    #     if edge.start not in feature_vertices or edge.end not in feature_vertices:
    #         mesh.rotate_edge(edge)
            
    return vertices, indices
```

### Parameters
*   **Angle Threshold:** Default 90 degrees. Determines sensitivity to sharp features [S3, unofficial].
*   **Isovalue:** Typically 0.0 for signed distance fields or normalized scalar fields [G].

### Edge Cases and Pitfalls
*   **Underdetermined System:** If a cell intersects the surface such that fewer than 3 tangent planes are generated, the QEF system is underdetermined [S1].
*   **Small Triangle Slivers:** EMC may produce small, thin triangles on sharp edges [S2, unofficial].
*   **Boundary Dependencies:** The edge-flipping post-processing step requires access to neighboring chunks or cells to correctly identify and flip edges on chunk boundaries [S2, unofficial].

## Subtopics

### Dual Contouring (DC)
A related method that also uses QEFs for feature preservation but constructs a single vertex per cell and connects it to neighbors, often using an octree. It differs from EMC by not relying on the standard MC topology mapping [S1].

### Standard Marching Cubes
The base algorithm without feature preservation. Use when sharp features are not required or when performance is critical and EMC's overhead is unacceptable.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, similar to standard MC. However, the constant factor is higher due to QEF solving and edge flipping [S1].
*   **Memory Complexity:** $O(N)$ for the grid and mesh [S1].
*   **Strengths:** Excellent preservation of sharp edges and corners that are not grid-aligned. Produces more accurate geometric representations of hard-surface models [S1][S3, unofficial].
*   **Limitations:** Can produce sliver triangles. Requires post-processing (edge flipping) which adds complexity and dependencies [S2, unofficial].
*   **When to Use:** When extracting surfaces from volume data with sharp features (e.g., CAD models, hard-surface meshes) and geometric accuracy is prioritized over speed.
*   **When Not to Use:** For smooth organic surfaces where standard MC is sufficient, or in real-time applications where the computational overhead of QEF is prohibitive.

## Background
Extended Marching Cubes was introduced as a method for sharp feature preservation [S1]. It builds on the classic Marching Cubes algorithm by incorporating Quadratic Error Functions (QEFs) to locate feature points. The algorithm addresses two main issues of standard MC: computing exact intersection points and approximating sharp edges and corners by examining normal vectors [S3, unofficial]. The method has been implemented in various open-source projects, such as the `isosurface` library by Tristam MacDonald [S2, unofficial].

## Sources
[S1] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S2] https://github.com/swiftcoder/isosurface, https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S3] http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, fetched 2026-10-30 (unofficial)
