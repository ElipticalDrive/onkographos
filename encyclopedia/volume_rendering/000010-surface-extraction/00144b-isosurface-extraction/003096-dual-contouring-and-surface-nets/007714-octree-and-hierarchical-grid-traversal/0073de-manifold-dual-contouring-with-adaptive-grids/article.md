# Manifold Dual Contouring with Adaptive Grids

Also called: K-d Tree Based Dual Contouring, k-d tree-based manifold dual contouring, octree-based manifold dual contouring

## Overview
Manifold Dual Contouring with Adaptive Grids is an isosurface extraction method that generates two-manifold meshes from implicit scalar fields by utilizing adaptive spatial hierarchies, specifically k-d trees or octrees, to perform error-controlled simplification [S1]. It sets itself apart from uniform grid dual contouring by adapting cell resolution to the object's geometry, which yields more compact representations, particularly for thin structures, while maintaining topological correctness through manifold vertex clustering and Quadratic Error Function (QEF) minimization [S1]. Unlike [Dual Contouring on Octree](4469-dual-contouring-on-octree.md) which follows standard octree construction, this method explicitly supports k-d tree hierarchies for superior surface adaptation [S1].

## How it works
The method operates in two primary phases: the construction of the underlying rectilinear grid and the isosurface extraction via error-controlled simplification [S1].

### Inputs and Outputs
**Inputs:**
*   A signed scalar field $f(\mathbf{x})$ defining the implicit surface [G].
*   A spatial hierarchy structure: either a k-d tree or an octree [S1].
*   Hermite data: intersection points $\mathbf{p}_i$ and surface normals $\mathbf{n}_i$ on the edges of the grid cells [S1].

**Outputs:**
*   A two-manifold triangular mesh representing the isosurface [S1].

### Data Structures
The method relies on rectilinear grids represented by the hierarchy [S1].
*   **Hierarchy Node:** Represents a grid cell within the adaptive structure [G].
*   **Hermite Data:** Stored per edge intersection, containing $\mathbf{p}_i$ (position) and $\mathbf{n}_i$ (normal) [S1].
*   **QEF:** A quadratic error metric associated with each vertex to be placed in a cell [S1].

### Steps

#### Phase 1: Construction of the underlying rectilinear grid
This phase prepares the data structures and initial mesh topology [S1].

1.  **Formulation of QEFs (Sub-phase 1.1):**
    For each cell intersecting the isosurface, collect Hermite data from all intersecting edges. Construct the QEF for the cell. The QEF is defined as:
    $$ E(\mathbf{x}) = \sum_{i} (\mathbf{n}_i \cdot (\mathbf{x} - \mathbf{p}_i))^2 $$
    where $\mathbf{n}_i$ is the normal and $\mathbf{p}_i$ is the intersection point for the $i$-th Hermite data entry [S1]. This formulation is adopted from Ju et al. [20] (Equations 1 and 3 in Subsection 2.1.2 of the source document) [S1].

2.  **Generation of the scalar field (Sub-phase 1.2):**
    Evaluate the implicit function $f(\mathbf{x})$ at the vertices of the grid cells to determine sign changes and identify intersecting edges [G].

3.  **Composition of vertex data with Hermite data (Sub-phase 1.3):**
    Compute the exact intersection points $\mathbf{p}_i$ on the edges where the sign of $f$ changes. Store the corresponding normals $\mathbf{n}_i$ (derived from the gradient of $f$ or provided) [G].

4.  **Preparation of the manifold criterion topology preserving scheme (Sub-phase 1.4):**
    Establish rules for vertex clustering. The scheme ensures that the resulting mesh is two-manifold even if a cell contains multiple surface components [S1]. This involves defining connectivity constraints based on the hierarchy's shared boundaries [G].

5.  **Construction of the general mesh in accordance with the topology preserving scheme (Sub-phase 1.5):**
    Prepare the mesh data structure to store vertices and connectivity based on the hierarchy's leaf nodes and their adjacencies [G].

#### Phase 2: Isosurface extraction of implicit models through error-controlled simplification
This phase generates the final mesh by minimizing QEFs and simplifying the geometry [S1].

1.  **Generation of the scalar field of the implicit surface representation (Sub-phase 2.1):**
    Access or cache the scalar field values required for the current level of detail in the adaptive grid [G].

2.  **Preparation of the computation of topology preserving vertex clustering using QEFs (Sub-phase 2.2):**
    For each leaf cell, aggregate the Hermite data from intersecting edges. Formulate the combined QEF for the cell. The goal is to find a single vertex position $\mathbf{v}$ that minimizes the error across all Hermite constraints [S1].

3.  **QEF controlled isosurface simplification on implicit k-d tree- or octree-based adaptive grids (Sub-phase 2.3):**
    *   **Minimization:** Solve for the vertex position $\mathbf{v}$ that minimizes the QEF:
        $$ \mathbf{v} = \arg \min_{\mathbf{x}} \sum_{i} (\mathbf{n}_i \cdot (\mathbf{x} - \mathbf{p}_i))^2 $$
        This is typically solved via a least-squares linear system $A\mathbf{x} = \mathbf{b}$, where $A = \sum \mathbf{n}_i \mathbf{n}_i^T$ and $\mathbf{b} = \sum (\mathbf{n}_i \cdot \mathbf{p}_i) \mathbf{n}_i$ [G].
    *   **Simplification:** Apply error-controlled simplification. If the QEF error for a cell is below a threshold, the vertex can be merged or the cell simplified, adhering to the manifold criterion [S1].
    *   **Connectivity:** Generate triangles along shared faces/edges between adjacent leaf nodes. The topology preserving scheme ensures manifold continuity despite varying subdivision depths [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))

def scale(a, s):
    return tuple(x * s for x in a)

def add(a, b):
    return tuple(x + y for x, y in zip(a, b))

def solve_3x3(A, b):
    M = [A[i] + [b[i]] for i in range(3)]
    for i in range(3):
        pivot = M[i][i]
        if abs(pivot) < 1e-9:
            raise ValueError("Singular matrix")
        for j in range(i + 1, 3):
            factor = M[j][i] / pivot
            for k in range(4):
                M[j][k] -= factor * M[i][k]
    x = [0.0, 0.0, 0.0]
    for i in range(2, -1, -1):
        x[i] = M[i][3]
        for j in range(i + 1, 3):
            x[i] -= M[i][j] * x[j]
        x[i] /= M[i][i]
    return tuple(x)

def manifold_dual_contouring_adaptive_grid(scalar_field, cells, threshold=0.0):
    vertices = []
    triangles = []
    cell_vertex_map = {}

    for idx, cell in enumerate(cells):
        signs = [scalar_field(v) for v in cell.vertices]
        hermite_data = []
        for v1_i, v2_i in cell.edges:
            if signs[v1_i] * signs[v2_i] < 0:
                t = abs(signs[v1_i]) / (abs(signs[v1_i]) + abs(signs[v2_i]))
                p = tuple(cell.vertices[v1_i][k] + t * (cell.vertices[v2_i][k] - cell.vertices[v1_i][k]) for k in range(3))
                n = tuple(0.0 for _ in range(3))
                hermite_data.append((p, n))

        if not hermite_data:
            continue

        A = [[0.0] * 3 for _ in range(3)]
        b = [0.0] * 3
        for p, n in hermite_data:
            for i in range(3):
                for j in range(3):
                    A[i][j] += n[i] * n[j]
            dot_np = dot(n, p)
            for i in range(3):
                b[i] += dot_np * n[i]

        try:
            v = solve_3x3(A, b)
        except ValueError:
            v = tuple(sum(p[k] for p, _ in hermite_data) / len(hermite_data) for k in range(3))

        error = dot(v, [sum(A[i][j] * v[j] for j in range(3)) for i in range(3)]) - 2 * dot(b, v)
        if error < threshold:
            continue

        local_idx = len(vertices)
        vertices.append(v)
        cell_vertex_map[idx] = local_idx

    for idx, cell in enumerate(cells):
        if idx not in cell_vertex_map:
            continue
        v_idx = cell_vertex_map[idx]
        for face in cell.faces:
            neighbor_idx = face.get_neighbor()
            if neighbor_idx in cell_vertex_map:
                triangles.append((v_idx, cell_vertex_map[neighbor_idx], ...))
    return vertices, triangles
```

### Parameters
*   **Threshold:** The QEF error threshold for simplification. Not given in the sources.
*   **Hierarchy Type:** 'kdtree' or 'octree'. K-d trees are superior for adapting to object surfaces and obtaining more compact representations, especially for thin structures [S1].

### Edge Cases and Pitfalls
*   **Flat Surfaces:** Using uniform grids with a topology preserving scheme can result in generating too many polygons on relatively flat surfaces, making rendering difficult [S1]. Adaptive grids mitigate this by coarsening the grid where the surface is flat [G].
*   **Multiple Surface Components:** Cells containing multiple surface components can still result in two-manifold meshes if the manifold criterion is correctly applied [S1].
*   **QEF Degeneracy:** If Hermite data is insufficient or degenerate (e.g., all normals are parallel), the linear system may be singular. A fallback to the centroid of intersection points is required [G].

## Operating characteristics
*   **Time Complexity:** Depends on the hierarchy traversal and QEF solving. K-d trees and octrees allow for efficient culling of non-intersecting regions [G]. Solving the QEF is a constant-time operation per cell (solving a 3x3 linear system) [G].
*   **Memory Complexity:** Rectilinear grids offer a negligible memory footprint compared to uniform grids [S1]. The adaptive nature reduces the number of cells significantly for complex shapes [G].
*   **Performance:** K-d tree-based hierarchies are superior to octrees in adapting to the object surface, obtaining more compact implicit representations, especially in case of thin object structures [S1].
*   **Strengths:** Error-controlled simplification, topology preservation (manifold mesh), compact representation for thin structures [S1].
*   **Limitations:** Reduced geometric flexibility of rectilinear grids compared to unstructured meshes [S1]. Implementation complexity of the topology preserving scheme [G].

## Background
The method builds on the original dual contouring algorithm by Ju et al. [20], which used octrees and QEF minimization to contour signed grids with Hermite data without requiring crack patching [S1]. Greß and Klein [17] proposed the utilization of a k-d tree-based hierarchy for implicit object representation, asserting its superiority over octrees for surface adaptation [S1]. The method described in [S1] implements both k-d tree and octree variants to compare their efficiency, following the standard process of Schaefer et al. [40] for the octree and specific sub-phases for the k-d tree [S1].

## Sources
[S1] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
