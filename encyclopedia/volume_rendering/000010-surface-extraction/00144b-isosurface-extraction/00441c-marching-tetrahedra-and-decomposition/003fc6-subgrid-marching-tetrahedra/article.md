# Subgrid Marching Tetrahedra

Also called: Subgrid MT, Subgrid Marching Tetrahedra Reconstruction, Subgrid Marching Tetrahedra Triangulation, Subgrid Marching Tets

## Overview
Subgrid Marching Tetrahedra is an isosurface extraction algorithm that recovers a manifold, intersection-free triangle mesh from the points where edges of a tetrahedral grid pierce a continuous surface [S1, S2][S5, unofficial]. It solves the topological and geometric limitations of classic marching methods, which are restricted to at most one intersection per grid edge, causing aliasing of fine features, thin sheets, and an inability to capture surfaces with boundary [S2][S5, unofficial]. Unlike its siblings [Marching Cubes Tetrahedron Decomposition](9029-marching-cubes-tetrahedron-decomposition.md) and [Marching Tetrahedrons](3720-marching-tetrahedrons.md), which rely on finite lookup tables and single-intersection assumptions, Subgrid MT uses arbitrary integer intersection counts to define connectivity, allowing arbitrarily many surface patches within a single cell [S1, S2][S5, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** For each edge $ij$ in the tetrahedral grid $T$ (with $i < j$):
    *   The number of intersections $e_{ij} \in \mathbb{Z}_{\geq 0}$ [S1, S2].
    *   Intersection locations as 1D barycentric coordinates $0 < s_1 < \dots < s_{e_{ij}} < 1$, encoding points $(1-s)v_i + sv_j$ [S1, S2].
    *   (Dual method only) Unit normals $n_1, \dots, n_{e_{ij}} \in \mathbb{R}^3$ at each intersection point. The sign of each normal is ignored [S1].
*   **Output:** A manifold triangle mesh, possibly with boundary. It is closed and orientable if edge coordinates are zero for all boundary edges and satisfy the even-sum condition $e_{ij} + e_{jk} + e_{ki} \equiv 0 \pmod 2$ for each face [S1].

**Data Structures**
*   **Edge Coordinates:** An array of six non-negative integers per tetrahedron, representing intersection counts per edge in paper order: $(e_{01}, e_{02}, e_{03}, e_{23}, e_{13}, e_{12})$ [S3, unofficial].
*   **Result Struct (`sgmt_result`):** Contains `triangles` (int32_t array, 3 indices per triangle), `num_triangles`, `num_edge_points`, `num_steiner`, and `steiner_bary` (array of 4 barycentric coordinates per Steiner point) [S3, unofficial].
*   **Mesh Struct (`sgmt_mesh`):** Contains `positions` (array of 3 coordinates per vertex), `triangles` (array of 3 indices per triangle), `num_vertices`, `num_triangles`, and `ok` (boolean success flag) [S3, unofficial].

**Method Steps**
The reconstruction proceeds inductively on dimension: start with 0-dimensional intersection points along edges, construct 1-dimensional curves on the tetrahedron boundary, and fill with 2-dimensional polygons [S1, S2].

1.  **Boundary Curve Reconstruction (Per Face):** For each triangular face $ijk$ of the tetrahedron, apply the following logic to the edge coordinates $e_{ij}, e_{jk}, e_{ki}$ [S1]:
    *   **Case 1 (Normality):** If the even-sum condition ($e_{ij} + e_{jk} + e_{ki} \equiv 0 \pmod 2$) and triangle inequality ($e_{ij} \leq e_{jk} + e_{ki}$, etc.) are satisfied:
        *   Compute corner coordinates $c_i$ for each vertex $i$ using:
            $$c_{jk}^i = \frac{e_{ij} + e_{ik} - e_{jk}}{2} = t_i + q_{jk}$$
            where $t_i$ and $q_{jk}$ are normal coordinates satisfying the linear system relating edge and normal coordinates [S1, S2].
        *   For each corner $i$, connect the first $c_i$ pairs of intersection points along oriented edges $ij$ and $ik$ into segments [S1].
    *   **Case 2 (Odd Sum):** If the triangle inequality is satisfied but the even-sum condition is violated:
        *   Subtract 1 from each edge coordinate ($e \leftarrow e - (1, 1, 1)$) and return to Case 1. This creates three open endpoints [S1].
    *   **Case 3 (Triangle Inequality Violation):** If the triangle inequality is violated, there is exactly one edge $ij$ with residual points $r := e_{ij} - e_{jk} - e_{ki}$:
        *   Construct corner cuts using adjusted edge coordinates $e'_{ij} := \min(e_{ij}, e_{jk} + e_{ki})$ [S1].
        *   Handle residual points:
            *   If $r$ is even, connect consecutive pairs of points along residual edge $ij$ into segments (scoops) [S1].
            *   If $r$ is odd, skip the first residual point along oriented edge $ij$ (assuming canonical orientation $i < j$), and connect the remaining consecutive pairs [S1].

2.  **Curve Classification:** Segments from each face meet at edge points, forming a collection of connected piecewise linear curves $\Gamma$ on the tetrahedron boundary. Classify each curve $\gamma \in \Gamma$ [S1]:
    *   **Open Curves:** If $\gamma$ has a degree-1 vertex. Discard these [S1].
    *   **Normal Curves:** If all segments connect two distinct edges. These bound a disk on the tet interior [S1].
    *   **Non-Normal Curves:** If any segment runs along a tet edge. The spanning disk includes pieces of the tet boundary [S1].

3.  **Primal Surface Reconstruction:** Construct triangles for normal and non-normal curves [S1, S2]:
    *   **Normal Curves:**
        *   **Triangles:** If a loop has length $\ell = 3$, emit a triangle [S2].
        *   **Quads:** If $\ell = 4$, split all quads along the same, arbitrary diagonal, producing two triangles per loop [S1, S2].
        *   **Octagons:** If $\ell = 8$, some pair of opposite edges has $2d$ intersections, remaining edges have $d$. Place $d$ Steiner points $s_0, \dots, s_{d-1}$ uniformly along the oriented segment from the midpoint of edge $e$ to the midpoint of edge $e'$. Connect pairs of intersections on $e$ to consecutive Steiner points, from innermost to outermost. If intersections on $e$ are enumerated as $x_0, \dots, x_{2d-1}$, all points on the loop passing through $x_{i+d}$ are connected to Steiner point $s_i$ [S1].
        *   **Single Loop:** If $n=1$ loop and $\ell > 4$, insert an additional Steiner point $p$ at the center of mass of the loop vertices, and triangulate by connecting each edge to $p$ [S1, S2].
        *   **Subdivision:** If $n > 1$ and $\ell > 8$, subdivide the tet into four by connecting vertices to center of mass $c$. Assign new edge coordinates: $e_{ai} = 2d_2, e_{aj} = d_1, e_{ak} = d_2, e_{al} = d_1 - d_2$. Recursively process each new tet [S1].
    *   **Non-Normal Curves:**
        *   **Type Evaluation:** Evaluate loop type using parity bit $p_{ij} := \text{mod}(e_{ij}, 2)$ for each edge. Let $s = e_{01} + e_{02} + e_{03}$. Contractible if $s=0$, diagonal if $s=2$, corner if $s=1$ or $s=3$ [S1].
        *   **Diagonal:** Triangulate by connecting each segment to its center of mass $c$ [S1, S2].
        *   **Corner and Contractible:** Build a piecewise linear disk on the tet boundary. Split each boundary triangle along loop segments to form planar polygons. Label segments: the first segment on an edge inherits the vertex label; subsequent segments alternate 'inside'/'outside'. Emit polygons bound by 'inside' segments and loop segments [S1].

4.  **Simplicial Embedding (Optional):** If the mesh has manifold connectivity but is an immersed Delta-complex (two oppositely-oriented copies of polygons on a shared face), push polygons into the tet interior to ensure no self-intersections [S1]:
    *   Insert midpoints of all polygon edges contained in any edge of the shared face, and move them a small distance in the inward normal direction [S1].
    *   For pentagons, also insert the midpoint of the edge opposite the distinguished corner [S1].
    *   This procedure is needed only when taking the union of the two polygons would yield a nonmanifold edge [S1].

5.  **Dual Reconstruction (Alternative):** For geometry with sharp features, use dual reconstruction which places vertices freely in 3D space rather than on grid edges [S1, S2]:
    *   Construct closed boundary loops $\Gamma$ for each tet [S1].
    *   Build the Poincaré dual: replace each primal polygon with a dual vertex, each interior primal edge with a dual edge connecting dual vertices from adjacent polygons, and each interior primal vertex with a dual polygon [S1].
    *   Triangulate the dual polygons without inserting new vertices [S1].
    *   Solve for vertex positions using the Quadratic Error Function (QEF):
        $$Q(p) := \frac{1}{k} \sum_{i=1}^{k} \langle N_i, p - x_i \rangle^2$$
        where $x_i$ are edge intersection points, $N_i$ are unit normals, and $k$ is the number of points [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def subgrid_primal(edge_coords, simplicial_embedding=True):
    """
    Reconstructs a manifold triangle mesh from edge intersections.
    edge_coords: list of 6 integers [e01, e02, e03, e23, e13, e12]
    Returns: list of triangles (each triangle is a list of 3 vertex indices)
    """
    triangles = []
    steiner_points = []
    segments = []  # List of (u, v) edge segments on the tet boundary

    def get_edge_index(i, j):
        if i > j: i, j = j, i
        mapping = {(0,1):0, (0,2):1, (0,3):2, (2,3):3, (1,3):4, (1,2):5}
        return mapping.get((i,j), -1)

    def process_face(i, j, k, e_ij, e_jk, e_ki):
        # Case 1: Normality (even sum & triangle inequality)
        if (e_ij + e_jk + e_ki) % 2 == 0 and \
           e_ij <= e_jk + e_ki and e_jk <= e_ij + e_ki and e_ki <= e_ij + e_jk:
            c_i = (e_ij + e_ki - e_jk) // 2
            c_j = (e_ij + e_jk - e_ki) // 2
            c_k = (e_jk + e_ki - e_ij) // 2
            for _ in range(c_i): segments.append((i, k))
            for _ in range(c_j): segments.append((i, j))
            for _ in range(c_k): segments.append((j, k))
        # Case 2: Odd sum
        elif e_ij <= e_jk + e_ki and e_jk <= e_ij + e_ki and e_ki <= e_ij + e_jk:
            process_face(i, j, k, e_ij-1, e_jk-1, e_ki-1)
        # Case 3: Triangle inequality violation
        else:
            r = e_ij - e_jk - e_ki
            e_ij_adj = e_jk + e_ki
            c_i = (e_ij_adj + e_ki - e_jk) // 2
            c_j = (e_ij_adj + e_jk - e_ki) // 2
            c_k = (e_jk + e_ki - e_ij_adj) // 2
            for _ in range(c_i): segments.append((i, k))
            for _ in range(c_j): segments.append((i, j))
            for _ in range(c_k): segments.append((j, k))
            if r % 2 == 0:
                for _ in range(r // 2): segments.append((i, i))
            else:
                for _ in range((r - 1) // 2): segments.append((i, i))

    faces = [(0,1,2), (0,1,3), (0,2,3), (1,2,3)]
    for i, j, k in faces:
        e_ij = edge_coords[get_edge_index(i, j)]
        e_jk = edge_coords[get_edge_index(j, k)]
        e_ki = edge_coords[get_edge_index(k, i)]
        process_face(i, j, k, e_ij, e_jk, e_ki)

    # Step 2: Classify Curves (Graph traversal on boundary segments)
    adj = {}
    for u, v in segments:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    
    visited = set()
    normal_curves = []
    non_normal_curves = []
    
    for start_node in adj:
        if start_node in visited: continue
        component = []
        stack = [start_node]
        has_tet_edge = False
        while stack:
            node = stack.pop()
            if node in visited: continue
            visited.add(node)
            component.append(node)
            for neighbor in adj.get(node, []):
                if neighbor not in visited:
                    stack.append(neighbor)
                if neighbor == node: has_tet_edge = True
        if len(component) == 0: continue
        degree_one = any(len(adj.get(n, [])) == 1 for n in component)
        if degree_one: continue  # Open curve
        if has_tet_edge: non_normal_curves.append(component)
        else: normal_curves.append(component)

    # Step 3: Primal Reconstruction
    for curve in normal_curves:
        length = len(curve)
        if length == 3: triangles.append(curve)
        elif length == 4: triangles.append([curve[0], curve[1], curve[2]]); triangles.append([curve[0], curve[2], curve[3]])
        elif length == 8:
            d = 1
            steiner_idx = len(steiner_points)
            steiner_points.append((0.5, 0.5, 0.5, 0.0))
            for m in range(d):
                triangles.append([curve[m*2], curve[m*2+1], steiner_idx])
                triangles.append([curve[m*2+1], curve[(m+1)%8*2], steiner_idx])
        elif len(normal_curves) == 1 and length > 4:
            center_idx = len(steiner_points)
            steiner_points.append((0.25, 0.25, 0.25, 0.25))
            for m in range(length): triangles.append([curve[m], curve[(m+1)%length], center_idx])
        else:
            # Subdivision: assign new coords, recurse
            pass

    for curve in non_normal_curves:
        e_01, e_02, e_03 = edge_coords[0], edge_coords[1], edge_coords[2]
        s = e_01 + e_02 + e_03
        loop_type = 'contractible' if s == 0 else ('diagonal' if s == 2 else 'corner')
        if loop_type == 'diagonal':
            center_idx = len(steiner_points)
            steiner_points.append((0.25, 0.25, 0.25, 0.25))
            for m in range(len(curve)): triangles.append([curve[m], curve[(m+1)%len(curve)], center_idx])
        elif loop_type in ['corner', 'contractible']:
            # Build piecewise linear disk on boundary
            # Split boundary triangles, label segments, emit inside polygons
            pass

    # Step 4: Simplicial Embedding
    if simplicial_embedding:
        # Push polygons into interior, insert midpoints, adjust triangulation
        pass

    return triangles, steiner_points
```

## Subtopics

### [Local Surface Construction](1787-local-surface-construction.md)
Local Surface Construction is the geometric assembly phase of Subgrid Marching Tetrahedra that converts local edge intersection data into a manifold triangle soup. It solves the problem of constructing surfaces from ambiguous tetrahedral configurations by classifying intersection curves into open, scoop, and normal types, and assembling them locally.

### [Marching Tetrahedrons](3720-marching-tetrahedrons.md)
Marching Tetrahedrons is an isosurface extraction algorithm that decomposes cubic voxels into tetrahedra to determine the intersection of a scalar field with a target isovalue, generating a polygonal mesh. It solves the topological ambiguities inherent in Marching Cubes by ensuring that the resulting surface is always a manifold without self-intersections or ambiguous configurations. Unlike its sibling [Local Surface Construction](1787-local-surface-construction.md), which may produce non-manifold results, Marching Tetrahedrons guarantees a consistent 2-manifold mesh by relying on the simpler topology of tetrahedral cells.

### [Optimal Extraction via Partition Index](4355-optimal-extraction-via-partition-index.md)
Optimal Extraction via Partition Index is a method for extracting isosurfaces from a tetrahedral grid that guarantees visiting only the tetrahedra actually intersected by the level set, thereby achieving optimal runtime complexity for the extraction phase. It distinguishes itself from standard marching tetrahedra by pre-processing the mesh into partitions separated by saddle contours, allowing the algorithm to jump directly to connected components of the isosurface via a partition index.

### [Dual Subgrid Marching Tetrahedra](10072-dual-subgrid-marching-tetrahedra.md)
Dual Subgrid Marching Tetrahedra is a surface reconstruction technique that improves the geometric accuracy of the parent [Subgrid Marching Tetrahedra](1737-subgrid-marching-tetrahedra.md) method by allowing output vertices to be placed freely in 3D space rather than restricted to grid edges. This preserves topologically distinct features when a single tetrahedron contains multiple surface components. It differs from [Dual Contouring](link) by associating vertices with primal polygons rather than grid cells, and from [Marching Tetrahedrons](3720-marching-tetrahedrons.md) by utilizing the subgrid connectivity and dual placement strategy.

### Mesh Extraction via Barycentric Interpolation
A mesh extraction method that ensures a watertight mesh by interpolating vertex positions along edges of active tetrahedrons that cross the zero-level set, addressing the issue that Voronoi vertices do not lie exactly on the zero-level set due to linear SDF approximation [S6]. It identifies active tetrahedrons, computes associated vertices and SDF values via barycentric interpolation, identifies crossing edges, interpolates vertex positions at the zero-level set, and averages positions if a vertex results from multiple intersecting edges [S6].

## Operating characteristics
*   **Time Complexity:** The reconstruction algorithm is $O(n)$ in the number of edge intersections $n$ [S1]. The per-tetrahedron cost can be greater than marching tets due to producing more polygons per tet, but the main overhead is the additional logic of the local reconstruction procedure [S2].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On a Mac Studio with an M1 Ultra CPU and 128 GB of memory, the method is implemented in C++ with a single-threaded implementation [S2]. For similar compute time and equal grid resolution—or even an equal number of output triangles—meshes produced by subgrid marching are far more accurate than those from classic marching [S5, unofficial].
*   **Scaling:** It asymptotically reduces the number of samples needed to capture fine features relative to regular grid refinement because it refines only along one dimension (edges) rather than two or three [S2].
*   **Strengths and Limitations:** Captures fine features and thin sheets without requiring a well-defined inside/outside or consistently-oriented input geometry [S1, S2][S5, unofficial]. It retains the local, parallel nature of classic marching [S1]. However, configurations requiring subdivision (no intersection-free triangulation with a single Steiner point) do not occur below 24 total edge intersections [S2].
*   **When to Use:** Use when high accuracy for thin features is required at coarse resolutions, or when the input is an inconsistently-oriented polygon soup [S1, S2][S5, unofficial]. Use primal reconstruction when a no-intersection guarantee is desired, and dual reconstruction for geometry with sharp features [S2].

## Background
Subgrid Marching Tetrahedra is based on normal surface theory, a central tool in the algorithmic study of 3-manifolds initiated by Kneser [1929] and Haken [1961], and later extended by others [Rubinstein 1994; Bachman 2003, 2012] [S1]. The method was introduced in the paper "Subgrid Marching Tetrahedra" [S1, S2]. It generalizes the classic marching tetrahedra algorithm by replacing 0-dimensional sampling with 1-dimensional root finding and replacing finite lookup tables with a deterministic algorithm for arbitrary intersection counts [S1, S2].

## Sources
[S1] Subgrid Marching Tetrahedra, https://doi.org/10.1145/3811358, fetched 2026-10-26
[S2] Subgrid Marching Tetrahedra, https://arxiv.org/abs/2606.00454v1, fetched 2026-10-26
[S3] DocSavage/SubgridMarchingTetrahedraCode, https://github.com/DocSavage/SubgridMarchingTetrahedraCode, fetched 2026-10-26 (unofficial)
[S4] hbaktash/subgrid-marching, https://github.com/hbaktash/subgrid-marching, fetched 2026-10-27 (unofficial)
[S5] Keenan Crane - Subgrid Marching Tetrahedra, https://www.cs.cmu.edu/~kmcrane/Projects/SubgridMarching/index.html, fetched 2026-10-29 (unofficial)
[S6] DCCVT: Differentiable Clipped Centroidal Voronoi Tessellation, https://arxiv.org/abs/2601.13603v1, fetched 2026-10-26
