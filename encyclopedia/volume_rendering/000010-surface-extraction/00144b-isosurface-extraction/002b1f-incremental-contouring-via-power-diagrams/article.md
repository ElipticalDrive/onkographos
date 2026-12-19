# Incremental Contouring via Power Diagrams

Also called: Power Diagram Surface Extraction, Regular Triangulation Contouring, Incremental Power Diagram Extraction, Power Diagram-based Isosurface Extraction

## Overview
Incremental Contouring via Power Diagrams is a progressive isosurface extraction algorithm that constructs a mesh from Signed Distance Fields (SDFs) by iteratively refining a regular Delaunay tetrahedralization (the dual of a power diagram) [S1]. Unlike static methods like Marching Cubes or Dual Contouring that operate on uniform grids, this method starts with a coarse set of samples and adaptively inserts new vertices at locations of high geometric deviation, ensuring topological correctness and high-fidelity detail preservation with fewer points [S1]. It distinguishes itself by using the squared SDF values as weights in a regular triangulation to encode distance information, and by incorporating surface projection points to maintain tangency with the zero-level set [S1][S2, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
1. A Signed Distance Function $\phi(\mathbf{x})$ and its gradient $\nabla \phi(\mathbf{x})$ [S1].
2. Initial sampling resolution $N$ (default 10) [S2, unofficial].
3. Maximum refinement steps $k_{max}$ (default 1000) [S2, unofficial].
4. Boolean flag `is_delaunay`: if true, uses pure Delaunay ($w=0$); if false, uses Regular Triangulation/Power Diagram ($w=d^2$) [S2, unofficial].

**Outputs:**
1. A triangular mesh $V_{mt}, F_{mt}$ representing the zero-level set $\phi(\mathbf{x}) = 0$ [S2, unofficial].

### Data Structures

**Weighted Point:**
A point $\mathbf{p}$ with an associated weight $w$ [S2, unofficial].
* $\mathbf{p} \in \mathbb{R}^3$: Position.
* $w \in \mathbb{R}$: Weight. For SDF samples, $w = \phi(\mathbf{p})^2$ if `is_delaunay` is false, else $w=0$ [S2, unofficial].

**Candidate:**
Used in the priority queue for refinement [S2, unofficial].
* `m_v0`, `m_v1`, `m_v2`, `m_v3`: Handles/indices of the four vertices of the tetrahedron containing the sign flip [S2, unofficial].
* `m_point`: The 3D position of the dual point (circumcenter) to be inserted [S2, unofficial].
* `m_score`: Priority value (higher score = higher priority for refinement) [S2, unofficial].

**Global State:**
* `m_T`: The weighted triangulation (CGAL `Regular_triangulation_3` or equivalent) [S2, unofficial].
* `m_refinement_candidates`: A max-priority queue of `Candidate` objects [S2, unofficial].
* `Q`: A max-priority queue of triangles in the current mesh, ordered by deviation metric $\delta$ [S1].

### Steps

1. **Initialization:**
   * Sample the SDF on a regular $N \times N \times N$ grid [S2, unofficial]. Normalize coordinates to $[-1, 1]$ using $x_\_ = (x/(N-1))*2 - 1$ [S2, unofficial].
   * For each grid point $\mathbf{p}_i$, compute weight $w_i = \phi(\mathbf{p}_i)^2$ (if `is_delaunay` is false) or $0$ (if true) [S2, unofficial].
   * Insert all weighted points into `m_T` [S2, unofficial].
   * *Note:* If using the full power diagram method with projections, compute surface projections for initial points and insert them as additional sites with weight 0 (or appropriate distance) [S1]. The sources describe two variants: one using only grid samples [S2, unofficial] and one using grid samples + projections [S1].

2. **Initial Surface Extraction (Dual Contouring / Marching Tets):**
   * Iterate over all finite tetrahedra in `m_T` [S2, unofficial].
   * Check for sign flips: A tetrahedron contains the surface if the SDF values at its vertices have mixed signs (some $\ge 0$, some $< 0$) [S2, unofficial].
   * For tetrahedra with sign flips, extract the contour [S2, unofficial]. The [S2, unofficial] implementation uses a "Primal Contouring" step via `IC.to_ifs()` followed by marching tetrahedra with threshold 0.0 to generate the initial mesh $V_{mt}, F_{mt}$ [S2, unofficial].
   * *Alternative (S1):* Extract dual vertices directly from the regular Delaunay using specific rules based on site types ($P^-, P^+, P^\perp_-, P^\perp_+$) to form triangular/quadrilateral faces [S1].

3. **Refinement Loop:**
   * **Evaluate Deviation:** For each triangle in the current mesh, calculate the deviation metric $\delta$ [S1].
   * **Populate Queue:** Insert triangles into max-heap $Q$ sorted by $\delta$ [S1].
   * **Iterate:** While $k < k_{max}$ and $Q$ is not empty:
     1. Pop triangle $\Delta_c$ with maximum deviation $\delta_c$ from $Q$ [S1].
     2. If $\delta_c < \epsilon$ (convergence threshold), break [S1].
     3. **Identify Insertion Point:**
        * Calculate the dual point (circumcenter) of the tetrahedron in `m_T` that contains $\Delta_c$ (or the relevant cell) [S2, unofficial].
        * Create a `Candidate` with the tetrahedron's vertex handles, the dual point position, and a score derived from $\delta_c$ [S2, unofficial].
        * Push `Candidate` to `m_refinement_candidates` [S2, unofficial].
     4. **Insert Point:**
        * Pop highest-scoring `Candidate` from `m_refinement_candidates` [S2, unofficial].
        * Let the candidate point be $\mathbf{p}_{new}$ and its SDF value be $d_{new} = \phi(\mathbf{p}_{new})$ [S2, unofficial].
        * Compute weight $w_{new} = d_{new}^2$ (if `is_delaunay` is false) or $0$ [S2, unofficial].
        * Insert weighted point $(\mathbf{p}_{new}, w_{new})$ into `m_T` [S2, unofficial].
     5. **Update:**
        * Find all finite cells incident to the new vertex in `m_T` [S2, unofficial].
        * For each incident cell, check for sign flips in SDF values [S2, unofficial].
        * If a sign flip exists, compute its dual point, create a new `Candidate`, and push to `m_refinement_candidates` [S2, unofficial].
        * Re-evaluate the deviation $\delta$ for affected triangles in the mesh and update $Q$ [S1].

### Formulas

**Weight Assignment:**
$$
w = \begin{cases} 
\phi(\mathbf{p})^2 & \text{if } \text{is\_delaunay} = \text{false} \\
0 & \text{if } \text{is\_delaunay} = \text{true}
\end{cases}
$$
where $\phi(\mathbf{p})$ is the signed distance value at point $\mathbf{p}$ [S2, unofficial].

**Deviation Metric:**
The deviation of a triangle $\Delta$ from the zero-level set is approximated by:
$$
\delta(\Delta) \approx \sum_{i=1}^3 A_i \left| \nabla \phi(\mathbf{c}_i) - (\nabla \phi(\mathbf{c}_i) \cdot \hat{\mathbf{n}}) \hat{\mathbf{n}} \right|
$$
where:
* $A_i$ is the area of the $i$-th sub-triangle formed by partitioning $\Delta$ with angle bisectors [S1].
* $\mathbf{c}_i$ is the centroid of the $i$-th sub-triangle [S1].
* $\nabla \phi(\mathbf{c}_i)$ is the SDF gradient at $\mathbf{c}_i$ [S1].
* $\hat{\mathbf{n}}$ is the unit normal of triangle $\Delta$ [S1].

**Dual Vertex Weight (for Regular Triangulation):**
When computing the dual point for a cell, the weight associated with the dual vertex in the power diagram context is:
$$
w_{dual} = \frac{1}{4} \sum_{i=0}^3 \left( \| \mathbf{p}_{dual} - \mathbf{p}_i \|^2 - w_i \right)
$$
where $\mathbf{p}_{dual}$ is the dual point, $\mathbf{p}_i$ are the cell vertices, and $w_i$ are their weights [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq
import math

def compute_deviation(triangle_verts, grad_func):
    """Computes deviation metric delta from [S1].
    Partitions triangle into 3 sub-triangles via angle bisectors,
    assumes constant gradient in each, and sums weighted orthogonal gradient components."""
    # Standard geometric subdivision to get A_i and c_i for i=1..3
    # delta = sum(A_i * |grad(c_i) - (grad(c_i) . n) * n|)
    # Implementation details for subdivision are standard computational geometry [G].
    return 0.0  # Sources do not provide the exact subdivision code.

def has_sign_flip(sdf_values):
    """Checks if tetrahedron vertices have mixed SDF signs [S2, unofficial]."""
    return any(v >= 0.0 for v in sdf_values) and any(v < 0.0 for v in sdf_values)

def incremental_contouring(sdf_func, grad_func, N=10, max_refinement=1000, is_delaunay=False):
    # 1. Initialization
    grid_points = []
    for x in range(N):
        for y in range(N):
            for z in range(N):
                px = (x / (N - 1)) * 2 - 1
                py = (y / (N - 1)) * 2 - 1
                pz = (z / (N - 1)) * 2 - 1
                grid_points.append((px, py, pz))
    
    m_T = WeightedTriangulation()
    for i, p in enumerate(grid_points):
        d = sdf_func(p)
        w = d * d if not is_delaunay else 0.0
        m_T.insert(p, w, i)  # Fixed: matches signature insert(p, w, idx)
        
    current_mesh = []
    for tet in m_T.finite_tetrahedra():
        sdf_vals = [sdf_func(m_T.vertex(v)) for v in tet.vertices]
        if has_sign_flip(sdf_vals):
            triangles = extract_contour(tet, sdf_vals)
            current_mesh.extend(triangles)
            
    deviation_queue = []
    refinement_queue = []
    
    for tri in current_mesh:
        delta = compute_deviation(tri.vertices, grad_func)
        heapq.heappush(deviation_queue, (-delta, tri))
        
    for step in range(max_refinement):
        if not deviation_queue:
            break
            
        neg_delta, worst_tri = heapq.heappop(deviation_queue)
        max_delta = -neg_delta
        
        if max_delta < 1e-6:
            break
            
        tet_handles = m_T.find_tetrahedra_containing(worst_tri)
        
        for tet_h in tet_handles:
            tet_verts = m_T.tetrahedron_vertices(tet_h)
            sdf_vals = [sdf_func(m_T.vertex(v)) for v in tet_verts]
            
            if has_sign_flip(sdf_vals):
                dual_point = m_T.dual(tet_h)
                score = max_delta
                candidate = Candidate(tet_verts[0], tet_verts[1], tet_verts[2], tet_verts[3], dual_point, score)
                heapq.heappush(refinement_queue, (-candidate.score, candidate))
                
        if refinement_queue:
            neg_score, best_candidate = heapq.heappop(refinement_queue)
            new_point = best_candidate.point
            new_d = sdf_func(new_point)
            new_w = new_d * new_d if not is_delaunay else 0.0
            new_index = len(m_T.points)
            m_T.insert(new_point, new_w, new_index)
            
            incident_cells = m_T.incident_cells(new_index)
            
            for cell in incident_cells:
                cell_verts = m_T.tetrahedron_vertices(cell)
                cell_sdf = [sdf_func(m_T.vertex(v)) for v in cell_verts]
                if has_sign_flip(cell_sdf):
                    cell_dual = m_T.dual(cell)
                    cell_score = compute_deviation([], grad_func)
                    new_candidate = Candidate(cell_verts[0], cell_verts[1], cell_verts[2], cell_verts[3], cell_dual, cell_score)
                    heapq.heappush(refinement_queue, (-new_candidate.score, new_candidate))
                    
            # Update mesh and deviation queue for affected regions
            # Re-run contour extraction locally for affected regions
            # Re-evaluate deviation for affected triangles and update deviation_queue
            pass
            
    return current_mesh
```

### Parameters
* `N`: Initial grid resolution per dimension. Default: 10 [S2, unofficial].
* `max_refinement`: Maximum number of refinement steps. Default: 1000 [S2, unofficial].
* `is_delaunay`: Boolean. If true, uses pure Delaunay ($w=0$). If false, uses Regular Triangulation ($w=d^2$). Default: false [S2, unofficial].
* `k_max`: Maximum number of inserted points. Not explicitly used as a loop counter in [S2, unofficial] but mentioned in [S1] as a convergence criterion.

### Edge Cases and Pitfalls
* **Geometric Instabilities:** Direct dualization of the power diagram can produce zigzag artifacts. The method avoids this by extracting the mesh from the regular Delaunay tetrahedralization (dual) or using primal contouring/marching tets on the triangulation [S1][S2, unofficial].
* **Gradient Accuracy:** For neural SDFs, gradients are not strictly unit-length, making surface projections inaccurate. The method remains robust because adaptive sampling prioritizes the zero-level set [S1].
* **Sign Flip Detection:** Must check all four vertices of a tetrahedron. Use a threshold (e.g., $\ge 0$) for positive classification [S2, unofficial].
* **Grid Normalization:** Input mesh vertices must be normalized (centered and scaled) before SDF evaluation to ensure consistent coordinate ranges [S2, unofficial].

## Operating characteristics

**Time and Memory Complexity:**
* Time complexity scales approximately linearly with the number of points $O(n)$ due to the localized update strategy of the Delaunay triangulation [S1].
* Memory usage is Not given in the sources.

**Performance:**
* Outperforms Marching Cubes, Dual Contouring, and RFTA in reconstruction quality (Chamfer Distance) for the same number of points or resolution [S1].
* Successfully captures intricate details and cavities that RFTA misses [S1].
* The method preserves topology and fine geometric details better than McGrids, as its normal-based detection mechanism successfully identifies extraction errors in extreme cases like models with small radii, which McGrids fails to detect [S1].

**Strengths:**
* Adaptive refinement focuses computational resources on complex areas [S1].
* Preserves topology and fine geometric details [S1].
* Supports incremental updates efficiently [S1].

**Limitations:**
* Requires SDF gradient information for the deviation metric and projection points [S1].
* More complex implementation than uniform grid methods [S1].

## Background

**Origin:**
The method was introduced in "Power Diagram Enhanced Adaptive Isosurface Extraction From Signed Distance Fields" [S1]. It builds on the concept of using power diagrams (regular triangulations) to encode distance information from SDF samples [S2, unofficial].

**History:**
It addresses limitations of static extraction methods (Marching Cubes, Dual Contouring) which struggle with detail preservation and topology at low resolutions. It also improves upon progressive methods like McGrids by utilizing gradient information and power diagram weights for more accurate surface inference [S1].

**Usage:**
Implemented in C++ using CGAL for triangulation and libigl for SDF evaluation [S2, unofficial]. Applied to SIREN-based SDFs and VolSDF [S1].

## Sources

[S1] Power Diagram Enhanced Adaptive Isosurface Extraction From Signed Distance Fields., https://doi.org/10.1109/tvcg.2026.3685989, fetched 2026-10-26
[S2] maxkohlbrenner/sdf-weighted-delaunay, https://github.com/maxkohlbrenner/sdf-weighted-delaunay, fetched 2026-10-27 (unofficial)
