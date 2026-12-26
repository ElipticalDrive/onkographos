# Viewpoint-dependent subdivision of non-planar faces

Also called: Bow-tie polygon handling, Non-Planar Face Subdivision Strategy, Subdividing Non-Planar Quadrilaterals, Tetrahedral Subdivision for Non-Planar Faces, Tetrahedral subdivision for non-planar quads, Viewpoint-dependent tetrahedral subdivision

## Overview
This method handles non-planar quadrilateral faces in curvilinear or unstructured grids by subdividing only those faces and cells that cause visibility sorting failures or "bow-tie" projections for a specific viewpoint [S1][S2][S4, unofficial][S5, unofficial]. It solves the problem where a viewing ray intersects the same non-planar face twice, making back-to-front compositing impossible [S1][S4, unofficial]. Unlike view-independent methods that always subdivide all non-planar faces, this approach is viewpoint-dependent, subdividing only "problem" cells to minimize polygon count and rendering overhead [S1][S4, unofficial].

## How it works
**Inputs:**
- Grid vertices: Array of 3D positions $\mathbf{P}_i$ and scalar values $s_i$ [S1][S2][S5, unofficial].
- Cells: List of cells, each defined by an ordered list of vertex indices [S1][S2][S5, unofficial].
- Transfer functions: Linear or piecewise linear mappings from scalar $s$ to RGB color and differential opacity $\tau$ [S4, unofficial].
- Viewpoint: Camera position $\mathbf{V}$ and projection parameters [G].

**Outputs:**
- A set of polygons (triangles, quads, or tetrahedral projections) ready for rasterization and compositing [S4, unofficial].

**Data Structures:**
- **Vertex List:** Stores $\mathbf{P}_i$ and $s_i$ [S1][S2][S5, unofficial].
- **Cell Structure (`NewCell`):**
  - `subdivided`: Boolean flag indicating if the cell is currently subdivided into tetrahedra for the current view [S4, unofficial].
  - `oldsubdivided`: Boolean flag tracking subdivision state from the previous frame [S4, unofficial].
  - `numbInbound`: Integer count of incoming edges for the directed graph sort [S4, unofficial].
  - `type`: Enum identifying the cell topology (e.g., hexahedron, tetrahedron) [S4, unofficial].
  - `vertex_indices`: Array of vertex indices defining the cell topology [S4, unofficial].
- **Face Diagonals:** Implicitly defined by the lowest-index vertex rule; no explicit storage needed if recomputed or cached per face [S1][S2][S4, unofficial].

**Steps:**
1. **Face Triangulation (Consistent Subdivision):** For every quadrilateral face shared by two cells, determine the diagonal [S4, unofficial]. The diagonal must connect the vertex with the lowest index in the face's vertex list to the opposite vertex [S2]. This ensures that both adjacent cells agree on the triangulation of the shared face [S1][S2][S4, unofficial].
2. **Problem Cell Detection:** A cell is a "problem cell" if a viewing ray can intersect it in more than one disjoint segment [S4, unofficial]. This occurs if the ray intersects multiple triangles of the cell's triangulated boundary in a way that implies entering and exiting the cell multiple times [S1][S2][S4, unofficial]. Test using the plane equations of the triangulated faces and the relative positions of $\mathbf{V}$ and the cell vertices [S1][S2][S5, unofficial]. Also mark cells containing contour surfaces or transfer function breakpoints as problem cells [S1][S2][S5, unofficial].
3. **Cell Subdivision (if Problem Cell):** If a cell is marked as a problem cell, subdivide it into tetrahedra [S2]. Identify the vertex $v_{cell\_min}$ with the lowest index among all vertices of the cell [S1][S2][S5, unofficial]. For each face of the cell that does not contain $v_{cell\_min}$, the face has been split into triangles by the lowest-index vertex rule [S1]. Create tetrahedra by connecting $v_{cell\_min}$ to each of these triangles [S2]. This decomposition is consistent with the face triangulation because $v_{cell\_min}$ is also the lowest-index vertex for any face sharing it [S1][S2][S5, unofficial]. If the cell contains contour surfaces or transfer function breakpoints, further subdivide the resulting tetrahedra into slabs based on the contour planes or breakpoint scalar values [S1][S2][S5, unofficial].
4. **Projection and Polygon Generation:** Project the cell (or its tetrahedral subdivisions) onto the image plane [S4, unofficial]. The projected edges divide the image plane into polygons (triangles and quadrilaterals) [S4, unofficial]. For non-subdivided cells, the projection is of the original polyhedron [G]. For subdivided cells, the projection is of the constituent tetrahedra [S4, unofficial].
5. **Attribute Computation:** For each polygon, compute vertex attributes: RGB color, integrated opacity $\alpha$, and ray segment length $l$ (or differential opacity $\tau$) at the front and back endpoints of the viewing ray segment through the cell [S3, book][S4, unofficial]. Profile vertices (silhouette): set color from scalar $s$, set integrated opacity $\alpha = 0$ [S3, book]. Thick vertices (interior to a face): compute the back endpoint's $z$, color, and $\tau$ by interpolating across the subdivided face (using the diagonal from Step 1) [S3, book][S4, unofficial]. Compute integrated opacity $\alpha = 1 - e^{-\tau \cdot l}$, where $\tau = (\tau_f + \tau_b)/2$ and $l$ is the ray segment length [S3, book][S4, unofficial]. Compute color as the average of front and back colors [S3, book] or analytically integrated color divided by $\alpha$ [S3, book]. Approximate $l$ in perspective views by computing it at vertices and interpolating linearly across the polygon in screen space [S3, book][S4, unofficial].
6. **Sorting:** Sort cells (or tetrahedra) back-to-front using the MPVO (Minimum Perpendicular Volume Order) algorithm or variants [S4, unofficial]. Construct a directed graph where edges represent shared faces, directed towards the cell containing the viewpoint relative to the face plane [S4, unofficial]. Handle gaps using exterior face sorting or A-buffer accumulation [S4, unofficial]. For subdivided cells, the BSP-MPVO algorithm may be used, where exterior triangles point to subface structures [S3, book].
7. **Rendering and Compositing:** Render polygons using standard graphics hardware. Interpolate RGB, $\alpha$, and $z$ linearly across polygons in screen space using Gouraud shading [S3, book][S4, unofficial]. Composite using the standard alpha blending equation. For non-linear opacity integration errors (Mach bands), use texture mapping in orthogonal views: specify $z$ and $\tau$ as texture coordinates, interpolate linearly, and extract $\alpha$ from a preloaded 2D texture map with values $1 - e^{-\tau}$ [S3, book]. In perspective views, this is an approximation [S3, book].

**Formulas:**
- Integrated opacity: $\alpha = 1 - e^{-\tau \cdot l}$, where $\tau = (\tau_f + \tau_b)/2$ is the average differential opacity, and $l$ is the ray segment length [S4, unofficial].
- Compositing: $\text{RGB}_{\text{new}} = (1 - \alpha) \times \text{RGB}_{\text{old}} + \alpha \times \text{RGB}_{\text{polygon}}$ [S3, book].
- Texture map values: $1 - e^{-\tau}$ [S3, book].

**Parameters:**
- Transfer functions: Linear or piecewise linear mappings from scalar $s$ to RGB and $\tau$ [S4, unofficial].
- Viewpoint: Camera position $\mathbf{V}$ and projection parameters [G].

**Edge cases and pitfalls:**
- Non-planar faces cause visibility cycles where a ray intersects the same face twice, making back-to-front sorting impossible without subdivision [S4, unofficial].
- Hardware color interpolation is inconsistent with analytic integration unless strict conditions are met (orthogonal view, planar faces, linear scalar, constant color per cell) [S4, unofficial].
- Subdividing all quadrilaterals increases polygon count (e.g., 7 to 25 for a hexahedron) and OpenGL data output, though fragment count remains the same [S4, unofficial].
- A single polygon from a non-subdivided view may overlap several polygons from a fully subdivided view, causing gaps or overlaps in ray segments and volume rendering errors [S4, unofficial].
- Perspective views require approximations for $\tau$ and $l$ interpolation, which can introduce Mach bands [S3, book][S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_cell(cell, viewpoint, grid):
    # Step 1: Consistent face triangulation
    for face in cell.faces:
        if len(face.vertex_indices) == 4:
            indices = face.vertex_indices
            min_idx = min(indices)
            min_pos = indices.index(min_idx)
            face.diagonal = (min_pos, (min_pos + 2) % 4)
            face.triangulate()

    # Step 2: Problem cell detection
    is_problem = False
    for face in cell.faces:
        plane_eq = compute_plane_from_vertices(face.vertices)
        # Test if viewing ray intersects cell in >1 segment using plane equations and vertex locations [S1]
        if ray_intersects_multiple_segments(plane_eq, viewpoint, cell.vertices):
            is_problem = True
            break
    if cell.scalar_range_contains_breakpoints():
        is_problem = True

    # Step 3: Cell subdivision
    if is_problem:
        cell_min_idx = min(cell.vertex_indices)
        cell_min_vertex = grid.vertices[cell_min_idx]
        tetrahedra = []
        for face in cell.faces:
            if cell_min_idx not in face.vertex_indices:
                for tri in face.triangles:
                    tetrahedra.append([cell_min_vertex] + tri.vertices)
        slabs = []
        for tet in tetrahedra:
            # Interpolate scalar linearly; contour surfaces form parallel polygons (slabs) [S1]
            slabs.extend(subdivide_tetrahedra_by_contours(tet, cell.scalar_field))
        return slabs
    else:
        return [cell]

def compute_plane_from_vertices(vertices):
    v0, v1, v2 = vertices[0], vertices[1], vertices[2]
    n = cross(v1 - v0, v2 - v0)
    return (n.x, n.y, n.z, -dot(n, v0))

def ray_intersects_multiple_segments(plane_eq, viewpoint, cell_vertices):
    # Geometric test using plane equations and vertex locations [S1]
    # Not given in the sources.
    return False

def subdivide_tetrahedra_by_contours(tetrahedron, scalar_field):
    # Interpolate scalar linearly; contour surfaces form parallel polygons (slabs) [S1]
    # Not given in the sources.
    return []

def render_polygon(polygon, viewpoint, grid):
    # Step 5: Attribute computation
    front_pt = polygon.front_face.closest_to(viewpoint)
    back_pt = polygon.back_face.interpolate_z(viewpoint)
    
    for vertex in polygon.vertices:
        vertex.color = (front_pt.color + back_pt.color) / 2.0
        tau = (front_pt.tau + back_pt.tau) / 2.0
        vertex.alpha = 1.0 - exp(-tau * vertex.length)
        vertex.z = (front_pt.z + back_pt.z) / 2.0

    # Step 7: Rasterize and Composite
    rasterize_polygon(polygon)
    composite(polygon.alpha, polygon.color)

def rasterize_polygon(polygon):
    # Interpolate RGB, alpha, z linearly across polygon in screen space [S3, book][S4, unofficial]
    pass

def composite(alpha, color):
    # RGB_new = (1 - alpha) * RGB_old + alpha * RGB_polygon [S3, book]
    pass
```

## Subtopics

### [Hexahedron Projection for Curvilinear Grids](1111-hexahedron-projection-for-curvilinear-grids.md)
Hexahedron Projection is a direct volume rendering method that classifies the 2D projections of hexahedral cells from curvilinear grids into specific topological cases, then renders them as pre-defined triangle fans or strips. It solves the problem of rendering non-planar quadrilateral faces in curvilinear grids without the computational geometry complexity of general line-sweep subdivision. Unlike its sibling [Per-vertex edge classification for view-independent cell projection](1503-per-vertex-edge-classification-for-view-independent-cell-pro.md), which is view-independent, this method relies on the specific 2D projection topology to determine the subdivision. It offers a significant speedup over subdividing all cells into tetrahedra by minimizing vertex and fragment operations for the majority of cells. Choose this method when rendering curvilinear grids where maintaining cell integrity is prioritized over general tetrahedral decomposition.

### [Per-vertex edge classification for view-independent cell projection](1503-per-vertex-edge-classification-for-view-independent-cell-pro.md)
This method avoids defects in per-vertex classification during rasterization by ensuring that at least one vertex on a shared edge carries the correct visibility classification of the adjacent face. It addresses artifacts caused by per-vertex computations where edge visibility is ambiguous, ensuring the correct classification affects the entire edge during rasterization. Unlike [Viewpoint-dependent subdivision of non-planar faces](835-viewpoint-dependent-subdivision-of-non-planar-faces.md), which subdivides non-planar faces based on the viewpoint, this method relies on vertex attributes to propagate visibility information across shared edges in a view-independent manner. Choose this method when avoiding viewpoint-dependent recomputation is necessary while maintaining edge consistency.

### [Consistent Tetrahedral Subdivision](6378-consistent-tetrahedral-subdivision.md)
Consistent Tetrahedral Subdivision decomposes non-convex problem cells, such as hexahedra with non-planar quadrilateral faces, into tetrahedra using diagonals that are consistent across shared faces. It solves visibility sort failures and geometric gaps or overlaps in curvilinear grid rendering by ensuring that adjacent cells sharing a quadrilateral face agree on the diagonal used to split that face, without requiring explicit mesh connectivity data. Unlike [Viewpoint-dependent subdivision of non-planar faces](835-viewpoint-dependent-subdivision-of-non-planar-faces.md), which subdivides problematic cells based on the viewpoint, this method enforces geometric consistency across the entire mesh. Choose this method when rendering curvilinear grids where inter-cell geometric continuity is critical.

### [Problem Cell Subdivision for Curvilinear Grids](6388-problem-cell-subdivision-for-curvilinear-grids.md)
Problem Cell Subdivision is a method for rendering curvilinear hexahedral grids by temporarily subdividing only those cells that cause visibility sort failures due to non-planar faces. It solves the problem of self-intersecting or multi-segment ray intersections in distorted meshes by identifying "problem cells" and converting them into tetrahedra, while leaving the rest of the mesh as quadrilaterals. Unlike [Consistent Tetrahedral Subdivision](6378-consistent-tetrahedral-subdivision.md), which subdivides all cells, this approach minimizes rasterization overhead by avoiding the conversion of non-problematic cells, which would otherwise increase polygon counts and pixel coverage significantly. Choose this method when rendering distorted meshes where performance optimization requires minimizing polygon counts.

## Operating characteristics
- **Time Complexity:** Detection of problem cells is $O(1)$ per cell using plane equations [S1]. Subdivision is only performed on problem cells. Sorting is $O(N)$ with MPVO [S4, unofficial]. Rendering is proportional to the number of projected polygons [S4, unofficial].
- **Memory Complexity:** Requires storing grid topology and potentially subdivided cells. The BSP-MPVO variant may require additional memory for the BSP tree [S3, book].
- **Performance:** Faster than subdividing all cells into tetrahedra because only problem cells are subdivided [S1][S4, unofficial]. However, subdividing all quadrilaterals increases polygon count (e.g., 7 to 25 polygons for a hexahedron) and OpenGL data output, though fragment count remains the same [S4, unofficial].
- **Strengths:** Handles general curvilinear and unstructured grids directly without resampling [S4, unofficial]. Avoids visibility cycles and bow-tie artifacts [S1][S4, unofficial]. Consistent face triangulation prevents gaps/overlaps between adjacent cells [S1][S4, unofficial].
- **Limitations:** Approximations in perspective views (linear interpolation of $\tau$ and $l$) can introduce errors like Mach bands [S3, book][S4, unofficial]. Hardware color interpolation is not mathematically equivalent to analytic integration unless strict conditions are met (orthogonal view, planar faces, linear scalar, constant color per cell) [S4, unofficial].
- **When to use:** Curvilinear or unstructured grids with non-planar faces where visibility sorting is critical [S4, unofficial].
- **When not to use:** Regular grids (use ray casting or texture-based methods) or when high accuracy in perspective views with non-linear transfer functions is required without hardware approximations [S3, book][S4, unofficial].

## Background
The method was developed to address the limitations of cell projection on curvilinear and unstructured grids, where faces are not necessarily planar [S1][S4, unofficial]. It builds on earlier work by Shirley and Tuchman [S3, book] and the MPVO sorting algorithm [S4, unofficial]. The specific viewpoint-dependent subdivision strategy for non-planar faces was introduced in the context of volume rendering for curvilinear grids [S1][S2][S5, unofficial]. It allows for direct rendering of complex geometries like airplane wings or ship hulls without resampling [S4, unofficial].

## Sources
[S1] Volume rendering for curvilinear and unstructured grids, https://doi.org/10.1109/cgi.2003.1214468, fetched 2026-10-24
[S2] Volume Rendering for Curvilinear and Unstructured Grids, https://www.sci.utah.edu/~csilva/papers/cgi2003.pdf, fetched 2026-10-27
[S3] Cell projection of meshes with non-planar faces, https://digital.library.unt.edu/ark:/67531/metadc1408947/?q=projected tetrahedra, fetched 2026-10-28 (book)
[S4] Cell projection of meshes with nonplanar faces, https://www.sciweavers.org/publications/cell-projection-meshes-non-planar-faces, fetched 2026-10-29 (unofficial)
[S5] Volume rendering for curvilinear and unstructured grids, https://www.researchgate.net/publication/4023713_Volume_rendering_for_curvilinear_and_unstructured_grids, fetched 2026-10-30 (unofficial)
