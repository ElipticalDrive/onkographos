# Marching Cubes for EB Generation

Also called: MC33, Marching-Cubes Geometry Generation

## Overview
An algorithm to generate Embedded Boundary (EB) geometry on Cartesian grids by resolving a surface using the Marching Cubes 33 (MC33) lookup tables, computing volume/area fractions, centroids, normals, and connectivity [S1, unofficial]. It sets itself apart from its sibling methods by enforcing exact Cartesian-edge intersections via root finding or geometric intersection rather than relying on linear interpolation of sampled level-set values, thereby avoiding the positional inconsistency inherent in sampled signed-distance fields [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** A geometry source defined as either an implicit function $f(\mathbf{x})$ or a triangulated surface (STL); a 3D Cartesian grid with cubic cells ($\Delta x = \Delta y = \Delta z$); an isolevel (typically 0 for signed distance fields) [S1, unofficial].
*   **Outputs:** A single-valued EB dataset consisting of volume fractions, area fractions, centroids, boundary normals, and connectivity for each cell and face [S1, unofficial].

**Data Structures**
*   **MCFab:** A data structure storing resolved MC33 face-connectivity decisions and cached edge intersections (normalized crossing locations) shared by downstream geometry calculations (MC vertices, face apertures, edge centroids, cell moments) [S1, unofficial].
*   **Geometry-Source Adapters:** Generic adapters (found in `AMBeX_EB2_Level_MC.H/.cpp`) that reuse the shop's `fillFab` and `getIntercept` methods for implicit functions, while sources providing their own MC sampling (e.g., `STLtools`) are used directly [S1, unofficial].

**Parameters**
*   `eb2.geometry_method = marching_cubes`: Runtime parameter to select the MC generator. Applies to built-in implicit functions, user-defined implicit functions (`EB2::makeShop`), and STL files. Ignored for `eb2.geom_type = chkpt_file` [S1, unofficial].
*   `eb2.mc_stl_file`: Optional runtime parameter to write the MC triangulation as an ASCII STL file via `WriteEBSurfaceSTL` [S1, unofficial].
*   `eb2.small_volfrac`: Threshold for small cell cleanup [S1, unofficial].
*   `eb2.maxiter`: Maximum iterations for cleanup [S1, unofficial].
*   `eb2.cover_multiple_cuts`: Controls whether unsupported faces and cells may be repaired (set to 1 to match existing behavior for covering geometry that cannot be represented as a single-valued cell) [S1, unofficial].

**Steps**
1.  **Level Set Construction:** Build a nodal level set from the geometry source [S1, unofficial].
    *   For implicit functions: Sample $f(\mathbf{x})$ without clamping sample positions to the domain. Snap nodes that lie on the surface within roundoff to exact zero [S1, unofficial].
    *   For STL: Use a narrow-band level set where exact distance values are retained on cut-cell interpolation and vertex-normal stencils, while only the inside/outside classification is retained farther from the interface [S1, unofficial].
2.  **Exact Edge Intersection Resolution:** Resolve the surface position on every Cartesian edge to avoid linear interpolation errors [S1, unofficial].
    *   Identify sign-changing edges [S1, unofficial].
    *   For implicit functions: Find the crossing of every sign-changing edge by Brent root finding on the function $f(\mathbf{x}) = 0$ [S1, unofficial].
    *   For STL input: Intersect the edge with the original triangles using `STLtools::fillMarchingCubesEdgeIntersections` [S1, unofficial].
    *   If root finding fails, fall back to linear interpolation [S1, unofficial].
    *   Store the normalized crossing locations in the `MCFab` [S1, unofficial].
    *   If cleanup places the interface exactly on an edge endpoint, use the exact-zero endpoint [S1, unofficial].
3.  **MC33 Lookup and Connectivity:** Resolve the surface topology within each voxel using MC33 lookup tables [S1, unofficial].
    *   Determine the topology of the isosurface intersection with the cube based on the scalar values at the cube's vertices relative to the isolevel [Parent].
    *   Store resolved MC33 face-connectivity decisions in `MCFab` structures for use when constructing Cartesian face apertures [S1, unofficial].
    *   Use the cached edge intersections from Step 2 for MC vertices, face apertures, edge centroids, and cell moments, including ambiguous MC33 faces [S1, unofficial].
4.  **Geometry Computation:** Compute the complete single-valued EB dataset [S1, unofficial].
    *   Calculate volume and area fractions [S1, unofficial].
    *   Calculate centroids and boundary normals [S1, unofficial].
    *   Establish connectivity [S1, unofficial].
5.  **Validation and Cleanup:**
    *   Check for single-valued representation validity: faces containing more than one resolved fluid aperture; cells with invalid MC topology, multiple fluid components, or MC33 "tunnel" tilings whose fluid regions would only be joined through the cell interior; invalid face or cell geometry records; cut cells below `eb2.small_volfrac` [S1, unofficial].
    *   Iteratively remove small cells and geometry unsupported by the single-valued representation by moving incident fluid nodes to the interface [S1, unofficial].
    *   If `eb2.cover_multiple_cuts = 1`, repair unsupported faces and cells [S1, unofficial].
6.  **Extension (Optional):** If `extend_domain_face` is requested, extend the level set and exact transverse-edge intersections [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_eb_marching_cubes(grid, geometry_source, isolevel=0.0):
    # Step 1: Build Nodal Level Set
    nodal_values = {}
    for node in grid.nodes:
        if geometry_source.type == "IMPLICIT":
            val = geometry_source.evaluate(node)
            # Snap nodes on surface to exact zero within roundoff
            if abs(val) < 1e-12:
                val = 0.0
            nodal_values[node] = val
        elif geometry_source.type == "STL":
            # Narrow-band level set: exact distance near interface, sign far away
            nodal_values[node] = geometry_source.narrow_band_distance(node)

    # Initialize MCFab to store face connectivity and cached edge intersections
    mc_fab = MCFab(grid)

    # Step 2: Exact Edge Intersection Resolution
    for edge in grid.edges:
        v0, v1 = edge.vertices
        val0 = nodal_values[v0]
        val1 = nodal_values[v1]
        
        # Identify sign-changing edges
        if (val0 <= isolevel) != (val1 <= isolevel):
            # Resolve crossing against geometry source
            if geometry_source.type == "IMPLICIT":
                # [G] Brent root finding on f(x) = 0 along the edge parameterization
                crossing = brent_root_finding(geometry_source, edge, isolevel)
            elif geometry_source.type == "STL":
                # [G] Intersect edge with original triangles
                crossing = stltools_fill_marching_cubes_edge_intersections(edge, geometry_source)
            else:
                # Fallback to linear interpolation if root finding fails
                t = (isolevel - val0) / (val1 - val0)
                crossing = edge.point_at(t)
            
            # Store normalized crossing location in MCFab
            mc_fab.set_edge_intersection(edge, crossing)
        elif val0 == 0.0 or val1 == 0.0:
            # If cleanup places interface exactly on endpoint, use exact-zero endpoint
            mc_fab.set_edge_intersection(edge, edge.start if val0 == 0.0 else edge.end)

    # Step 3: MC33 Lookup and Connectivity
    for cell in grid.cells:
        # Determine topology based on vertex signs relative to isolevel
        vertex_signs = [1 if nodal_values[v] > isolevel else 0 for v in cell.vertices]
        # Compute 8-bit index for MC33 table
        index = sum(sign << i for i, sign in enumerate(vertex_signs))
        
        # Resolve face connectivity decisions
        face_decisions = mc33_table[index]
        # Store decisions in MCFab
        mc_fab.set_face_connectivity(cell, face_decisions)
        
        # Generate MC vertices using cached edge intersections
        mc_vertices = generate_mc_vertices(cell, mc_fab)
        # Compute cell moments and edge centroids using cached intersections
        compute_cell_moments(cell, mc_vertices, mc_fab)
        compute_edge_centroids(cell, mc_fab)

    # Step 4: Compute Complete EB Dataset
    eb_data = {
        "volume_fractions": compute_volume_fractions(grid, mc_fab),
        "area_fractions": compute_area_fractions(grid, mc_fab),
        "centroids": compute_centroids(grid, mc_fab),
        "normals": compute_boundary_normals(grid, mc_fab),
        "connectivity": compute_connectivity(grid, mc_fab)
    }

    # Step 5: Validation and Cleanup
    invalid_faces = check_multiple_apertures(grid, mc_fab)
    invalid_cells = check_invalid_topology(grid, mc_fab)
    small_cells = check_small_volfractions(grid, eb_data["volume_fractions"], threshold=eb2.small_volfrac)

    if invalid_cells or small_cells:
        eb_data = repair_unsupported_geometry(eb_data, mc_fab, 
                                             cover_multiple_cuts=eb2.cover_multiple_cuts,
                                             max_iter=eb2.maxiter)

    # Step 6: Extension (Optional)
    if extend_domain_face:
        eb_data = extend_level_set_and_intersections(eb_data, mc_fab)

    return eb_data

class MCFab:
    def __init__(self, grid):
        self.grid = grid
        self.edge_intersections = {}
        self.face_connectivity = {}
    def set_edge_intersection(self, edge, crossing):
        self.edge_intersections[edge] = crossing
    def get_edge_intersection(self, edge):
        return self.edge_intersections.get(edge)
    def set_face_connectivity(self, cell, decisions):
        self.face_connectivity[cell] = decisions

def brent_root_finding(func, edge, isolevel):
    # [G] Standard Brent's method for root finding on edge parameterization
    a, b = 0.0, 1.0
    fa = func(edge.point(a)) - isolevel
    fb = func(edge.point(b)) - isolevel
    while fa * fb > 0:
        b += 0.1
        fb = func(edge.point(b)) - isolevel
        if b > 1.0: break
    # [G] Apply Brent's method to find root t in [a, b]
    t = brent_method(func, edge, a, b, isolevel)
    return edge.point_at(t)

def stltools_fill_marching_cubes_edge_intersections(edge, stl_mesh):
    # [G] Standard ray-triangle intersection for STL geometry
    intersections = []
    for triangle in stl_mesh.triangles:
        hit = ray_triangle_intersection(edge, triangle)
        if hit:
            intersections.append(hit)
    if not intersections:
        return None
    return min(intersections, key=lambda p: p.distance_to_edge_start)

def generate_mc_vertices(cell, mc_fab):
    """Generate MC vertices using cached edge intersections."""
    vertices = []
    for edge in cell.edges:
        intersection = mc_fab.get_edge_intersection(edge)
        if intersection is not None:
            vertices.append(intersection)
    return vertices

def compute_volume_fractions(grid, mc_fab):
    """Compute volume fraction of fluid in each cell."""
    fractions = {}
    for cell in grid.cells:
        fractions[cell] = integrate_cut_cell_volume(cell, mc_fab)
    return fractions

def compute_area_fractions(grid, mc_fab):
    """Compute area fraction of fluid aperture on each face."""
    fractions = {}
    for face in grid.faces:
        fractions[face] = integrate_cut_face_area(face, mc_fab)
    return fractions

def compute_centroids(grid, mc_fab):
    """Compute centroids of cut cells and face apertures."""
    centroids = {}
    for cell in grid.cells:
        centroids[cell] = compute_volume_centroid(cell, mc_fab)
    for face in grid.faces:
        centroids[face] = compute_area_centroid(face, mc_fab)
    return centroids

def compute_boundary_normals(grid, mc_fab):
    """Compute normals of EB surfaces."""
    normals = {}
    for face in grid.faces:
        normals[face] = compute_face_normal(face, mc_fab)
    return normals

def compute_connectivity(grid, mc_fab):
    """Compute connectivity of EB cells and faces."""
    connectivity = {}
    for cell in grid.cells:
        connectivity[cell] = get_neighbor_cells(cell, mc_fab)
    return connectivity

def check_multiple_apertures(grid, mc_fab):
    """Check for faces containing more than one resolved fluid aperture."""
    invalid = []
    for face in grid.faces:
        if mc_fab.count_fluid_apertures(face) > 1:
            invalid.append(face)
    return invalid

def check_invalid_topology(grid, mc_fab):
    """Check for invalid MC topology, multiple fluid components, or tunnel tilings."""
    invalid = []
    for cell in grid.cells:
        if not mc_fab.is_valid_topology(cell):
            invalid.append(cell)
    return invalid

def check_small_volfractions(grid, volume_fractions, threshold):
    """Check for cut cells below volume fraction threshold."""
    small = []
    for cell, frac in volume_fractions.items():
        if frac < threshold:
            small.append(cell)
    return small

def repair_unsupported_geometry(eb_data, mc_fab, cover_multiple_cuts, max_iter):
    """Repair small cells and unsupported geometry."""
    for iteration in range(max_iter):
        # Move incident fluid nodes to interface
        eb_data = move_nodes_to_interface(eb_data, mc_fab)
        # Check for remaining unsupported geometry
        if not check_unsupported_geometry(eb_data):
            break
        if cover_multiple_cuts:
            # Cover unsupported faces and cells
            eb_data = cover_unsupported_faces(eb_data, mc_fab)
    return eb_data

def extend_level_set_and_intersections(eb_data, mc_fab):
    """Extend level set and exact transverse-edge intersections."""
    eb_data["level_set"] = extend_level_set_to_boundary(eb_data["level_set"])
    for edge in mc_fab.edges:
        if edge.is_transverse_boundary:
            mc_fab.set_edge_intersection(edge, extend_edge_intersection(edge))
    return eb_data
```

## Subtopics

### Cubical Marching Squares Algorithm
Not given in the sources. [Link](941-cubical-marching-squares-algorithm.md)

### Primal Grid Marching Cubes
Not given in the sources. [Link](1211-primal-grid-marching-cubes.md)

### Marching Cubes 2
Not given in the sources. [Link](1393-marching-cubes-2.md)

### Topological Correctness Guarantees
Not given in the sources. [Link](1796-topological-correctness-guarantees.md)

### Node Mesh Generation
Not given in the sources. [Link](2112-node-mesh-generation.md)

### Snap Marching Cubes
Not given in the sources. [Link](2181-snap-marching-cubes.md)

### Marching Cubes Lookup and Configuration
Not given in the sources. [Link](2518-marching-cubes-lookup-and-configuration.md)

### Voxel Chunk Meshing with Culling
Not given in the sources. [Link](2523-voxel-chunk-meshing-with-culling.md)

### Simplified Marching Cubes
Not given in the sources. [Link](3759-simplified-marching-cubes.md)

### Preprocessed Marching Cubes
Not given in the sources. [Link](3765-preprocessed-marching-cubes.md)

### Bitwise Marching Cubes
Not given in the sources. [Link](7374-bitwise-marching-cubes.md)

### Extended Marching Cubes with Error Information
Not given in the sources. [Link](11167-extended-marching-cubes-with-error-information.md)

### Regular Isosurface Extraction
Not given in the sources. [Link](13552-regular-isosurface-extraction.md)

### GPU Marching Cubes
Not given in the sources. [Link](16977-gpu-marching-cubes.md)

### Marching Cubes (Lewiner variant)
Not given in the sources. [Link](18283-marching-cubes-lewiner-variant.md)

### Volume Extraction
Not given in the sources. [Link](18588-volume-extraction.md)

### Bump-based Marching Cubes
Not given in the sources. [Link](19596-bump-based-marching-cubes.md)

### Batched Marching Cubes
Not given in the sources. [Link](19943-batched-marching-cubes.md)

### Sharp Conservative Offset for Marching Cubes
Not given in the sources. [Link](23568-sharp-conservative-offset-for-marching-cubes.md)

### Locally Adaptive Marching Cubes
Not given in the sources. [Link](24196-locally-adaptive-marching-cubes.md)

## Operating characteristics
*   **Time and Memory Complexity:** The algorithm processes each voxel independently, making it linear in the number of voxels $O(N)$ for time and memory, where $N$ is the number of cells in the grid. The use of cached edge intersections in `MCFab` reduces redundant calculations [S1, unofficial].
*   **Measured Performance:** The EB produced by Marching Cubes is reported to be "much better" than the existing legacy method, implying improved accuracy and potentially better mesh quality [S1, unofficial].
*   **Scaling:** The method applies to the finest level and to any coarse level that is rebuilt from the geometry description. Coarse levels obtained by coarsening are unaffected [S1, unofficial].
*   **Strengths:** Exact edge intersections avoid positional inconsistencies from linear interpolation. Single-valued representation checks ensure topological validity. Support for implicit functions and STL inputs.
*   **Limitations:** Only available in 3D on Cartesian grids with cubic cells ($\Delta x = \Delta y = \Delta z$). Incompatible with `BuildMultiValuedMultiCut`. Requires root finding or geometric intersection, which can be more computationally expensive than simple linear interpolation.
*   **When to use:** When high-fidelity EB geometry is required on 3D Cartesian grids with cubic cells, and exact surface positioning is critical.
*   **When not to use:** When working with non-cubic grids, multi-valued cuts, or 2D domains.

## Background
This method was introduced in the AMReX framework via Pull Request #5607 by ankithadas in August 2026. It extends the existing Marching Cubes algorithm (#4778) to EB generation, providing a more accurate alternative to the legacy EB2 construction [S1, unofficial]. It is used in AMReX for EB generation on 3D Cartesian grids with cubic cells, including tests for various geometries such as boxes, spheres, gyroids, and STL files [S1, unofficial].

## Sources
[S1] Marching Cubes for EB Generation, https://github.com/AMReX-Codes/amrex/pull/5607, fetched 2026-10-26 (unofficial)
