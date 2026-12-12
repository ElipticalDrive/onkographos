# Adaptive Subdivision in DiffTetVR

Also called: Adaptive Mesh Refinement, Adaptive tetrahedral subdivision, Gradient-based mesh refinement, Prism Splitting, Tetrahedral Subdivision

## Overview
Adaptive Subdivision in DiffTetVR is a training strategy that refines a tetrahedral mesh by locally subdividing vertices with high accumulated color gradients to increase resolution in regions of high-frequency detail [S1, unofficial]. It solves the problem of wasted resolution in empty regions and insufficient local representation of high-frequency patterns [S1, unofficial]. Unlike static meshing methods, it uses differentiable rendering gradients to drive the refinement process [S1, unofficial]. It distinguishes itself from sibling methods like [Recursive Subdivision](21238-recursive-subdivision-of-tetrahedra.md) by using gradient-based error metrics rather than fixed hierarchical rules, and from [Differentiable Mesh Refinement](984-differentiable-mesh-refinement.md) by focusing on tetrahedral volume elements rather than extracted triangular surfaces [S1, unofficial].

## How it works
**Inputs:**
- Initial tetrahedral mesh (generated via regular grid conversion or Delaunay triangulation of SfM points) [S1, unofficial].
- Camera poses and corresponding target images [S1, unofficial].
- Target number of tetrahedra or maximum refinement depth [S1, unofficial].

**Outputs:**
- Refined tetrahedral mesh with vertex positions and colors [S1, unofficial].

**Data Structures:**
- **Mesh:** Stores vertices and tetrahedra. Each tetrahedron is defined by 4 vertex indices [S1, unofficial].
- **Gradient Accumulator:** Per-vertex buffer storing accumulated absolute color gradients [S1, unofficial].
- **CSP Solver:** Implements constraints for prism splitting to ensure mesh conformity [S1, unofficial].

**Parameters:**
- $\hat{N}$: Number of vertices with the largest gradient magnitudes selected for subdivision. In the reference implementation, the top 5% of vertices are selected [S1, unofficial].
- Learning rates for vertex colors and positions (typically $10^{-6}$ to $10^{-5}$ for positions if used) [S1, unofficial].
- Regularization strength $\lambda$ and softplus parameter $\beta$ for vertex position stability (e.g., $\lambda=10, \beta=100$) [S1, unofficial].

**Steps:**
1. **Initialization:** Generate an initial coarse tetrahedral mesh. This can be a regular grid aligned with the scene bounding box (converted from hexahedral cells or using libraries like fTetWild/TetGen) or a Delaunay triangulation of a sparse point cloud from SfM (e.g., COLMAP) [S1, unofficial].
2. **Epoch Loop:** Repeat until the target number of tetrahedra is reached:
    a. **Color Optimization:** Optimize only vertex colors for one epoch (defined as training with 800 renderings in the reference dataset) [S1, unofficial].
    b. **Joint Optimization:** Jointly optimize vertex colors and positions for one epoch [S1, unofficial].
    c. **Gradient Accumulation:** Perform forward passes to accumulate absolute color gradients at every vertex without performing optimization steps [S1, unofficial]. Absolute gradients are used as they were found to result in better outcomes compared to other metrics [S1, unofficial].
    d. **Vertex Selection:** Identify the $\hat{N}$ vertices with the highest absolute color gradient magnitudes [S1, unofficial].
    e. **Subdivision:** For each selected vertex:
        i. Split all incident edges by inserting a new vertex at the midpoint [S1, unofficial].
        ii. Split the incident tetrahedra using the newly inserted vertices. Splitting a tetrahedron incident to vertex $a$ results in:
            1. A new tetrahedron incident with the splitting vertex $a$.
            2. A truncated pyramid in the form of a triangular prism formed by vertices $b, c, d, b', c', d'$ (where $b', c', d'$ are the new midpoints on edges $ab, ac, ad$) [S1, unofficial].
        iii. Split the triangular prism into exactly three tetrahedra. The split direction of the quad faces of the prism is determined by a Constraint Satisfaction Problem (CSP) to ensure compatibility with adjacent prisms [S1, unofficial].
3. **Final Optimization:** In the final iteration, optimize only vertex colors to produce the final result [S1, unofficial].

**Prism Splitting and CSP:**
The triangular prism is split into three tetrahedra. The split direction of the quad faces is categorized as 'Rising' (R) or 'Falling' (F) based on the direction of the tessellation edge relative to the extruded prism face in a counter-clockwise manner [S1, unofficial]. Two adjacent prisms sharing a quad face are compatible if one uses an R split and the other uses an F split [S1, unofficial].

The CSP constraints for prism splitting are:
1. The splits for one prism may not be FFF or RRR [S1, unofficial].
2. Two adjacent prisms must split a shared quad face using exactly one F and one R split [S1, unofficial].

A specialized algorithm for solving this CSP is implemented in `FlipSolver.cpp` [S1, unofficial]. A lookup table for tessellation patterns based on vertex indices is provided in the source [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_subdivision(mesh, images, cameras, target_tet_count, gradient_percentile=0.05):
    """
    Performs adaptive subdivision on a tetrahedral mesh based on color gradients.
    
    Args:
        mesh: Initial tetrahedral mesh object.
        images: List of target images.
        cameras: List of camera poses.
        target_tet_count: Maximum number of tetrahedra allowed.
        gradient_percentile: Fraction of vertices with highest gradients to subdivide.
        
    Returns:
        Refined mesh.
    """
    current_tet_count = mesh.count_tetrahedra()
    
    while current_tet_count < target_tet_count:
        # Step 2a: Optimize colors only
        optimize_vertex_colors(mesh, images, cameras)
        
        # Step 2b: Jointly optimize colors and positions
        optimize_vertex_colors_and_positions(mesh, images, cameras)
        
        # Step 2c: Accumulate absolute color gradients
        gradients = accumulate_absolute_gradients(mesh, images, cameras)
        
        # Step 2d: Select top vertices
        num_vertices = mesh.count_vertices()
        num_to_subdivide = int(num_vertices * gradient_percentile)
        top_vertices = get_top_k_vertices_by_gradient(mesh, gradients, num_to_subdivide)
        
        # Step 2e: Subdivide incident tetrahedra
        for vertex in top_vertices:
            incident_tets = mesh.get_incident_tetrahedra(vertex)
            for tet in incident_tets:
                # Split edges incident to vertex
                new_midpoints = split_edges(tet, vertex)
                
                # Create new tetrahedron incident to vertex
                new_tet = create_tetrahedron_incident_to_vertex(tet, vertex, new_midpoints)
                
                # Create prism from remaining vertices
                prism = create_prism(tet, vertex, new_midpoints)
                
                # Split prism using CSP
                prism_splits = solve_csp_for_prism(prism, mesh.get_adjacent_prisms(prism))
                split_prism_into_tetrahedra(prism, prism_splits)
        
        # Update mesh structure and count
        mesh.rebuild_topology()
        current_tet_count = mesh.count_tetrahedra()
        
    # Step 3: Final color optimization
    optimize_vertex_colors(mesh, images, cameras)
    
    return mesh

def solve_csp_for_prism(prism, adjacent_prisms):
    """
    Solves the Constraint Satisfaction Problem for splitting a triangular prism.
    
    Constraints:
    1. Splits for one prism may not be FFF or RRR.
    2. Adjacent prisms must split shared quad faces with exactly one F and one R.
    
    Returns:
        List of split directions (F or R) for the quad faces.
    """
    # Implementation details from FlipSolver.cpp [S1, unofficial]
    # Uses a specialized algorithm based on Erleben et al. [44]
    # Returns split configuration compatible with adjacent prisms
    pass

def split_edges(tet, vertex):
    """
    Splits edges incident to the given vertex by inserting midpoints.
    
    Args:
        tet: Tetrahedron to split.
        vertex: Vertex to split around.
        
    Returns:
        Dictionary mapping edge indices to new midpoint vertices.
    """
    midpoints = {}
    for edge in tet.edges_incident_to(vertex):
        midpoint = (tet.vertices[edge.start] + tet.vertices[edge.end]) / 2.0
        midpoints[edge] = midpoint
    return midpoints

def create_prism(tet, vertex, midpoints):
    """
    Creates a triangular prism from the remaining vertices after splitting.
    
    Args:
        tet: Original tetrahedron.
        vertex: The splitting vertex.
        midpoints: Midpoints of edges incident to vertex.
        
    Returns:
        Prism object with vertices b, c, d, b', c', d'.
    """
    # b, c, d are the other three vertices of the tet
    # b', c', d' are the midpoints on edges ab, ac, ad
    pass

def create_tetrahedron_incident_to_vertex(tet, vertex, midpoints):
    """
    Creates the new tetrahedron incident to the splitting vertex.
    
    Args:
        tet: Original tetrahedron.
        vertex: The splitting vertex.
        midpoints: Midpoints of edges incident to vertex.
        
    Returns:
        New tetrahedron.
    """
    # New tetrahedron is formed by vertex and the three midpoints
    pass
```

## Subtopics

### [Differentiable Mesh Refinement](984-differentiable-mesh-refinement.md)
Differentiable Mesh Refinement is a technique that improves the geometric and appearance quality of an explicit triangular mesh extracted from a voxel grid by optimizing vertex positions and performing adaptive subdivision or simplification based on rendering error and normal consistency. It solves the problem of rough surfaces and inefficient representation in initial meshes generated directly from volumetric density fields. Unlike static meshing methods, it uses differentiable rendering to compute gradients with respect to vertex coordinates, allowing the mesh to adapt its resolution locally to complex geometry (via subdivision) or simplify in uniform regions (via decimation). It distinguishes itself from sibling methods like [Recursive Subdivision](1304-recursive-subdivision.md) by using gradient-based error metrics rather than fixed hierarchical rules, and from [3-root-2 Subdivision](6931-3-root-2-subdivision.md) by allowing both refinement and coarsening.

### [Recursive Subdivision](1304-recursive-subdivision.md)
Recursive Subdivision is a deterministic method for generating a nested, conforming tetrahedral mesh from a regular volumetric grid by recursively bisecting tetrahedra. It solves the problem of maintaining mesh conformity and element quality during adaptive refinement by enforcing a strict cyclic order of bisection steps based on geometric configuration. The method guarantees that all generated tetrahedra fall into one of three specific cases, ensuring well-shaped elements without degradation.

### [3-root-2 Subdivision](6931-3-root-2-subdivision.md)
3-root-2 subdivision is a hierarchical volume representation scheme that refines a 3D grid by doubling the total number of vertices per step, offering finer granularity than octree refinement which multiplies vertices by eight. It provides intermediate refinement levels between coarse and fine resolutions, enabling more efficient data rendering for a target visualization quality.

### Bey's Red-Refinement Tetrahedron Subdivision
Bey's Red-Refinement Tetrahedron Subdivision is a specific subdivision rule used in some tetrahedral AMR structures to divide a parent tetrahedron into eight child tetrahedra [S2, unofficial]. It identifies four unique vertices of the parent tetrahedron: T (top), L (left), R (right), B (back) [S2, unofficial]. It calculates midpoints of the parent vertices: $TL = (T + L) / 2$, $TR = (T + R) / 2$, $TB = (T + B) / 2$, $LB = (L + B) / 2$, $LR = (L + R) / 2$, $RB = (R + B) / 2$ [S2, unofficial]. It divides the parent into eight child tetrahedra (four outer, four inner), each having one-eighth of the parent's volume, defined as: Top Outer = { T, TL, TR, TB }, Top Inner = {LB, TB, TR, TL}, Left Outer = { L, TL, LB, LR }, Left Inner = {TR, LR, LB, TL}, Right Outer = { R, RB, TR, LR }, Right Inner = {LB, LR, TR, RB}, Back Outer = { B, RB, LB, TB }, Back Inner = {TR, TB, LB, RB} [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- The subdivision process involves solving a Constraint Satisfaction Problem (CSP) for each prism, which can be computationally expensive as the mesh grows [S1, unofficial].
- Updating the data structure (e.g., OpenVolumeMesh) dominates computation time after many optimization epochs [S1, unofficial].
- Memory usage increases linearly with the number of tetrahedra and vertices [S1, unofficial].

**Measured Performance:**
- Color-only optimization achieves a peak PSNR of 33.5 on the Tooth dataset [S1, unofficial].
- Vertex position optimization with fixed $\beta=100$ and $\lambda=10$ is only stable at learning rates $10^{-6}$ and $5 \times 10^{-6}$, achieving a significantly lower PSNR of approx. 26.9 [S1, unofficial].
- Adaptive subdivision does not sufficiently lower local error, causing recursive subdivision of the same regions and eventually halting optimization progress [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Allows for efficient representation of high-frequency details by concentrating resolution where needed [S1, unofficial].
- **Limitations:** Optimization of vertex positions is unstable, especially as the mesh becomes more subdivided and tetrahedra get smaller, increasing the chance of inversion [S1, unofficial]. Subdivision does not sufficiently lower local error, leading to inefficient recursive refinement [S1, unofficial]. Incompatible splits on shared quad faces lead to infinitesimally thin holes in the tet mesh if not handled by the CSP [S1, unofficial].

**When to Use:**
- Use when the scene has varying levels of detail and a coarse initial mesh is insufficient to represent high-frequency features [S1, unofficial].
- Use when memory or computational resources are limited for a uniform high-resolution mesh [S1, unofficial].

**When Not to Use:**
- Avoid if vertex position optimization is required for geometric accuracy, as it is unstable in this context [S1, unofficial].
- Avoid if the scene is relatively uniform, as the overhead of CSP solving and data structure updates may not be justified [S1, unofficial].

## Background
**Origin:**
- The method was introduced in the DiffTetVR paper [S1, unofficial].
- The prism splitting algorithm is based on work by Erleben et al. [44] [S1, unofficial].
- The use of absolute gradients for splitting decisions is inspired by AbsGS [49] [S1, unofficial].

**History and Development:**
- DiffTetVR extends the DiffDVR method by Weiss and Westermann [6, unofficial] to tetrahedral meshes.
- The adaptive subdivision strategy was developed to address the issue of wasted resolution in empty regions and insufficient local resolution for high-frequency patterns [S1, unofficial].

**Usage:**
- Initial tetrahedral meshes can be generated using a regular grid aligned with the scene bounding box (converted from hexahedral cells or using fTetWild/TetGen) or Delaunay triangulation of a sparse point cloud from SfM (e.g., COLMAP) [S1, unofficial].

## Sources
[S1] DiffTetVR: Differentiable Tetrahedral Volume Rendering, https://doi.org/10.48550/arxiv.2601.00114, fetched 2026-10-26 (unofficial)
[S2] Direct volume rendering of tree-based tetrahedral adaptive mesh refinement data, https://repository.bilkent.edu.tr/items/fcbc592a-2646-49af-8b84-67308b6fd3e9, fetched 2026-10-27 (unofficial)
