# Domain Cover via Local Tetrahedrizations

Also called: Local Tetrahedrization for Domain Cover, Localized approach to visualize scattered data, Marching Stencil Tetrahedrization, Point-sampling isosurface extraction, Stencil Tetrahedrization

## Overview
Domain Cover via Local Tetrahedrizations is an isosurface generation algorithm for large-scale volumetric scattered data that avoids global tessellation or resampling by defining a set of local tetrahedrizations guaranteed to cover the domain [S1, unofficial]. It solves the domain cover problem for scattered data by constructing local tetrahedrizations over stencil point sets, ensuring the union of these tetrahedrizations covers the convex hull of the outer layer points [S1, unofficial]. Unlike [Marching Tetrahedrons](3720-marching-tetrahedrons.md) which operates on a regular grid, this method adapts to irregular point distributions by regularizing the data via an octree-based binning grid, making it suitable for data with non-uniform density where global interpolation is computationally prohibitive [S1, unofficial].

## How it works
The method extracts isosurfaces from scattered data by regularizing the point distribution, constructing a binning grid, and applying point-based isosurface contouring within local tetrahedral stencils.

### Inputs and Outputs
*   **Input:** A set of scattered data points $P = \{p_i\}$, where each point $p_i$ has a 3D position and a scalar value $f(p_i)$.
*   **Output:** A continuous isosurface mesh representing the isovalue $v$.

### Data Structures
1.  **Octree:** A hierarchical spatial partitioning structure. The root node is an axis-aligned unit cube containing all rescaled data points. Nodes are refined adaptively until each leaf cell contains at most one data point.
2.  **Binning Grid:** A regular 3D grid of dimensions $2^{l_b} \times 2^{l_b} \times 2^{l_b}$, where $l_b$ is the binning grid level. Each cell in the grid contains at least one point (either an original data point or an interpolated point).
3.  **Stencil Point Set:** A subset of points from the binning grid corresponding to a $3 \times 3 \times 3$ neighborhood of grid cells.
4.  **Local Tetrahedrization:** A Delaunay tetrahedral mesh generated from a stencil point set.

### Parameters
*   **Stencil Size:** $3 \times 3 \times 3$ binning grid cells [S1, unofficial].
*   **Binning Grid Level ($l_b$):** Determined dynamically based on data distribution [S1, unofficial].
*   **Isosurface Value ($v$):** The scalar threshold for extraction.

### Algorithm Steps

1.  **Rescale Data:**
    Rescale all data points $p_i$ to fit inside an axis-aligned unit cube, which serves as the root node of the octree [S1, unofficial].

2.  **Build Octree:**
    Refine the octree adaptively. Split a node if it contains more than one data point. Continue until every leaf cell contains at most one data point [S1, unofficial].

3.  **Determine Binning Grid Level ($l_b$):**
    Traverse the octree in a depth-first fashion.
    *   Initialize an empty list $L$.
    *   For each node visited:
        *   If the node contains at least one empty child node, append the node's level to $L$.
        *   If the node is a leaf cell (contains only empty children), append its level to $L$.
    *   Calculate $l_b$ as the median value of the levels in $L$.
    *   *Note:* Using the average level is discouraged as it often results in a grid that is too fine [S1, unofficial].

4.  **Construct Binning Grid:**
    *   Create a grid of size $2^{l_b} \times 2^{l_b} \times 2^{l_b}$.
    *   Trim or augment the grid such that a single layer of cells surrounds the axis-aligned bounding box of the data points. This ensures the "outer layer" of points forms a closed boundary [S1, unofficial].

5.  **Regularize Point Distribution:**
    *   Distribute the rescaled data points into the binning grid cells.
    *   Identify empty cells in the binning grid.
    *   For each empty cell, place a single point at the center of the cell.
    *   Compute the scalar value for this new point by interpolating from the surrounding original data points (e.g., using Radial Basis Functions).
    *   These added points are used for tetrahedrization but are not considered when evaluating the final approximation quality [S1, unofficial].

6.  **Generate Local Tetrahedrizations (On-the-Fly):**
    *   Iterate through the binning grid cells.
    *   Select stencils centered in alternate cells to avoid excessive tetrahedrization overlap [S1, unofficial].
    *   For each selected stencil:
        *   Collect all points located within the $3 \times 3 \times 3$ neighborhood of binning grid cells.
        *   Construct a Delaunay tetrahedrization of these stencil points [S1, unofficial].
        *   Apply point-based isosurface contouring within this local tetrahedrization to generate triangles intersecting the isovalue $v$.
        *   Discard the tetrahedrization immediately after processing to minimize memory usage [S1, unofficial].

7.  **Domain Cover Verification:**
    The union of the stencil tetrahedrizations covers the box formed by the outer layer points. Since the outer layer points contain the domain of the scattered data, and each binning grid cell contains at least one point, the local tetrahedrizations span the space covered by the grid cells, ensuring a complete domain cover [S1, unofficial]. Local meshes do not need to conform to each other; they may overlap or conform at boundaries [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def domain_cover_local_tetrahedrization(points, isovalue):
    """
    Extract isosurface from scattered data using local tetrahedrizations.
    
    Args:
        points: List of tuples (x, y, z, f) representing scattered data.
        isovalue: Scalar value for isosurface extraction.
        
    Returns:
        List of triangles (each triangle is a list of 3 vertices).
    """
    
    # Step 1: Rescale data to unit cube
    min_coords = min(p[:3] for p in points)
    max_coords = max(p[:3] for p in points)
    range_coords = [max_coords[i] - min_coords[i] for i in range(3)]
    
    rescaled_points = []
    for p in points:
        x, y, z, f = p
        rx = (x - min_coords[0]) / range_coords[0]
        ry = (y - min_coords[1]) / range_coords[1]
        rz = (z - min_coords[2]) / range_coords[2]
        rescaled_points.append((rx, ry, rz, f))
        
    # Step 2: Build Octree
    octree_root = OctreeNode(bounds=(0,0,0,1,1,1))
    for p in rescaled_points:
        octree_root.insert(p)
    octree_root.refine() # Refine until leaf cells have <= 1 point
    
    # Step 3: Determine Binning Grid Level lb
    levels_list = []
    traverse_octree_depth_first(octree_root, levels_list)
    
    if not levels_list:
        lb = 0 # Fallback if no empty children found
    else:
        lb = median(levels_list)
        
    # Step 4: Construct Binning Grid
    grid_dim = 2 ** lb
    binning_grid = create_grid(grid_dim)
    
    # Distribute points into grid
    for p in rescaled_points:
        cell_coords = point_to_grid_cell(p, grid_dim)
        binning_grid[cell_coords].append(p)
        
    # Step 5: Regularize (Fill empty cells)
    # Interpolation function placeholder [G]
    def interpolate_value(center_point, surrounding_points):
        # Implementation depends on chosen interpolant (e.g., RBF)
        pass
        
    for cell in binning_grid.cells:
        if not cell.points:
            center = cell.center()
            surrounding = get_surrounding_original_points(cell, grid_dim)
            if surrounding:
                val = interpolate_value(center, surrounding)
                cell.points.append((center.x, center.y, center.z, val))
                
    # Ensure outer layer exists (trim/augment logic handled by grid bounds)
    # The grid naturally surrounds the data if bounds are set correctly.
    
    # Step 6: Generate Local Tetrahedrizations
    triangles = []
    
    # Iterate over alternate cells to avoid excessive overlap
    # Stencil size is 3x3x3
    stencil_step = 2 # Alternate cells
    
    for x in range(0, grid_dim, stencil_step):
        for y in range(0, grid_dim, stencil_step):
            for z in range(0, grid_dim, stencil_step):
                
                # Get stencil points from 3x3x3 neighborhood
                stencil_points = get_stencil_points(binning_grid, x, y, z, grid_dim)
                
                if len(stencil_points) < 4:
                    continue
                    
                # Construct Delaunay Tetrahedrization
                tet_mesh = delaunay_tetrahedrize(stencil_points)
                
                # Apply point-based isosurface contouring
                local_triangles = contour_tet_mesh(tet_mesh, isovalue)
                triangles.extend(local_triangles)
                
                # Discard tet_mesh to save memory [S1, unofficial]
                
    return triangles

def traverse_octree_depth_first(node, levels_list):
    """
    Traverse octree to find levels for binning grid calculation.
    """
    if node.is_leaf():
        levels_list.append(node.level)
        return
        
    has_empty_child = False
    for child in node.children:
        if child.is_empty():
            has_empty_child = True
        traverse_octree_depth_first(child, levels_list)
        
    if has_empty_child:
        levels_list.append(node.level)

def get_stencil_points(grid, cx, cy, cz, grid_dim):
    """
    Retrieve points from the 3x3x3 neighborhood centered at (cx, cy, cz).
    Handles boundary checks.
    """
    points = []
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                nx = cx + dx
                ny = cy + dy
                nz = cz + dz
                
                if 0 <= nx < grid_dim and 0 <= ny < grid_dim and 0 <= nz < grid_dim:
                    cell = grid.cell(nx, ny, nz)
                    points.extend(cell.points)
    return points

def contour_tet_mesh(tet_mesh, isovalue):
    """
    Apply point-based isosurface contouring to a tetrahedral mesh.
    Returns list of triangles.
    """
    triangles = []
    for tet in tet_mesh.tetrahedra:
        # Check if isosurface passes through this tetrahedron
        # Determine intersection points on edges
        # Generate triangles based on configuration
        pass
    return triangles
```

### Edge Cases and Pitfalls
*   **Binning Grid Level Selection:** Using the average level of the octree traversal list for $l_b$ can result in a binning grid that is often too fine, increasing computational cost unnecessarily [S1, unofficial]. The median is preferred.
*   **Non-Conforming Meshes:** Local meshes do not need to conform to achieve domain cover. They may overlap or conform at boundaries. The algorithm naturally produces conforming meshes, but non-conforming ones are acceptable [S1, unofficial].
*   **Interpolation Errors:** Points added to empty cells rely on interpolation. If the interpolant is inaccurate or the surrounding data is sparse, the regularized points may introduce artifacts. However, these points are only used for topology generation, not final value evaluation [S1, unofficial].
*   **Boundary Conditions:** The binning grid must be trimmed or augmented to ensure a single layer of cells surrounds the data. Failure to do so may result in uncovered domains at the edges [S1, unofficial].

## Subtopics

### [Point-Based Isosurface Contouring](17859-point-based-isosurface-contouring.md)
A method for extracting isosurfaces from large-scale scattered volumetric data without global tessellation or resampling. It constructs an initial triangle approximation using marching tetrahedra on local tetrahedrizations, decomposes these triangles into points, and projects them onto the implicit surface defined by a radial basis function (RBF) interpolant. Unlike resampling techniques or trilinear interpolation, this approach retains the original data information and context without introducing visualization biases, though it is computationally slower.

## Operating characteristics
*   **Time Complexity:** The complexity is dominated by the construction of the octree, the interpolation of points in empty cells, and the Delaunay tetrahedrization of local stencils. Since stencils are small ($3 \times 3 \times 3$), local tetrahedrization is fast. However, the number of interpolant evaluations equals the number of empty cells in the binning grid, which can be significant for sparse data [S1, unofficial].
*   **Memory Complexity:** Low memory requirement for storing tetrahedrizations because they are generated on-the-fly and discarded. The primary memory usage comes from storing the binning grid and the original data points [S1, unofficial].
*   **Strengths:**
    *   Handles large-scale scattered data without global tessellation or resampling [S1, unofficial].
    *   Makes few assumptions about the density of the point distribution [S1, unofficial].
    *   Produces faithful renderings of scientific data [S1, unofficial].
    *   Enables distributed implementation due to local processing [S1, unofficial].
*   **Limitations:**
    *   Computationally slower than methods that use pre-computed global structures or regular grids [S1, unofficial].
    *   Relies on interpolation for regularization, which can be sensitive to the choice of interpolant and data sparsity.
*   **When to Use:** Suitable for large-scale scattered data visualization where the point distribution is irregular and global tessellation is too expensive or memory-intensive.
*   **When Not to Use:** Not suitable for regular grid data where [Marching Tetrahedrons](3720-marching-tetrahedrons.md) or [Marching Cubes](3720-marching-tetrahedrons.md) variants are more efficient. Also not ideal if real-time performance is critical and data density is high and uniform.

## Background
The method was introduced by Christopher S. Co and Ken Joy in the paper "Isosurface Generation for Large-Scale Scattered Data Visualization" [S1, unofficial]. It addresses the limitations of traditional scattered data interpolation methods (such as Shepard’s method, RBFs, and tensor-product methods) which often require global tessellation or resampling, leading to high computational costs and potential loss of data fidelity [S1, unofficial]. The approach builds on the concept of local tetrahedral meshes and point-based rendering, extending it to solve the domain cover problem for arbitrary scattered data distributions.

## Sources
[S1] Isosurface Generation for Large-Scale Scattered Data Visualization, http://www.escholarship.org/uc/item/9h1519cq, fetched 2026-10-26 (unofficial)
