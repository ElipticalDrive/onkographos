# Domain Cover via Local Tetrahedrizations

Also called: Local Tetrahedrization for Domain Cover, Localized approach to visualize scattered data, Marching Stencil Tetrahedrization, Point-sampling isosurface extraction, Stencil Tetrahedrization

## Overview
Domain Cover via Local Tetrahedrizations is an isosurface generation algorithm for large-scale volumetric scattered data that avoids global tessellation or resampling by defining a set of local tetrahedrizations guaranteed to cover the domain [S1, unofficial]. It solves the domain cover problem for scattered data by constructing local tetrahedrizations over stencil point sets, ensuring the union of these tetrahedrizations covers the convex hull of the outer layer points [S1, unofficial]. Unlike [Marching Tetrahedrons](3720-marching-tetrahedrons.md) which operates on a regular grid, this method adapts to irregular point distributions by regularizing the data via an octree-based binning grid [S1, unofficial]. The algorithm makes very few assumptions about the density of the point distribution and constructs visual representations directly without global tessellation or resampling [S1, unofficial].

## How it works
The method extracts isosurfaces from scattered data by regularizing the point distribution, constructing a binning grid, and applying point-based isosurface contouring within local tetrahedral stencils [S1, unofficial].

### Inputs and Outputs
*   **Input:** A set of scattered data points $P = \{p_i\}$, where each point $p_i$ has a 3D position and a scalar value $f(p_i)$ [G].
*   **Output:** A continuous isosurface mesh representing the isovalue $v$ [G].

### Data Structures
1.  **Octree:** A hierarchical spatial partitioning structure where the root node is an axis-aligned unit cube containing all rescaled data points [G]. Nodes are refined adaptively until each leaf cell contains at most one data point [S1, unofficial].
2.  **Binning Grid:** A regular 3D grid of dimensions $2^{l_b} \times 2^{l_b} \times 2^{l_b}$, where $l_b$ is the binning grid level [S1, unofficial]. Each cell in the grid contains at least one point (either an original data point or an interpolated point) [S1, unofficial].
3.  **Stencil Point Set:** A subset of points from the binning grid corresponding to a $3 \times 3 \times 3$ neighborhood of grid cells [S1, unofficial].
4.  **Local Tetrahedrization:** A Delaunay tetrahedral mesh generated from a stencil point set [S1, unofficial].

### Parameters
*   **Stencil Size:** $3 \times 3 \times 3$ binning grid cells [S1, unofficial].
*   **Binning Grid Level ($l_b$):** Determined dynamically based on data distribution [S1, unofficial].
*   **Isosurface Value ($v$):** The scalar threshold for extraction [G].

### Algorithm Steps

1.  **Rescale Data:**
    Rescale all data points $p_i$ to fit inside an axis-aligned unit cube, which serves as the root node of the octree [S1, unofficial].

2.  **Build Octree:**
    Refine the octree adaptively by splitting nodes that contain more than one data point until every leaf cell contains at most one data point [S1, unofficial].

3.  **Determine Binning Grid Level ($l_b$):**
    Traverse the octree in a depth-first fashion. Initialize an empty list $L$. For each node visited, if the node contains at least one empty child node, append the node's level to $L$ [S1, unofficial]. If a leaf cell is encountered (a node containing only empty children), append its level to $L$ [S1, unofficial]. Calculate $l_b$ as the median value of the levels in $L$ [S1, unofficial]. Using the average level is discouraged as it often results in a grid that is too fine [S1, unofficial].

4.  **Construct Binning Grid:**
    Create a grid of size $2^{l_b} \times 2^{l_b} \times 2^{l_b}$ [S1, unofficial]. Trim or augment the grid such that a single layer of cells surrounds the axis-aligned bounding box of the data points [S1, unofficial].

5.  **Regularize Point Distribution:**
    Distribute the rescaled data points into the binning grid cells according to their spatial coordinates. Identify empty cells in the binning grid and place a single point at the center of each empty cell [S1, unofficial]. Compute the scalar value for this new point by interpolating from the surrounding original data points [S1, unofficial]. These added points are used for tetrahedrization but are not considered when evaluating the final approximation quality [S1, unofficial].

6.  **Generate Local Tetrahedrizations (On-the-Fly):**
    Iterate through the binning grid cells and select stencils centered in alternate cells to avoid excessive tetrahedrization overlap [S1, unofficial]. For each selected stencil, collect all points located within the $3 \times 3 \times 3$ neighborhood of binning grid cells [S1, unofficial]. Construct a Delaunay tetrahedrization of these stencil points [S1, unofficial]. Apply point-based isosurface contouring within this local tetrahedrization to generate triangles intersecting the isovalue $v$ [S1, unofficial]. Discard the tetrahedrization immediately after processing to minimize memory usage [S1, unofficial].

7.  **Domain Cover Verification:**
    The union of the stencil tetrahedrizations covers the box formed by the outer layer points [S1, unofficial]. Since the outer layer points contain the domain of the scattered data, and each binning grid cell contains at least one point, the local tetrahedrizations span the space covered by the grid cells, ensuring a complete domain cover [S1, unofficial]. Local meshes do not need to conform to each other; they may overlap or conform at boundaries [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from statistics import median
import math

def domain_cover_local_tetrahedrization(points, isovalue):
    """
    Extract isosurface from scattered data using local tetrahedrizations.
    
    Args:
        points: List of tuples (x, y, z, f) representing scattered data.
        isovalue: Scalar value for isosurface extraction.
        
    Returns:
        List of triangles (each triangle is a list of 3 vertices).
    """
    if not points:
        return []

    # Step 1: Rescale data to unit cube
    mins = [min(p[i] for p in points) for i in range(3)]
    maxs = [max(p[i] for p in points) for i in range(3)]
    ranges = [maxs[i] - mins[i] if maxs[i] > mins[i] else 1.0 for i in range(3)]
    
    rescaled = []
    for p in points:
        rx = (p[0] - mins[0]) / ranges[0]
        ry = (p[1] - mins[1]) / ranges[1]
        rz = (p[2] - mins[2]) / ranges[2]
        rescaled.append((rx, ry, rz, p[3]))
        
    # Step 2: Build Octree
    octree = build_octree(rescaled, (0.0, 1.0, 0.0, 1.0, 0.0, 1.0), 0)
    
    # Step 3: Determine Binning Grid Level lb
    levels_list = []
    collect_levels(octree, levels_list)
    lb = int(median(levels_list)) if levels_list else 0
    
    # Step 4: Construct Binning Grid
    dim = 2 ** lb
    padded_dim = dim + 2
    grid = [[[] for _ in range(padded_dim)] for _ in range(padded_dim * padded_dim)]
    
    # Step 5: Distribute points & Regularize
    for p in rescaled:
        cx = int(p[0] * dim) + 1
        cy = int(p[1] * dim) + 1
        cz = int(p[2] * dim) + 1
        cx = max(0, min(padded_dim - 1, cx))
        cy = max(0, min(padded_dim - 1, cy))
        cz = max(0, min(padded_dim - 1, cz))
        grid[cz * padded_dim * padded_dim + cy * padded_dim + cx].append(p)
        
    for i in range(padded_dim * padded_dim * padded_dim):
        if not grid[i]:
            cx = i % padded_dim
            cy = (i // padded_dim) % padded_dim
            cz = i // (padded_dim * padded_dim)
            center = ((cx + 0.5) / padded_dim, (cy + 0.5) / padded_dim, (cz + 0.5) / padded_dim)
            scalar = interpolate_scalar(center, points) # [G]
            grid[i].append((*center, scalar))
            
    # Step 6: Generate Local Tetrahedrizations
    triangles = []
    step = 2  # Alternate cells
    for x in range(1, padded_dim - 1, step):
        for y in range(1, padded_dim - 1, step):
            for z in range(1, padded_dim - 1, step):
                stencil = get_stencil(grid, x, y, z, padded_dim)
                if len(stencil) < 4:
                    continue
                tets = delaunay_tetrahedrize(stencil) # [G]
                for tet in tets:
                    tri = march_tetrahedron(tet, isovalue) # [G]
                    if tri:
                        triangles.extend(tri)
                # Discard tet_mesh immediately [S1, unofficial]
    return triangles

def interpolate_scalar(point, original_points):
    """Inverse distance weighting interpolation [G]."""
    weights = []
    for p in original_points:
        dx = p[0] - point[0]
        dy = p[1] - point[1]
        dz = p[2] - point[2]
        dist = math.sqrt(dx*dx + dy*dy + dz*dz) + 1e-9
        weights.append((1.0 / dist, p[3]))
    total_w = sum(w for w, _ in weights)
    return sum(w * f for w, f in weights) / total_w

def build_octree(pts, bounds, depth):
    """Adaptive octree builder [G]."""
    node = {'pts': pts, 'bounds': bounds, 'children': [], 'depth': depth}
    if len(pts) <= 1:
        return node
    xm = (bounds[0] + bounds[1]) / 2
    ym = (bounds[2] + bounds[3]) / 2
    zm = (bounds[4] + bounds[5]) / 2
    for i in range(8):
        xb = bounds[0] if not (i & 1) else xm
        xe = xm if not (i & 1) else bounds[1]
        yb = bounds[2] if not (i & 2) else ym
        ye = ym if not (i & 2) else bounds[3]
        zb = bounds[4] if not (i & 4) else zm
        ze = zm if not (i & 4) else bounds[5]
        child_pts = [p for p in pts if xb <= p[0] < xe and yb <= p[1] < ye and zb <= p[2] < ze]
        node['children'].append(build_octree(child_pts, (xb, xe, yb, ye, zb, ze), depth + 1))
    return node

def collect_levels(node, levels_list):
    """Depth-first traversal to collect binning grid levels [S1, unofficial]."""
    if not node['children']:
        levels_list.append(node['depth'])
        return
    has_empty = any(len(c['pts']) == 0 for c in node['children'])
    for child in node['children']:
        collect_levels(child, levels_list)
    if has_empty:
        levels_list.append(node['depth'])

def get_stencil(grid, cx, cy, cz, dim):
    """Collect points from 3x3x3 neighborhood [S1, unofficial]."""
    pts = []
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if 0 <= nx < dim and 0 <= ny < dim and 0 <= nz < dim:
                    pts.extend(grid[nz * dim * dim + ny * dim + nx])
    return pts

def delaunay_tetrahedrize(points):
    """Constructs a Delaunay tetrahedral mesh from a point set [G]."""
    # Standard Delaunay implementation omitted; returns list of 4-vertex tuples
    if len(points) == 4:
        return [points]
    # Fallback for >4 points: simple convex hull tetrahedrization [G]
    tets = []
    for i in range(len(points) - 3):
        tets.append((points[0], points[i+1], points[i+2], points[i+3]))
    return tets

def march_tetrahedron(tet, isovalue):
    """Extracts isosurface triangles from a single tetrahedron [G]."""
    v0, v1, v2, v3 = tet
    verts = [v0, v1, v2, v3]
    edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
    intersections = []
    for i, j in edges:
        fi, fj = verts[i][3], verts[j][3]
        if (fi - isovalue) * (fj - isovalue) < 0:
            t = (isovalue - fi) / (fj - fi)
            pt = (verts[i][0] + t*(verts[j][0]-verts[i][0]),
                  verts[i][1] + t*(verts[j][1]-verts[i][1]),
                  verts[i][2] + t*(verts[j][2]-verts[i][2]))
            intersections.append(pt)
    if len(intersections) == 3:
        return [intersections]
    if len(intersections) == 4:
        return [intersections[:3], [intersections[0], intersections[2], intersections[3]]]
    return []
```

### Edge Cases and Pitfalls
*   **Binning Grid Level Selection:** Using the average level of the octree traversal list for $l_b$ can result in a binning grid that is often too fine, increasing computational cost unnecessarily [S1, unofficial]. The median is preferred [S1, unofficial].
*   **Non-Conforming Meshes:** Local meshes do not need to conform to achieve domain cover [S1, unofficial]. They may overlap or conform at boundaries [S1, unofficial]. The algorithm naturally produces conforming meshes, but non-conforming ones are acceptable [S1, unofficial].
*   **Boundary Handling:** Stencils near the grid boundary must be clamped or padded to avoid index out-of-bounds errors when collecting the $3 \times 3 \times 3$ neighborhood [G].
*   **Precision Degeneracy:** When vertex scalar values exactly equal the isovalue, edge intersection calculations may produce duplicate vertices or zero-area triangles; a small epsilon tolerance should be applied during intersection computation [G].

## Subtopics

### [Point-Based Isosurface Contouring](17859-point-based-isosurface-contouring.md)
A method for extracting isosurfaces from large-scale scattered volumetric data without global tessellation or resampling. It constructs an initial triangle approximation using marching tetrahedra on local tetrahedrizations, decomposes these triangles into points, and projects them onto the implicit surface defined by a radial basis function (RBF) interpolant. Unlike resampling techniques or trilinear interpolation, this approach retains the original data information and context without introducing visualization biases, though it is computationally slower.

## Operating characteristics
*   **Time Complexity:** The complexity is dominated by the construction of the octree, the interpolation of points in empty cells, and the Delaunay tetrahedrization of local stencils [S1, unofficial]. The grid resolution is chosen to balance interpolant evaluations and tetrahedrization computation time [S1, unofficial]. The number of interpolant evaluations equals the number of empty cells in the binning grid, which can be significant for sparse data [S1, unofficial].
*   **Memory Complexity:** Low memory requirement for storing tetrahedrizations because they are generated on-the-fly and discarded [S1, unofficial]. The primary memory usage comes from storing the binning grid and the original data points [S1, unofficial].
*   **Strengths:**
    *   Handles large-scale scattered data without global tessellation or resampling [S1, unofficial].
    *   Makes very few assumptions about the density of the point distribution [S1, unofficial].
    *   Produces faithful renderings of scientific data [S1, unofficial].
    *   Enables distributed implementation due to local processing [S1, unofficial].
*   **Limitations:**
    *   Interpolation is strictly used to assign scalar values to points added in empty grid cells to facilitate tetrahedrization, and these points are not considered when evaluating the final approximation quality [S1, unofficial].
*   **When to Use:** Suitable for large-scale scattered data visualization where the point distribution is irregular and global tessellation is too expensive or memory-intensive [S1, unofficial].
*   **When Not to Use:** Not suitable for regular grid data where [Marching Tetrahedrons](3720-marching-tetrahedrons.md) or [Marching Cubes](3720-marching-tetrahedrons.md) variants are more efficient [G]. Also not ideal if real-time performance is critical and data density is high and uniform [G].

## Background
The method was introduced by Christopher S. Co and Ken Joy in the paper "Isosurface Generation for Large-Scale Scattered Data Visualization" [S1, unofficial]. It addresses the limitations of traditional scattered data interpolation methods (such as Shepard’s method, RBFs, and tensor-product methods) which often require global tessellation or resampling, leading to high computational costs and potential loss of data fidelity [S1, unofficial]. The approach builds on the concept of local tetrahedral meshes and point-based rendering, extending it to solve the domain cover problem for arbitrary scattered data distributions [S1, unofficial].

## Sources
[S1] Isosurface Generation for Large-Scale Scattered Data Visualization, http://www.escholarship.org/uc/item/9h1519cq, fetched 2026-10-26 (unofficial)
