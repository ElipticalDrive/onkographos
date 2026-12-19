# 2D Polygon Edge to Sparse Boundary Conversion

Also called: 2D Polygon-to-Raster Stage 1, 2D Vector Edge to Sparse Boundary Conversion, Stage 1 (2D)

## Overview
This method converts the edges of a 2D polygon dataset into a sparse boundary grid using bitwise XOR operations, serving as the first stage of a two-stage rasterization process [S1]. It computes grid values based solely on edge topology and polygon area identifiers, ignoring polygon interiors until the subsequent filling stage [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 2D polygon edges. Each edge is defined by two endpoints and separates two regions with integer area identifiers [S1]. The background area identifier is $0$ [S1].
*   **Output:** A sparse boundary grid where each cell $(r, c)$ contains an integer value representing the accumulated XOR sum of area identifiers for all edges passing through that cell [S1].

**Data Structures:**
*   **Edge Record:** Stores endpoint coordinates and the two area identifiers on either side of the edge [S1].
*   **Sparse Boundary Grid:** A 2D array or hash map indexed by $(row, col)$, initialized to $0$ [S1].

**Parameters:**
*   **Resolution:** The number of grid cells per unit length [S1].
*   **Grid Extent:** The total width and height of the output grid in cells [S1].
*   **Background Value:** $0$ [S1].

**Algorithm Steps:**
1.  **Determine Row Range:** For each edge, calculate the minimum row index $r_{min}$ and maximum row index $r_{max}$ covered by the edge based on the y-coordinates of its endpoints, the resolution, and the grid extent [S1].
2.  **Iterate Rows:** For each row index $r$ from $r_{min}$ to $r_{max}$:
    a.  **Compute Intersection Column:** Calculate the column index $c$ where the edge intersects the horizontal line corresponding to row $r$, based on the edge parameters defined by its two endpoints [S1].
    b.  **Calculate XOR Value:** Compute the value $v$ to be inserted into the grid:
        $$ v = \text{area1} \oplus \text{area2} $$
        where $\oplus$ denotes the bitwise XOR operation [S1].
    c.  **Update Grid:** Update the grid cell at $(r, c)$:
        $$ \text{Grid}[r, c] = \text{Grid}[r, c] \oplus v $$
        If the cell is empty (initially $0$), it becomes $v$ [S1]. If it already contains a value, the new value is XOR-ed with the existing one [S1].

**Edge Cases and Pitfalls:**
*   **Vertex Collisions:** When multiple edges meet at a vertex, the XOR accumulation ensures that edges belonging to the same polygon cancel each other out or occupy adjacent pixels, which are resolved in Stage 2 [S1].
*   **Grid Shift:** The entire grid appears shifted half a pixel to the right relative to the geometric input [S1]. Implementation must account for this offset when positioning values in the sparse boundary grid [S1].
*   **Vertex Ambiguity:** When multiple areas meet at one vertex, the "winning" area is determined by the XOR accumulation of edge values, not by geometric precedence [S1].
*   **Duplicate Edges:** In input data with separate polygons (no shared topology), vertices appearing multiple times create duplicate edges [S1]. Each edge is processed independently with its specific area pair plus background, and the XOR operation during insertion handles the accumulation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stage_1_vector_to_sparse_boundary(edges, resolution, height, width):
    """
    Convert 2D polygon edges to a sparse boundary grid.
    
    Args:
        edges: List of tuples (y0, x0, y1, x1, area1, area2).
        resolution: float, grid cells per unit length.
        height: int, grid height in cells.
        width: int, grid width in cells.
        
    Returns:
        grid: 2D list of shape (height, width), initialized to 0.
    """
    # Initialize grid with background value 0
    grid = [[0] * width for _ in range(height)]
    
    for y0, x0, y1, x1, area1, area2 in edges:
        # 1. Determine row range based on y-coordinates, resolution, and extent
        r_start = int(min(y0, y1) * resolution)
        r_end = int(max(y0, y1) * resolution)
        
        # Clamp to grid bounds
        r_start = max(0, min(r_start, height - 1))
        r_end = max(0, min(r_end, height - 1))
        
        # 2. Iterate over rows
        for r in range(r_start, r_end + 1):
            # 3. Compute intersection column based on edge parameters
            # Standard pixel center mapping: y_row = (r + 0.5) / resolution
            y_row = (r + 0.5) / resolution
            
            # Guard for horizontal edges to avoid division by zero [G]
            if abs(y1 - y0) < 1e-9:
                continue
                
            # Linear interpolation for x coordinate
            t = (y_row - y0) / (y1 - y0)
            x_intersect = x0 + t * (x1 - x0)
            
            # Convert x to column index
            # Account for the documented half-pixel right shift [S1]
            c = int((x_intersect + 0.5) * resolution)
            
            # Clamp column to grid bounds
            c = max(0, min(c, width - 1))
            
            # 4. Calculate XOR value
            xor_val = area1 ^ area2
            
            # 5. Update grid cell
            grid[r][c] = grid[r][c] ^ xor_val
            
    return grid
```

## Subtopics

### [Vector-to-Raster Conversion via Sparse Boundary Grids](22895-vector-to-raster-conversion-via-sparse-boundary-grids.md)
This method converts a set of non-overlapping, closed polyhedra (or polygons) into a fully occupied 3D (or 2D) grid of voxels (or pixels) where every voxel holds a specific value. It solves the problem of generic, high-performance voxelization by decoupling the process into two distinct stages: an object-based boundary extraction and a scan-line-based interior filling. Unlike intersection-based methods that compute distances for every voxel or object-type-specific algorithms requiring different logic for lines, surfaces, and parametric curves, this approach uses bitwise XOR operations to handle any closed watertight primitive (polyhedra, ellipsoids, splines) with uniform complexity. It builds on [2D Polygon Edge to Sparse Boundary Conversion](22873-2d-polygon-edge-to-sparse-boundary-conversion.md) by providing the mechanism to fill the interior defined by those boundaries.

## Operating characteristics
Time and memory complexity: Not given in the sources [S1].
Strengths and limitations: Not given in the sources [S1].
When to use it and when not: Not given in the sources [S1].

## Background
This method originates from the work on rasterization and voxelization of space partitionings, specifically described in the paper "RASTERIZATION AND VOXELIZATION OF TWO- AND THREE-DIMENSIONAL SPACE PARTITIONINGS" [S1]. It functions as the boundary extraction phase of a two-stage rasterization pipeline [S1].

## Sources
[S1] RASTERIZATION AND VOXELIZATION OF TWO- AND THREE-DIMENSIONAL SPACE PARTITIONINGS, https://doi.org/10.5194/isprs-archives-xli-b4-283-2016, fetched 2026-10-26
