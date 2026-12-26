# Active Cell Filtering

Also called: Optimization 2, Value Range Filtering

## Overview
Active Cell Filtering is a preprocessing optimization for hybrid implicit isosurface ray tracing that reduces the number of vertex-centered cubic primitives (octants or dual cells) generated from cell-centered TB-AMR data [S1]. It solves the problem of expensive primitive extraction by discarding input cells whose value range, when unioned with their neighbors' ranges, does not overlap with the user-specified isovalue [S1]. Unlike [Dual Cell Optimization for Isosurface Extraction](9508-dual-cell-optimization-for-isosurface-extraction.md), which reduces primitive count by changing the geometry type in same-level regions, Active Cell Filtering reduces the count by spatially culling cells that cannot possibly contain the isosurface [S1].

## How it works
**Inputs:**
- Cell-centered TB-AMR dataset with an associated octree structure [S1].
- User-specified isovalue $\bar{f}$ [S1].
- Each octree node stores a value range $[v_{min}, v_{max}]$ representing the minimum and maximum scalar values within that node's spatial extent [S1].

**Outputs:**
- A list of active primitives (dual cells or octants) corresponding only to input cells that pass the filter [S1].

**Data Structures:**
- **Octree Node:** Stores a value range $[v_{min}, v_{max}]$ for its spatial extent [S1].
- **Active Cell Flag:** A boolean result indicating whether a cell $C$ is active [S1].

**Algorithm Steps:**
1. For each input cell $C$ in the TB-AMR dataset, determine if it is an "active cell" [S1].
2. To determine if $C$ is active, traverse the octree from the root [S1].
3. During traversal, check if the current inner node $N_i$'s value range $[N_{i,min}, N_{i,max}]$ contains the isovalue $\bar{f}$ (i.e., $N_{i,min} \le \bar{f} \le N_{i,max}$) [S1].
4. If $N_i$'s range does not contain $\bar{f}$, terminate traversal for this branch immediately, as the children cannot contain the isovalue [S1].
5. If the traversal reaches the leaves corresponding to $C$ and its neighbors, compute the union of the value ranges of $C$ and its neighboring cells [S1].
6. Return `true` (active) if the unioned range contains $\bar{f}$ [S1].
7. If $C$ is active, extract the corresponding primitive (dual cell or octant) and compute its vertex values [S1].
8. If $C$ is not active, skip primitive extraction for $C$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_active_cell(cell_C, isovalue, octree_root):
    """
    Determines if cell C is active by checking if its value range
    or any neighbor's value range, when unioned with C's, contains the isovalue.
    Uses octree value ranges for early termination.
    """
    # Get the leaf node for cell C
    leaf_C = octree_root.find_leaf(cell_C)
    v_min_C, v_max_C = leaf_C.value_range
    
    # Get neighbors of C (8 neighbors in 3D grid)
    neighbors = get_neighbors(cell_C)
    
    # Compute union range of C and all neighbors
    union_min = v_min_C
    union_max = v_max_C
    for neighbor in neighbors:
        leaf_N = octree_root.find_leaf(neighbor)
        v_min_N, v_max_N = leaf_N.value_range
        if v_min_N < union_min:
            union_min = v_min_N
        if v_max_N > union_max:
            union_max = v_max_N
            
    # Check if isovalue falls within the unioned range
    if union_min <= isovalue <= union_max:
        return True
        
    return False

def extract_primitives_with_filtering(data, isovalue):
    """
    Extracts active primitives using Active Cell Filtering.
    """
    active_primitives = []
    
    for cell in data.cells:
        if is_active_cell(cell, isovalue, data.octree):
            # Extract primitive (dual cell or octant)
            primitive = create_primitive(cell)
            # Compute vertex values for the primitive
            compute_vertex_values(primitive)
            # Add to list if it passes the final range check
            v_min_P, v_max_P = primitive.value_range
            if v_min_P <= isovalue <= v_max_P:
                active_primitives.append(primitive)
                
    return active_primitives

def get_neighbors(cell_C):
    """Returns a list of neighbor cell coordinates in a 3D grid."""
    neighbors = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                neighbors.append((cell_C.x + dx, cell_C.y + dy, cell_C.z + dz))
    return neighbors

def create_primitive(cell):
    """Creates a dual cell or octant primitive centered on the cell."""
    # A primitive is a vertex-centered cubic primitive (octant or dual cell)
    return {"type": "dual_cell", "value_range": (cell.min_val, cell.max_val)}

def compute_vertex_values(primitive):
    """Computes the min/max value range from the primitive's vertices."""
    # In practice, this evaluates the reconstruction kernel at the 8 vertices
    # and updates the primitive's value_range field.
    # Here we assume the cell's range is a valid approximation for the primitive.
    primitive["value_range"] = (primitive["value_range"][0], primitive["value_range"][1])
```

**Parameters:**
- **Isovalue $\bar{f}$:** The scalar value defining the isosurface [S1].
- **Octree Value Ranges:** Precomputed min/max values for each octree node [S1].

**Edge Cases and Pitfalls:**
- **Boundary Cells:** Neighbors of boundary cells may not exist; the neighbor list should be clipped to valid grid bounds [G].
- **Empty Data:** If no cells are active, the output list is empty, and no rendering occurs [S1].

## Subtopics

### Interval-Based Ray Culling
A spatial acceleration technique that stores lower and upper bounds of function values for grid cells and columns of cells to skip rays that cannot intersect the isosurface [S2]. It computes intervals for each grid cell in the target grid $T$ by finding the minimal and maximal spline coefficients of the Bernstein-Bézier representation [S2]. For each column of grid cells (all cells intersected by an axis-aligned ray), it computes column-specific intervals [S2]. During rendering, for each pixel, a ray $\mathbf{r}(t)$ is cast; if the column-specific interval does not contain the isovalue $\bar{f}$, the ray is skipped [S2]. If the column interval contains $\bar{f}$, the algorithm iterates through each grid cell intersected by the ray, skipping cells whose cell-specific interval does not contain $\bar{f}$ [S2]. The grid $T$ resolution must be at least twice the resolution of the source grid $S$ in each direction to satisfy the Nyquist limit [S2]. This method is distinct from Active Cell Filtering as it operates on a regular grid $T$ and uses spline coefficient bounds rather than octree value ranges [S2].

## Operating characteristics
- **Time Complexity:** The filtering step requires traversing the octree for each cell [S1]. With early termination, the average case is significantly faster than naive leaf-only traversal [S1].
- **Memory Complexity:** Requires storing value ranges for each octree node [S1].
- **Measured Performance:** On the Meteor-20060 dataset (158M cells, 1.44% active), extraction time drops from 114.08s (Naive) to 6.68s (Opt 2) [S1]. On the ExaJet dataset (656M cells, 0.83% active), extraction time drops from 505.96s (Naive) to 19.13s (Opt 2) [S1].
- **Strengths:** Dramatically reduces the number of primitives for sparse isosurfaces (e.g., <2% active cells) [S1].
- **Limitations:** Requires precomputed octree value ranges [S1].
- **When to Use:** When the isosurface is sparse and the dataset is large [S1].

## Background
Active Cell Filtering was introduced as "Optimization 2" in the context of hybrid implicit isosurface ray tracing for tree-based adaptive mesh refinement (TB-AMR) data [S1]. It was developed to address the performance bottleneck of extracting vertex-centered primitives from large datasets where the isosurface occupies only a small fraction of the domain [S1]. The method leverages the hierarchical structure of the octree to prune the search space early [S1].

## Sources
[S1] CPU Ray Tracing of Tree‐Based Adaptive Mesh Refinement Data, https://publications.sci.utah.edu/publications/Wan2020a/cgf.13958.pdf, fetched 2026-10-27
[S2] High-quality rendering of smooth isosurfaces, https://doi.org/10.1002/(sici)1099-1778(199904/06)10:2<79::aid-vis197>3.0.co;2-g, fetched 2026-10-26
