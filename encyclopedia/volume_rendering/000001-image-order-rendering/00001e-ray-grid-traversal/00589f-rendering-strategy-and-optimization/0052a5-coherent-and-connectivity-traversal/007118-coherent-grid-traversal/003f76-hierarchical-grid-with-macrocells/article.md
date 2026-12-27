# Hierarchical Grid with Macrocells

Also called: Macrocell hierarchy, Multilevel Grid, Multilevel spatial hierarchy, Two-level hierarchy

## Overview
Hierarchical Grid with Macrocells is a spatial acceleration structure for volume rendering that accelerates ray-grid traversal by grouping cells into coarser blocks called macrocells [S2]. It solves the problem of inefficient traversal through empty space by allowing rays to skip large volumes of empty cells [S2]. It differs from its parent, [Coherent Grid Traversal](2987-coherent-grid-traversal.md), by replacing simple empty/non-empty flags with min/max value ranges, enabling parameter-based culling (e.g., isosurface thresholds) rather than just occupancy culling [S1]. It differs from siblings like [Macrocell Hierarchical CGT](5464-macrocell-hierarchical-cgt.md) by its specific implementation of storing min/max bounds for multiple particle properties to support complex rendering queries [S1].

## How it works
**Inputs:**
- Particle dataset: Each particle has position $(x, y, z)$, radius $r$, and up to four additional properties $p_1 \dots p_4$ [S1].
- Grid resolution and cell size.
- Macrocell block size $M$ (typically $6 \times 6 \times 6$) [S1].
- Hierarchy depth (typically 3 levels: one top-level cell, two intermediate macrocell levels, and data cells) [S2].

**Outputs:**
- A hierarchical grid structure where each macrocell stores the minimum and maximum values for eight parameters: $x, y, z, r, p_1, p_2, p_3, p_4$ [S1].

**Data Structures:**
1. **Data Cells:** Store particle data.
2. **Macrocells:** Each macrocell corresponds to an $M \times M \times M$ block of cells in the underlying level [S1]. It stores:
   - $min\_val[8]$: Array of 8 minimum values.
   - $max\_val[8]$: Array of 8 maximum values.
   - Indexing uses a memory-bricking approach requiring three table lookups per macrocell [S2].

**Construction Algorithm (Sort-Middle):**
The grid is built using a parallel sort-middle algorithm [S1]:
1. Disjoint sections of the grid are statically distributed among system threads [S1].
2. Each thread performs a coarse parallel bucket sort of particles by their cell location [S1].
3. Particles are inserted into their respective buckets [S1].
4. Buckets have disjoint regions, avoiding write conflicts and mutexes [S1].
5. After sorting, particles are inserted into grid cells [S1].
6. Macrocells are constructed by grouping cells into equal portions ($M \times M \times M$) [S2].
7. For each macrocell, compute the min and max of the 8 parameters across all contained particles/cells [S2].

**Traversal Algorithm:**
For a ray-isosurface traversal:
1. Traverse the hierarchy from the top level down [S2].
2. At each macrocell, check if the ray's isovalue intersects the range $[min\_val[i], max\_val[i]]$ for relevant parameters (typically density or scalar value derived from properties) [S2].
3. If the range does not contain the isovalue, cull the entire macrocell (skip it) [S2].
4. If the range contains the isovalue, recursively examine child macrocells or proceed to the next cell [S2].
5. This decision logic applies at each level of the hierarchy [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class MacroCell:
    def __init__(self, min_vals, max_vals, children=None, cells=None):
        self.min_vals = min_vals  # 8 values: x, y, z, r, p1..p4
        self.max_vals = max_vals
        self.children = children  # List of child MacroCells
        self.cells = cells        # List of data cells (leaf level)

def build_hierarchy(particles, grid_dims, M):
    # Sort-middle construction: distribute disjoint sections among threads
    # Each thread bucket-sorts particles by cell location and inserts into disjoint regions [S1]
    base_grid = [[] for _ in range(grid_dims[0] * grid_dims[1] * grid_dims[2])]
    for p in particles:
        cx, cy, cz = int(p.x), int(p.y), int(p.z)
        idx = cz * grid_dims[0] * grid_dims[1] + cy * grid_dims[0] + cx
        base_grid[idx].append(p)

    # Aggregate into trilevel hierarchy: Top -> Macro1 -> Macro2 -> Data Cells [S2]
    def aggregate(level, cells):
        if level == 0:
            return cells
        new_cells = []
        for z in range(0, grid_dims[2], M):
            for y in range(0, grid_dims[1], M):
                for x in range(0, grid_dims[0], M):
                    block = []
                    for dz in range(M):
                        for dy in range(M):
                            for dx in range(M):
                                if z+dz < grid_dims[2] and y+dy < grid_dims[1] and x+dx < grid_dims[0]:
                                    idx = (z+dz) * grid_dims[0] * grid_dims[1] + (y+dy) * grid_dims[0] + (x+dx)
                                    block.extend(cells[idx])
                    min_v = [float('inf')] * 8
                    max_v = [float('-inf')] * 8
                    for cell in block:
                        for p in cell:
                            params = [p.x, p.y, p.z, p.r, p.p1, p.p2, p.p3, p.p4]
                            for i in range(8):
                                if params[i] < min_v[i]: min_v[i] = params[i]
                                if params[i] > max_v[i]: max_v[i] = params[i]
                    new_cells.append(MacroCell(min_v, max_v, children=aggregate(level-1, block)))
        return new_cells

    return aggregate(2, base_grid)

def traverse_hierarchy(ray, macro_cells, isovalue, param_idx=4):
    stack = list(macro_cells)
    while stack:
        macro = stack.pop()
        # Parameter range culling based on evidence [S2]
        if not (macro.min_vals[param_idx] <= isovalue <= macro.max_vals[param_idx]):
            continue
        # If leaf level (children is None), proceed to data cells [S2]
        if macro.children is None:
            for cell in macro.cells:
                # Standard primitive intersection step [G]
                pass 
        else:
            stack.extend(macro.children)
    return None
```

**Parameters:**
- $M$: Macrocell resolution. Typical value: $6 \times 6 \times 6$ [S1].
- Hierarchy Depth: Trilevel hierarchy (one top-level, two intermediate, data cells) is empirically optimal [S2].
- $\lambda$: Weighting factor for particle sorting/insertion. Optimal value $\lambda = 1$ [S1].

**Edge Cases and Pitfalls:**
- **Storage Cost:** Deeper hierarchies increase storage cost dramatically [S2]. A trilevel hierarchy keeps overhead $< 0.5\%$ of data size [S2].
- **Worst Case Complexity:** Still $O(n)$ if the isosurface intersects every cell [S2].
- **Precision:** Min/max values must be computed accurately to avoid false culls [G].

## Subtopics

### [Loosely Nested Grids](12774-loosely-nested-grids.md)
A bottom-up construction method using filtering and clustering, structuring the hierarchy through local grid clusters rather than global recursive subdivision. Choose when handling very complex scenes with non-uniform density.

## Operating characteristics
- **Time Complexity:** Typical search complexity is $O(\sqrt[3]{n})$ for a three-level hierarchy [S2]. Worst case is $O(n)$ [S2].
- **Memory Complexity:** Storage overhead is negligible, less than 0.5% of the data size for a trilevel hierarchy [S2].
- **Performance:** Highly efficient for interactive volume visualization [S2]. Performance varies with particle count and dataset characteristics [S1].
- **Strengths:** Efficient culling of empty space; supports parameter-based culling (min/max); low storage overhead [S1, S2].
- **Limitations:** Worst-case performance degrades to linear [S2]. Construction uses sort-middle to quickly rebuild grids per frame [S1].
- **When to Use:** Interactive visualization of large particle datasets; scenes with significant empty space [S1, S2].
- **When Not to Use:** Scenes with uniform density where culling provides little benefit [G].

## Background
Originated in the context of interactive ray tracing for volume visualization [S2]. The macrocell hierarchy was described by Parker et al. [17] and adapted for coherent grid traversal using the sort-middle construction algorithm by Ize et al. [9] [S1]. It is commonly used in particle-based simulation visualization [S1]. The use of min/max caching has been shown to be useful in previous multilevel grids [S2].

## Sources
[S1] A coherent grid traversal approach to visualizing particle-based simulation data, https://ieeexplore.ieee.org/abstract/document/4293019/, fetched 2026-10-25
[S2] Interactive Ray Tracing for Volume Visualization, https://www.ppsloan.org/publications/tvcg99.pdf, fetched 2026-10-29
