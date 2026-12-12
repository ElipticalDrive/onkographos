# Level Set Identification


## Overview
Level Set Identification is a quantitative method for locating topologically connected sets of cells within adaptive mesh refinement (AMR) datasets, where connectivity spans grid and refinement boundaries [S1]. It processes grids individually and merges labels across patches using a join tree to resolve cross-grid connections [S1].

## How it works
**Inputs:**
*   AMR dataset with hierarchical grid structure [S1].
*   Scalar field values associated with cells [S1].
*   Threshold range $[v_{min}, v_{max}]$ defining the level set [S1].
*   Region of interest (e.g., sphere or rectangular prism) to limit processing [S1].

**Outputs:**
*   A collection of `ExtractedRegion` objects, each containing a unique ID and the set of cells belonging to that level set [S1].

**Data Structures:**
*   **Cell ID Map:** A mapping from cell coordinates to a unique integer ID [G].
*   **Level Set ID Array:** An array parallel to the cell data, storing the current connected component label for each cell, initialized to 0 (background) or unique temporary IDs [G].
*   **Join Tree:** A data structure mapping old level set IDs to new level set IDs to resolve cross-grid merges [S1].

**Algorithm Steps:**

1.  **Identify Grid Patches:** Select the subset of grids to process based on the region of interest [S1].
2.  **Initial Labeling:**
    *   Assign unique identification numbers to all finest-level cells within the desired level set ($v_{min} \leq v \leq v_{max}$) [S1].
    *   Assign unique identification numbers to all coarse-cells in the considered grid within the desired level set [S1].
    *   Obtain a buffer zone of one cell-width, including level set IDs [S1].
    *   Recursively examine all cells identified as level set members:
        1.  Update level set ID to be the maximum of 26 neighboring cells [S1].
        2.  If current level set ID is greater than original level set ID, repeat until it is not [S1].
        3.  Notify all neighboring cells with level set ID less than current level set ID to reexamine neighbors and update [S1].
3.  **Construct Relationship Across Grid Boundaries:** Any level set neighboring the grid boundary is added to a “join tree,” composed of an old level set ID and a new level set ID [S1].
4.  **Flatten Join Tree:** Ensure all nodes are unique and do not reference any other nodes in the join tree [S1].
5.  **Coalesce Level Sets:** Assign new level set IDs to those cells that are referenced in the join tree [S1].
6.  **Reorder Level Set IDs:** Reorder such that the largest level sets have the lowest numbers [S1].
7.  **Return Extracted Level Set Objects:** Split identified level sets into individual data containers (instances of `ExtractedRegion`) that are returned to the user [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class ExtractedRegion:
    def __init__(self, region_id):
        self.id = region_id
        self.cells = []
    def add_cell(self, cell):
        self.cells.append(cell)

def get_26_neighbors(cell_key, level_set_ids):
    # cell_key is (grid_id, x, y, z)
    gx, gy, gz = cell_key[1], cell_key[2], cell_key[3]
    neighbors = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                n = (cell_key[0], gx + dx, gy + dy, gz + dz)
                neighbors.append(n)
    return neighbors

def identify_level_sets(amr_grids, v_min, v_max, region_check):
    # 1. Identify grid patches
    grids = [g for g in amr_grids if region_check(g.center, g.extent)]

    level_set_ids = {}
    join_tree = {}

    # 2. Initial labeling & buffer zone
    for grid in grids:
        # (a) Finest-level cells in range
        for cell in grid.cells:
            if v_min <= cell.value <= v_max:
                level_set_ids[(grid.id, *cell.coords)] = grid.next_id()
        # (a) Coarse cells in range
        for cell in grid.coarse_cells:
            if v_min <= cell.value <= v_max:
                level_set_ids[(grid.id, *cell.coords)] = grid.next_id()
        # (b) Buffer zone: one cell-width beyond boundary
        for cell in grid.buffer_cells(width=1):
            if (grid.id, *cell.coords) not in level_set_ids:
                level_set_ids[(grid.id, *cell.coords)] = 0

    # (c) Recursive propagation
    changed = True
    while changed:
        changed = False
        for cell_key, current_id in list(level_set_ids.items()):
            if current_id == 0:
                continue
            neighbors = get_26_neighbors(cell_key, level_set_ids)
            max_neighbor_id = max((level_set_ids.get(n, 0) for n in neighbors), default=0)
            if max_neighbor_id > current_id:
                level_set_ids[cell_key] = max_neighbor_id
                changed = True
                # Notify neighbors with lower IDs to reexamine (handled by next while iteration)

    # 3. Construct relationship across grid boundaries
    for grid in grids:
        for cell_key in grid.boundary_cells():
            if cell_key not in level_set_ids or level_set_ids[cell_key] == 0:
                continue
            current_id = level_set_ids[cell_key]
            for n in get_26_neighbors(cell_key, level_set_ids):
                if n in level_set_ids and n not in grid.cells: # Cross-grid neighbor
                    neighbor_id = level_set_ids[n]
                    if current_id != neighbor_id:
                        join_tree.setdefault(current_id, set()).add(neighbor_id)
                        join_tree.setdefault(neighbor_id, set()).add(current_id)

    # 4. Flatten join tree (Union-Find)
    parent = {k: k for k in join_tree}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for u, vs in join_tree.items():
        for v in vs:
            root_u, root_v = find(u), find(v)
            if root_u != root_v:
                parent[root_u] = root_v
    flattened_ids = {k: find(k) for k in join_tree}

    # 5. Coalesce level sets
    final_ids = {cell_key: flattened_ids.get(old_id, old_id) for cell_key, old_id in level_set_ids.items()}

    # 6. Reorder IDs (largest sets get lowest numbers)
    counts = {}
    for cid in final_ids.values():
        counts[cid] = counts.get(cid, 0) + 1
    sorted_ids = sorted(counts.keys(), key=lambda x: counts[x], reverse=True)
    id_map = {old: new + 1 for new, old in enumerate(sorted_ids)}
    final_ids = {cell_key: id_map[cid] for cell_key, cid in final_ids.items()}

    # 7. Return extracted level set objects
    regions = {}
    for cell_key, ls_id in final_ids.items():
        if ls_id not in regions:
            regions[ls_id] = ExtractedRegion(ls_id)
        regions[ls_id].add_cell(cell_key)
    return list(regions.values())
```

**Edge Cases and Pitfalls:**
*   **Buffer Zone:** The buffer zone must be exactly one cell-width to capture cross-grid connections [S1].
*   **Precision:** Floating point comparisons for $v_{min}$ and $v_{max}$ should use epsilon tolerance if values are derived from simulations [G].
*   **Degenerate Input:** Empty grids or grids with no cells in the threshold range should be handled gracefully to avoid errors in neighbor lookups [G].
*   **Recursion Depth:** The recursive propagation step may require iterative implementation to avoid stack overflow in deep AMR hierarchies [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Handles AMR hierarchies efficiently; produces physically meaningful objects; robust to grid boundaries [G].
*   **Limitations:** Requires multiple passes over the data; join tree resolution can be complex for highly fragmented level sets [G].
*   **When to Use:** When analyzing topologically connected structures in AMR data (e.g., gas clouds, shock fronts) [G].
*   **When Not to Use:** For simple thresholding without connectivity requirements; for non-AMR data where standard connected component labeling is sufficient [G].

## Background
The method was implemented in the `yt` analysis toolkit [S1]. It was used in studies of collapsing gas clouds, specifically to examine gravitational boundedness and fragmentation scales, as detailed in Smith et al. (2009) and Turk et al. (2009) [S1]. The approach addresses the challenge of extending connected component labeling to hierarchical datasets where cells are connected across grid and refinement boundaries [S1].

## Sources
[S1] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
