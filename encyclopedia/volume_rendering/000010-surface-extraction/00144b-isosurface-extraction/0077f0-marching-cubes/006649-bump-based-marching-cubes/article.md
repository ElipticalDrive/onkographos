# Bump-based Marching Cubes

Also called: Bump MC, Bump-backed MarchingCubes

## Overview
Bump-based Marching Cubes is a policy-based isosurface extraction method that leverages the Bump library to support both structured (Cartesian) and unstructured (quad/hex) meshes, unlike the native implementation which only supports structured grids [S1, unofficial]. It generates a polygonal mesh and subsequently triangulates it, performing vertex welding to ensure manifold connectivity [S1, unofficial]. It builds on [Isosurface extraction](30-isosurface-extraction.md) and extends its capabilities to unstructured topologies [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field defined on a grid (structured or unstructured quad/hex) [S1, unofficial].
*   **Output:** A triangle mesh representing the isosurface [S1, unofficial].

**Data Structures:**
The implementation relies on Bump's data structures for grid traversal and field intersection [S1, unofficial]. Key internal arrays include:
*   `crossing_flags`: Bitmask indicating which cell edges intersect the isosurface [S1, unofficial].
*   `old-to-new-map`: Array mapping original cell indices to compacted indices after filtering [S1, unofficial].
*   `node-map`: Maps grid nodes to unique vertex indices in the output mesh [S1, unofficial].
*   `polygon_mesh`: Intermediate structure holding vertices and polygonal faces before triangulation [S1, unofficial].

**Numbered Steps:**
1.  **Crossing Selection Prefilter:**
    1.  **Crossing Classification:** Iterate over cells and determine which edges cross the isosurface based on vertex scalar values, storing results as crossing flags [S1, unofficial].
    2.  **Crossing Scan:** Perform a parallel inclusive scan on the crossing flags to determine the number of crossings per cell and their offsets [S1, unofficial]. Optimizations reuse crossing flags for the scan so an explicit offsets array is not needed [S1, unofficial].
    3.  **Crossing Compaction:** Compact the list of cells containing crossings by scanning directly into the `old-to-new-map` array and avoiding initialization of arrays that will be immediately overwritten [S1, unofficial].
2.  **CutField Phase:**
    1.  **Classification and Sizing:** For each cell with crossings, classify the topological case using a bitmask to check vertex labels/cases and determine the size of the polygon to be generated [S1, unofficial]. Empty cells are labeled and skipped [S1, unofficial].
    2.  **Weld Pipeline:** Identify vertices that should be merged (welded) to ensure topological correctness [S1, unofficial]. This step is performed by the Bump algorithm but not the native algorithm, contributing to higher CPU time [S1, unofficial].
    3.  **Polygon Mesh Construction:** Generate the polygonal faces for the isosurface within each cell [S1, unofficial]. The `node-map` is reused to avoid large temporary allocations [S1, unofficial].
    4.  **Other CutField Work:** Additional processing required by the Bump library's field intersection logic [S1, unofficial].
3.  **Polygon-to-Triangle Adaptation:**
    1.  Convert the generated polygonal mesh into a triangle mesh [S1, unofficial]. This is an extra step compared to the native implementation which generates triangles directly, serving as a source of overhead [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bump_based_marching_cubes(grid, scalar_field, isovalue):
    num_cells = len(grid.cells)
    # 1. Crossing Selection Prefilter
    # Crossing Classification: bitmask of crossing edges per cell
    crossing_flags = [0] * num_cells
    for i in range(num_cells):
        cell = grid.cells[i]
        flags = 0
        for e_idx, edge in enumerate(cell.edges):
            if (scalar_field[edge.v0] - isovalue) * (scalar_field[edge.v1] - isovalue) < 0:
                flags |= (1 << e_idx)
        crossing_flags[i] = flags

    # Crossing Scan: inclusive scan on crossing flags
    # Reuse crossing_flags to store cumulative counts
    for i in range(1, num_cells):
        crossing_flags[i] += crossing_flags[i-1]
    
    # Crossing Compaction: scan directly into old-to-new-map
    old_to_new_map = [0] * num_cells
    count = 0
    for i in range(num_cells):
        if crossing_flags[i] != 0:
            old_to_new_map[i] = count
            count += 1
    num_compacted_cells = count

    # 2. CutField Phase
    node_map = {}
    next_vertex = 0
    polygon_mesh = []

    for new_idx in range(num_compacted_cells):
        orig_idx = 0
        for i in range(num_cells):
            if old_to_new_map[i] == new_idx:
                orig_idx = i
                break
        
        cell = grid.cells[orig_idx]
        # Classification and Sizing: bitmask check vertex labels/cases
        case = 0
        for e_idx, edge in enumerate(cell.edges):
            if scalar_field[edge.v0] > isovalue:
                case |= (1 << e_idx)
        
        if case == 0:
            continue

        # Weld Pipeline: identify vertices to merge
        welded_vertices = []
        for e_idx, edge in enumerate(cell.edges):
            if (case >> e_idx) & 1:
                v_key = (edge.v0, edge.v1)
                if v_key in node_map:
                    welded_vertices.append(node_map[v_key])
                else:
                    node_map[v_key] = next_vertex
                    welded_vertices.append(next_vertex)
                    next_vertex += 1

        # Polygon Mesh Construction
        polygon_mesh.append(welded_vertices)

    # 3. Polygon-to-Triangle Adaptation
    triangle_mesh = []
    for poly in polygon_mesh:
        if len(poly) < 3:
            continue
        for i in range(1, len(poly) - 1):
            triangle_mesh.append((poly[0], poly[i], poly[i+1]))

    return triangle_mesh
```

**Parameters:**
*   **Memory Pool:** The implementation uses an Umpire QuickPool with an initial allocation of 20GB [S1, unofficial].
*   **Execution Policy:** Supports CPU, OpenMP, CUDA, and HIP execution spaces [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **HIP Buffer Allocation:** On HIP execution, timings may include buffer allocation and initialization overhead, which is not present in CUDA timings due to `nvcc` optimization [S1, unofficial]. This can lead to misleading performance comparisons if not accounted for [S1, unofficial].
*   **MSVC Link Error:** On MSVC with shared library configuration and `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON`, the large number of exported symbols from MC objects can cause a link error (LNK1189) [S1, unofficial]. The fix is to make the MC object a private static library [S1, unofficial].
*   **Unstructured Hex Mesh Output:** When saving MC output for unstructured hex meshes on CUDA, the data resides on the device, so it must be copied to the host before saving to avoid errors [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The method performs more work than the native Marching Cubes implementation on structured grids due to vertex welding and the extra triangulation step [S1, unofficial].

**Measured Performance:**
Benchmarked on a $960^3$ grid over $[0,2\pi]^3$ using a gyroid scalar field at scale $(1,1,1)$, generating 8,933,625 triangles [S1, unofficial].

| Method | rzadams Seq | rzadams HIP | rzvector Seq | rzvector CUDA |
| :--- | :--- | :--- | :--- | :--- |
| **Native MC** | 9.09 s | 5.26 s | 8.63 s | 146.59 ms |
| **Bump MC** | 17.98 s | 821.35 ms | 13.03 s | 166.65 ms |

*Note: Seq entries have the form inclusive (exclusive). GPU entries have the form inclusive (exclusive; %GPU) [S1, unofficial]. The "rzadams" and "rzvector" labels refer to specific hardware configurations in the source [S1, unofficial].*

**Scaling and Limitations:**
*   Bump MC is around the same time as Native MC on CUDA but significantly slower on HIP due to buffer allocation overhead [S1, unofficial].
*   Bump CPU times take about twice as long as their native counterpart, largely due to welding [S1, unofficial].
*   The method is slower on structured grids than the native implementation but provides the advantage of supporting unstructured meshes [S1, unofficial].

**When to Use:**
Use Bump-based Marching Cubes when working with unstructured quad or hex meshes, or when the flexibility of the Bump library's execution policies (HIP/CUDA/OpenMP) is required [S1, unofficial]. Avoid it if maximum performance on structured grids is the primary concern, as the native implementation is faster [S1, unofficial].

## Background
Bump-based Marching Cubes was introduced as part of the Axom Quest library to extend Marching Cubes functionality beyond structured grids [S1, unofficial]. The original implementation only supported structured (Cartesian) grids, but user requests necessitated support for unstructured quad and hex meshes [S1, unofficial]. The implementation is policy-based, allowing execution on CPU, OpenMP, CUDA, and HIP backends [S1, unofficial].

## Sources
[S1] Adds a bump-based Marching Cubes option, https://github.com/llnl/axom/pull/1950, fetched 2026-10-26 (unofficial)
