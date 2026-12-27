# Bump-based Marching Cubes

Also called: Bump MC, Bump-backed Marching Cubes

## Overview
Bump-based Marching Cubes is a policy-based implementation of the Marching Cubes algorithm that leverages the Bump library to support both structured (Cartesian) and unstructured (quad/hex) meshes, whereas the native implementation only supports structured grids [S1, unofficial]. It generates a polygonal mesh and subsequently triangulates it, performing vertex welding which the native algorithm does not [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field defined on a mesh (structured or unstructured quad/hex) and an isolevel [S1, unofficial].
*   **Output:** A triangle mesh representing the isosurface [S1, unofficial].

**Data Structures:**
The implementation relies on Bump's internal data structures for field intersection and memory management [S1, unofficial]. Key optimizations involve reusing arrays to avoid temporary allocations, such as using the node-map to avoid large temporary allocations and using a bitmask to check vertex labels/cases [S1, unofficial]. The algorithm uses an Umpire QuickPool for memory allocation, typically initialized with a 20GB allocation in benchmarks [S1, unofficial].

**Steps:**
The algorithm proceeds in three main phases [S1, unofficial]:

1.  **Crossing Selection Prefilter:**
    *   **Crossing Classification:** Classifies grid cells based on scalar values relative to the isolevel [S1, unofficial].
    *   **Crossing Scan:** Scans for intersections. Optimizations include reusing crossing flags for the scan so the offsets array is no longer needed [S1, unofficial].
    *   **Crossing Compaction:** Compacts the list of active cells [S1, unofficial].

2.  **CutField:**
    *   **Classification and Sizing:** Determines the geometry of the intersection within each active cell [S1, unofficial].
    *   **Weld Pipeline:** Performs vertex welding to merge duplicate vertices. This step contributes to higher CPU time compared to the native algorithm which does not weld [S1, unofficial].
    *   **Polygon Mesh Construction:** Constructs the polygonal mesh from the classified intersections [S1, unofficial].
    *   **Other CutField Work:** Additional processing required by the Bump library's field intersection logic [S1, unofficial].

3.  **Polygon-to-Triangle Adaptation:**
    *   Converts the polygonal mesh generated in the previous phase into a triangle mesh. This extra step is a source of overhead compared to the native implementation which generates triangles directly [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bump_based_marching_cubes(field, isolevel, mesh):
    # Initialize memory pool (e.g., Umpire QuickPool)
    pool = allocate_pool(size=20 * 10**9)  # Typical benchmark value [S1, unofficial]

    # Phase 1: Crossing Selection Prefilter
    # Crossing Classification: Determine which cells intersect the isosurface
    crossing_flags = []
    for cell in mesh.cells:
        signs = [1 if field[v] > isolevel else -1 for v in cell.vertices]
        crossing_flags.append(1 if any(s != signs[0] for s in signs) else 0)

    # Crossing Scan: Find indices of crossing cells
    # Optimization: Reuse crossing flags for scan so offsets array is no longer needed [S1, unofficial]
    crossing_indices = inclusive_scan(crossing_flags)

    # Crossing Compaction: Compact the list of active cells
    active_cells = [i for i, f in enumerate(crossing_flags) if f]

    # Phase 2: CutField
    # Classification and Sizing: Determine geometry of intersection within each active cell
    # Optimization: Use bitmask to check vertex labels/cases and label empty cells [S1, unofficial]
    intersection_data = []
    for idx in active_cells:
        cell = mesh.cells[idx]
        signs = [1 if field[v] > isolevel else -1 for v in cell.vertices]
        case_id = sum((1 << i) for i, s in enumerate(signs) if s > 0)
        edges = MARCHING_CUBES_EDGE_TABLE[case_id]
        verts = []
        for e in edges:
            v0, v1 = cell.vertices[e[0]], cell.vertices[e[1]]
            t = (isolevel - field[v0]) / (field[v1] - field[v0])
            verts.append(interpolate(v0, v1, t))
        intersection_data.append(verts)

    # Weld Pipeline: Merge duplicate vertices
    # This step contributes to higher CPU time compared to the native algorithm which does not weld [S1, unofficial]
    welded_vertices, weld_map = weld_vertices(intersection_data)

    # Polygon Mesh Construction: Build polygons from intersections
    polygon_mesh = build_polygons(intersection_data, weld_map)

    # Phase 3: Polygon-to-Triangle Adaptation
    # Triangulate the polygonal mesh
    triangle_mesh = triangulate_polygon_mesh(polygon_mesh)

    return triangle_mesh

def allocate_pool(size):
    return [None] * size  # [G] Standard pool allocator initialization

def inclusive_scan(arr):
    out = [0] * len(arr)
    acc = 0
    for i, v in enumerate(arr):
        acc += v
        out[i] = acc
    return out

def interpolate(v0, v1, t):
    return (v0[0] + t*(v1[0]-v0[0]), v0[1] + t*(v1[1]-v0[1]), v0[2] + t*(v1[2]-v0[2]))

def weld_vertices(intersection_data):
    welded = []
    weld_map = {}
    for verts in intersection_data:
        for v in verts:
            key = tuple(round(c, 6) for c in v)
            if key not in weld_map:
                weld_map[key] = len(welded)
                welded.append(v)
    return welded, weld_map

def build_polygons(intersection_data, weld_map):
    polygons = []
    for verts in intersection_data:
        poly = [weld_map[tuple(round(c, 6) for c in v)] for v in verts]
        polygons.append(poly)
    return polygons

def triangulate_polygon_mesh(polygons):
    triangles = []
    for poly in polygons:
        for i in range(1, len(poly) - 1):
            triangles.append((poly[0], poly[i], poly[i+1]))
    return triangles
```

**Parameters:**
*   **Memory Pool Size:** Benchmarks use an initial allocation of 20GB for the Umpire QuickPool [S1, unofficial].
*   **Execution Policy:** Supports CPU, OpenMP, CUDA, and HIP [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **HIP Buffer Allocation:** On HIP execution, timings may include buffer allocation and initialization overhead, which is not present in CUDA timings due to `nvcc` optimization. This can lead to misleading performance comparisons if not accounted for [S1, unofficial].
*   **MSVC Link Error:** On MSVC with shared library configuration and `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON`, the large number of exported symbols from MC objects can cause a link error (LNK1189). The fix is to make the MC object a private static library [S1, unofficial].
*   **Unstructured Hex Mesh Output on CUDA:** When saving MC output for unstructured hex meshes on CUDA, the data resides on the device, so it must be copied to the host before saving to avoid errors [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The Bump-based method performs more work than the native method, specifically vertex welding and polygonal mesh generation followed by triangulation [S1, unofficial]. This results in higher CPU time.

**Measured Performance:**
Benchmarked on a $960^3$ grid over $[0,2\pi]^3$ using a gyroid scalar field at scale $(1,1,1)$, generating 8,933,625 triangles [S1, unofficial].

| Method | rzadams Seq (s) | rzadams HIP (s) | rzvector Seq (s) | rzvector CUDA (ms) |
| :--- | :--- | :--- | :--- | :--- |
| Native MC | 9.09 | 5.26 | 8.63 | 146.59 |
| Bump MC | 17.98 | 821.35 | 13.03 | 166.65 |

*Note: The table combines data from two different hardware setups (rzadams and rzvector) as reported in the source [S1, unofficial].*

*   **CPU:** Bump CPU times take about twice as long as their native counterpart [S1, unofficial].
*   **GPU:** Bump is around the same time as native for CUDA [S1, unofficial]. Bump HIP is currently several times slower than Bump CUDA but much faster than Native HIP [S1, unofficial].
*   **HIP Overhead:** The expensive native HIP runtime is likely due to buffer allocation and initialization, which could likely be improved [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Supports unstructured quad and hex meshes, unlike the native implementation [S1, unofficial].
*   **Limitations:** Higher CPU time due to welding and triangulation overhead [S1, unofficial]. HIP performance is currently inferior to CUDA due to buffer allocation overhead [S1, unofficial].

**When to Use:**
Use Bump-based Marching Cubes when working with unstructured quad or hex meshes [S1, unofficial]. Use Native Marching Cubes for structured grids where performance is critical and unstructured support is not needed [S1, unofficial].

## Background
The Bump-based Marching Cubes implementation was added to the Axom Quest library to support users who needed to run Marching Cubes on unstructured quad and hex meshes, as the existing functionality only supported structured (Cartesian) grids [S1, unofficial]. The implementation is policy-based, allowing execution on CPU, OpenMP, CUDA, and HIP [S1, unofficial]. The original implementation was left in place as it is more performant on structured grids [S1, unofficial].

## Sources
[S1] Adds a bump-based Marching Cubes option, https://github.com/llnl/axom/pull/1950, fetched 2026-10-26 (unofficial)
