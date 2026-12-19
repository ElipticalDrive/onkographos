# Tree Marcher

Also called: Tree Marcher for Generic Grids

## Overview
The Tree Marcher is a hierarchical ray traversal algorithm that steps a ray through a generic adaptive grid structure to locate intersections with active nodes [S1, S2]. It solves the problem of efficiently skipping empty space in sparse volumetric data by leveraging the tree hierarchy [G].

## How it works
The Tree Marcher operates as a stateful iterator that advances a ray through a tree structure, identifying the next active node intersected by the ray and the parameter interval $[t_0, t_1]$ within which that node resides [G]. It relies on a Digital Differential Analyzer (DDA) for spatial stepping, specifically a Hierarchical DDA (HDDA) which handles the variable resolution of the tree [S3].

### Inputs and Outputs
*   **Input**: An accessor object `acc` of type `AccT` providing access to the grid data, and an index-space ray `indexRay` of type `RayT` defining the path [S1, S2].
*   **Output**: Upon a successful step, the method populates a pointer to the intersected `NodeT`, and the floating-point parameters `t0` (entry) and `t1` (exit) of the intersection interval [S1, S2].

### Data Structures
The `TreeMarcher` is a C++ class template defined in the `nanovdb::math` namespace [S2]. It encapsulates the traversal state and configuration via template parameters and internal typedefs [S1, S2].

**Template Parameters:**
*   `NodeT`: The node type of the tree structure being traversed [S1, S2, S3].
*   `RayT`: The ray type containing origin, direction, and precision information [S1, S2, S3].
*   `AccT`: The accessor type used for grid access and tree traversal [S1, S2, S3].
*   `CoordT`: The coordinate type for spatial positions, defaulting to `Coord` [S1, S2, S3].

**Internal Typedefs:**
*   `ChildT`: Defined as `typename NodeT::ChildNodeType` [S1, S2].
*   `RealType`: Defined as `typename RayT::RealType` [S1, S2].
*   `RealT`: Alias for `RealType` [S1, S2].
*   `CoordType`: Alias for `CoordT` [S1, S2].

### Algorithm Steps
1.  **Initialization**: The user constructs a `TreeMarcher` instance by passing the grid accessor `acc` to the constructor `TreeMarcher(AccT &acc)` [S1]. The traversal is initiated by calling `init(indexRay)` [S2]. This function validates the ray and prepares the internal DDA state for stepping through the tree in index space [S1, S2]. It returns `true` on success [S2].
2.  **Stepping**: The user repeatedly calls `step(&node, t0, t1)` [S1, S2]. This function advances the ray through the hierarchy:
    *   It uses the internal HDDA to determine the next node boundary intersection [S3].
    *   If the ray intersects an active node of type `NodeT`, the function returns `true` [S1, S2].
    *   It populates `node` with a pointer to the intersected node [S1, S2].
    *   It populates `t0` and `t1` with the start and end of the intersection interval along the ray [S1, S2].
    *   If the ray exits the tree or does not hit an active node of the specified type, it returns `false` [S1, S2].
3.  **Ray Access**: The current ray state can be retrieved via `ray()` for debugging or further calculation [S1, S2].

### Parameters
The template parameters `NodeT`, `RayT`, `AccT`, and `CoordT` define the traversal behavior and data types [S1, S2, S3]. Typical values are not given in the sources.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class TreeMarcher:
    def __init__(self, acc):
        self.acc = acc
        self.ray = None

    def init(self, index_ray):
        self.ray = index_ray
        return True

    def step(self, node_ref, t0_ref, t1_ref):
        # Advances ray through tree using internal HDDA
        # Populates node_ref, t0_ref, t1_ref if NodeT is intersected
        # Returns True if intersected, False otherwise
        # Internal HDDA traversal logic is implementation-specific
        return False

# Usage pattern
acc = GridAccessor()
index_ray = Ray()
marcher = TreeMarcher(acc)
if not marcher.init(index_ray):
    raise RuntimeError("Failed to initialize TreeMarcher")
node_ptr = None
t0 = 0.0
t1 = 0.0
while True:
    hit = marcher.step(node_ptr, t0, t1)
    if not hit:
        break
    # Process the intersected node
    # node_ptr points to the active NodeT
    # t0 and t1 define the interval of intersection
    print(f"Intersected node at t=[{t0}, {t1}]")
```

### Edge Cases and Pitfalls
*   **Empty Space**: The algorithm is designed to skip empty space efficiently [S3]. If the ray passes entirely through empty regions, `step()` will return `false` immediately after initialization or after the last active node [S1, S2].
*   **Node Type Mismatch**: The `step` function specifically looks for nodes of type `NodeT` [S1, S2]. If the tree contains different node types and `NodeT` is set to a specific type, the marcher will only report intersections with that specific type [S1, S2].

## Subtopics

### [PointTreeMarcher](7535-pointtreemarcher.md)
A specialized variant for point grids that handles the coordinate system mismatch between bucketed voxel centers and DDA node corners. Choose this when working with point-based volume representations in OpenVDB/NanoVDB.

## Operating characteristics
*   **Time Complexity**: The traversal time is proportional to the number of active nodes intersected by the ray, plus the cost of traversing empty space [G]. The HDDA allows for efficient steps depending on the tree depth and sparsity, significantly faster than linear grid traversal for sparse data [S3].
*   **Memory Complexity**: The `TreeMarcher` itself has minimal memory overhead, storing only the ray state and DDA variables [G]. It does not allocate additional structures for the traversal [G].
*   **Strengths**: Efficiently handles sparse, adaptive grids; generic implementation supports various node types; integrates seamlessly with OpenVDB/NanoVDB ecosystem [S1, S2].
*   **Limitations**: Requires an accessor object; specific to the OpenVDB/NanoVDB data structure; not a general-purpose ray tracer for arbitrary meshes [G].
*   **When to use**: Use when marching rays through sparse volumetric data stored in OpenVDB/NanoVDB grids to find active regions for further processing (e.g., sampling, isosurface extraction) [S1, S2].
*   **When not to use**: Do not use for dense uniform grids where a simple linear DDA is sufficient, or for non-hierarchical data structures [S3].

## Background
The `TreeMarcher` is part of the NanoVDB library, developed by the Academy Software Foundation as part of the OpenVDB project [S1, S2]. It is implemented in the `nanovdb::math` namespace and relies on the `HDDA` (Hierarchical Digital Differential Analyzer) for spatial stepping logic [S2, S3]. The class template provides a generic way to traverse hierarchical grids to locate node intersections [S1, S2].

## Sources
[S1] OpenVDB: TreeMarcher< NodeT, RayT, AccT, CoordT > Class Template Reference, https://academysoftwarefoundation.github.io/openvdb/classnanovdb_1_1TreeMarcher.html, fetched 2026-10-24
[S2] OpenVDB: TreeMarcher< NodeT, RayT, AccT, CoordT > Class Template Reference, https://openvdb.org/documentation/doxygen/classnanovdb_1_1math_1_1TreeMarcher.html, fetched 2026-10-25
[S3] nanovdb/util/HDDA.h File Reference - OpenVDB, https://academysoftwarefoundation.github.io/openvdb/HDDA_8h.html, fetched 2026-10-25
