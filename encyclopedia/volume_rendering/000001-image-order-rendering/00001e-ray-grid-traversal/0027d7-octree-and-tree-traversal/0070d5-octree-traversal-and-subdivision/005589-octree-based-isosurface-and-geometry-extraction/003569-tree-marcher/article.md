# Tree Marcher

Also called: Tree Marcher for Generic Grids

## Overview
The Tree Marcher is a hierarchical ray-traversal algorithm that steps a ray through a generic adaptive grid structure to locate intersections with active nodes [S1, S2]. It solves the problem of efficiently navigating sparse, multi-resolution volumes by performing empty-space ray-marching at all levels of the tree using a Hierarchical Digital Differential Analyzer (HDDA) [S3].

## How it works
The Tree Marcher operates as a stateful iterator that advances a ray through the hierarchical grid structure [S1].

**Inputs and Outputs:**
*   **Input:** An accessor object (`AccT`) providing access to the grid data, and an index-space ray (`RayT`) defining the origin and direction [S1, S2].
*   **Output:** A pointer to the intersected node (`NodeT**`), and the interval $[t_0, t_1]$ along the ray where the node exists [S1, S2].

**Data Structures:**
The class is a C++ template with the following layout [S1, S2]:
*   **Template Parameters:**
    *   `NodeT`: The node type of the tree structure being traversed.
    *   `RayT`: The ray type, containing origin, direction, and a `RealType` alias for precision.
    *   `AccT`: The accessor type used for grid access and data retrieval.
    *   `CoordT`: The coordinate type for spatial positions, defaulting to `Coord` [S1, S2].
*   **Internal Typedefs:**
    *   `ChildT`: Alias for `typename NodeT::ChildNodeType` [S1, S2].
    *   `RealType`: Alias for `typename RayT::RealType` [S1, S2].
    *   `RealT`: Alias for `RealType` [S1, S2].
    *   `CoordType`: Alias for `CoordT` [S1, S2].

**Algorithm Steps:**
1.  **Initialization:** Construct a `TreeMarcher` instance passing the `AccT` accessor [S1]. Call `init(const RayT &indexRay)` with an index-space ray to set up the internal state; the function returns `true` on success [S2].
2.  **Stepping:** Call `step(const NodeT **node, float &t0, float &t1)` repeatedly to advance through the tree [S1, S2]. It updates the output pointer `node` to point to the intersected node [S1]. It updates `t0` and `t1` to represent the start and end of the intersection interval along the ray [S1, S2]. It returns `true` if a node of type `NodeT` is intersected, and `false` otherwise [S1, S2].
3.  **Ray Access:** The internal ray state can be accessed via `ray()` for debugging or further calculation [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class TreeMarcher:
    def __init__(self, acc):
        self.acc = acc
        self.ray = None

    def init(self, index_ray):
        """Initialize the marcher with an index-space ray. Returns True on success."""
        self.ray = index_ray
        # Internal HDDA state initialization is handled by the library implementation.
        return True

    def step(self):
        """
        Step the ray through the tree.
        Populates self.current_node, self.t0, and self.t1.
        Returns True when a node of type NodeT is intersected, False otherwise.
        """
        # The exact traversal logic is implemented in the HDDA backend.
        # Sources do not specify the internal step routine, only the API signature.
        # self.current_node, self.t0, self.t1 are updated by the library call.
        pass

    def get_ray(self):
        return self.ray
```

**Edge Cases and Pitfalls:**
*   **Precision:** The use of `RealType` from `RayT` is critical for numerical stability when calculating intersection intervals at large scales or deep tree levels [S1, S2].
*   **Index Space vs. World Space:** The `init()` function expects an *index-space* ray, requiring users to transform world-space rays into index space using the grid's transform before initialization [S1, S2].

## Subtopics

### [PointTreeMarcher](7535-pointtreemarcher.md)
A specialized variant for point grids that handles the coordinate system mismatch between bucketed point data and voxel-corner-based DDA. It is chosen when working with point-based volumes in OpenVDB's `nanovdb` library.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2].
*   **Memory Complexity:** Not given in the sources [S1, S2].
*   **Measured Performance:** Not given in the sources [S1, S2].
*   **Scaling:** Not given in the sources [S1, S2].
*   **Strengths:** Generic applicability to any node type; efficient handling of sparse data; integration with OpenVDB's accessor model [S1, S2].
*   **Limitations:** Requires the ray to be in index space; does not perform sign-change detection or geometry extraction itself [S1, S2].

## Background
The Tree Marcher was developed as part of the OpenVDB library, specifically within the `nanovdb` component, to provide a generic and efficient way to traverse hierarchical grids [S1, S2]. It is built upon the Hierarchical Digital Differential Analyzer (HDDA) algorithm, which extends the classic DDA to handle multi-resolution structures [S3]. The class template design allows it to be used with various node types and accessor implementations, making it a core utility for VDB-based rendering and simulation tools [S1, S2].

## Sources
[S1] OpenVDB: TreeMarcher< NodeT, RayT, AccT, CoordT > Class Template Reference, https://academysoftwarefoundation.github.io/openvdb/classnanovdb_1_1TreeMarcher.html, fetched 2026-10-24
[S2] OpenVDB: TreeMarcher< NodeT, RayT, AccT, CoordT > Class Template Reference, https://openvdb.org/documentation/doxygen/classnanovdb_1_1math_1_1TreeMarcher.html, fetched 2026-10-25
[S3] nanovdb/util/HDDA.h File Reference - OpenVDB, https://academysoftwarefoundation.github.io/openvdb/HDDA_8h.html, fetched 2026-10-25
