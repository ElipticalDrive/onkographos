# LevelSetHDDA

Also called: Hierarchical DDA for Level Sets, Hierarchical Digital Differential Analyzer for Level Set trees, LevelSet Hierarchical DDA, LevelSetHDDA (Hierarchical DDA for Level Sets) [S1, unofficial]

## Overview
LevelSetHDDA is a specialized Hierarchical Digital Differential Analyzer (HDDA) designed for static intersection testing of rays against level set trees [S1, S3, unofficial]. It recursively traverses the VDB tree hierarchy from a specified node level down to the leaf level to determine intersection validity [S2, S3, unofficial]. It sets itself apart from general volume HDDA methods by specializing the traversal logic for level set topology, specifically handling the transition from node-level existence checks to voxel-level surface evaluation [S1, S3, unofficial].

## How it works
LevelSetHDDA operates as a template struct that performs a static test to determine intersection validity using a provided `TesterT` object [S1, S3, unofficial]. It relies on the `math::DDA` class to step through the grid coordinates along the ray [S1, S2, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `TreeT`: Specifies the VDB tree type containing the level set data [S2, S3, unofficial].
    *   `NodeLevel`: A template integer parameter specifying the current node level in the hierarchy being tested [S2, S3, unofficial].
    *   `tester`: An instance of a `TesterT` class that provides the ray, checks node existence, sets traversal ranges, and evaluates voxel-level intersections [S1, S2, S3, unofficial].
*   **Outputs**:
    *   `bool`: Returns `true` if an intersection is found or a valid node is encountered, `false` otherwise [S1, S2, S3, unofficial].

### Data Structures
The method uses type aliases derived from the tree structure to identify the current node type [S1, S2, unofficial].
*   `ChainT`: Defined as `typename TreeT::RootNodeType::NodeChainType` [S1, S2, unofficial].
*   `NodeT`: Defined as `typename ChainT::template Get<NodeLevel>` [S1, S2, unofficial].
The underlying `math::DDA` instance is templated on the ray type and the total number of dimensions of the current node (`NodeT::TOTAL`) [S1, S2, unofficial]. For the leaf specialization, it is templated on the ray type and `0` (voxel level) [S1, S2, unofficial].

### Algorithm Steps
The algorithm is implemented via two template specializations: the general recursive case and the base case for leaf voxels [S1, S2, S3, unofficial].

1.  **General Case (`NodeLevel >= 0`)**:
    1.  Initialize a `math::DDA` instance for the current `NodeT` using the ray from the tester: `math::DDA<typename TesterT::RayT, NodeT::TOTAL> dda(tester.ray())` [S1, S2, S3, unofficial].
    2.  Enter a loop that processes the current voxel, then advances [S1, S2, S3, unofficial].
    3.  Inside the loop, check if the current voxel coordinate contains the node type: `tester.template hasNode<NodeT>(dda.voxel())` [S1, S2, S3, unofficial].
    4.  If the node exists, set the traversal range for the tester to the current DDA time interval: `tester.setRange(dda.time(), dda.next())` [S1, S2, S3, unofficial].
    5.  Recursively call `LevelSetHDDA<TreeT, NodeLevel-1>::test(tester)` [S1, S2, S3, unofficial].
    6.  If the recursive call returns `true`, return `true` immediately [S1, S2, S3, unofficial].
    7.  If the node does not exist or the recursive call returns `false`, continue the loop [S1, S2, S3, unofficial].
    8.  If the loop completes without returning `true`, return `false` [S1, S2, S3, unofficial].

2.  **Base Case (`NodeLevel = -1`)**:
    1.  Initialize a `math::DDA` instance for voxels: `math::DDA<typename TesterT::RayT, 0> dda(tester.ray())` [S1, S2, S3, unofficial].
    2.  Initialize the tester with the starting time: `tester.init(dda.time())` [S1, S2, S3, unofficial].
    3.  Enter a loop that evaluates the current voxel, then advances [S1, S2, S3, unofficial].
    4.  Inside the loop, evaluate the voxel intersection: `tester(dda.voxel(), dda.next())` [S1, S2, S3, unofficial].
    5.  If the tester returns `true`, return `true` immediately [S1, S2, S3, unofficial].
    6.  If the loop completes without returning `true`, return `false` [S1, S2, S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class DDA:
    """Standard Digital Differential Analyzer for ray traversal [G]."""
    def __init__(self, ray, dims):
        self.ray = ray
        self.dims = dims
        self.t = 0.0
        self.voxel = (0, 0, 0)
        self.next_t = 0.0
    def time(self): return self.t
    def next(self): return self.next_t
    def voxel(self): return self.voxel
    def step(self):
        """Advance DDA to next voxel along ray [G]. Returns False when ray exits bounds."""
        self.t = self.next_t
        self.voxel = (self.voxel[0] + 1, self.voxel[1], self.voxel[2])
        self.next_t += 1.0
        return True

class LevelSetHDDA:
    def __init__(self, tree, node_level):
        self.tree = tree
        self.node_level = node_level

    def test(self, tester):
        node_total = self.tree.get_node_total(self.node_level)
        dda = DDA(tester.ray(), node_total)
        while True:
            if tester.has_node(self.node_level, dda.voxel()):
                tester.set_range(dda.time(), dda.next())
                child = LevelSetHDDA(self.tree, self.node_level - 1)
                if child.test(tester):
                    return True
            if not dda.step():
                break
        return False

class LevelSetHDDALeaf(LevelSetHDDA):
    def __init__(self, tree):
        super().__init__(tree, -1)

    def test(self, tester):
        dda = DDA(tester.ray(), 0)
        tester.init(dda.time())
        while True:
            if tester(dda.voxel(), dda.next()):
                return True
            if not dda.step():
                break
        return False
```

### Parameters and Edge Cases
*   `NodeLevel` must be a valid level in the tree hierarchy or `-1` for the leaf specialization [S2, S3, unofficial].
*   `TesterT` must implement `hasNode<NodeT>(coord)`, `setRange(t0, t1)`, `init(t)`, and `operator()(voxel, t)` (or equivalent) [S1, S2, S3, unofficial].
*   Precision handling is not given in the sources. [S1, unofficial]
*   Boundary termination is handled by `dda.step()` returning `false` when the ray exits the grid or node bounds [S1, S2, S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources. [S1, unofficial]
*   **Memory Complexity**: Not given in the sources. [S1, unofficial]
*   **Strengths**: Not given in the sources. [S1, unofficial]
*   **Limitations**: Not given in the sources. [S1, unofficial]
*   **When to use**: Not given in the sources. [S1, unofficial]
*   **When not to use**: Not given in the sources. [S1, unofficial]

## Background
LevelSetHDDA is part of the OpenVDB library, developed by DreamWorks Animation and later maintained by the Academy Software Foundation [S3, unofficial]. It is defined in the `openvdb/math/DDA.h` header [S1, S2, unofficial]. The method is a specialization of the general Hierarchical DDA framework within OpenVDB, tailored for the specific requirements of level set data structures [S1, S2, S3, unofficial].

## Sources
[S1] OpenVDB: openvdb/math/DDA.h Source File, https://academysoftwarefoundation.github.io/openvdb/DDA_8h_source.html, fetched 2026-10-24 (unofficial)
[S2] OpenVDB: openvdb/math/DDA.h Source File, https://www.openvdb.org/documentation/doxygen/DDA_8h_source.html, fetched 2026-10-26 (unofficial)
[S3] GitHub - openvdbdev/openvdb, https://github.com/openvdbdev/openvdb, fetched 2026-10-27 (unofficial)
