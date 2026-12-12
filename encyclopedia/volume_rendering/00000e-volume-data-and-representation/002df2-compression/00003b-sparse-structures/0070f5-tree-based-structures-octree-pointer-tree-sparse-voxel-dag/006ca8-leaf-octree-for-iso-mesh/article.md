# Leaf Octree for Iso Mesh

Also called: leafoctree

## Overview
The Leaf Octree is a compact spatial data structure for storing iso-surface mesh elements (quads and points) in a leaf node of an octree, using a 30-bit index and 1-bit flags per node entry [S1, unofficial]. It stores explicit geometric primitives rather than volumetric density values, optimizing for surface rendering rather than volume integration [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of iso-surface primitives (points and quads) derived from a scalar field or geometric definition [S1, unofficial].
*   **Output:** A tree structure allowing for traversal and ray-intersection testing against the stored mesh [S1, unofficial].

**Data Structures**
The core storage unit is a 32-bit unsigned integer (`u32`) per node entry, packed as follows [S1, unofficial]:
*   Bits 0–29: `idx` (30-bit unsigned integer) – An index pointing to data in a separate buffer [S1, unofficial].
*   Bit 30: `isleaf` (1-bit boolean) – Indicates if the node is a leaf [S1, unofficial].
*   Bit 31: `empty` (1-bit boolean) – Indicates if the node contains no data [S1, unofficial].

Leaf nodes store specific primitive types [S1, unofficial]:
1.  **Points:** Represented by a `point` structure containing `pos` (`vec3f` for world position), `ownerlo` (`u32` for parent leaf or collapsed point pointer), and optionally `ownerhi` (`u32` for high 32 bits if 64-bit pointers are used) [S1, unofficial]. The lowest bit of `ownerlo` indicates if the point is merged [S1, unofficial].
2.  **Quads:** Represented by a `quad` structure containing `index[4]` (3-component signed char array for vertex indices) and `matindex` (`u32`) [S1, unofficial].

**Algorithm: Construction and Traversal**
The sources do not provide a complete construction or traversal algorithm [G]. Implementers must handle spatial segmentation using a `SUBGRID` constant of 16 and bucket primitives into leaf nodes [S1, unofficial]. Standard octree traversal applies: traverse from root, skip empty nodes, and test intersections against primitives stored in leaf nodes [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data Layout Definitions
class NodeEntry:
    idx: int      # Bits 0-29
    isleaf: bool  # Bit 30
    empty: bool   # Bit 31

class Point:
    pos: list[float]  # vec3f
    ownerlo: int      # u32
    ownerhi: int = 0  # u32, optional

class Quad:
    index: list[int]  # array[i8, 4]
    matindex: int     # u32

class IsoSurfaceOctreeNode:
    children: list['NodeEntry'] = None
    leaf: 'IsoSurfaceOctreeNode' = None
    bvh: object = None
    org: list[int]      # vec3i
    level: int          # 30-bit
    isleaf: bool
    empty: bool
    flag: int           # 32-bit

# Construction Logic (Simplified)
def build_leaf_octree(primitives, bounds):
    root = NodeEntry()
    root.empty = False
    root.isleaf = False
    subdivide(root, bounds, depth=0)
    return root

def subdivide(node, bounds, depth):
    # The sources do not provide the exact subdivision logic [G]
    if depth >= 10:  # Typical max depth [G]
        node.isleaf = True
        return

    # Check occupancy against primitives [G]
    has_geometry = any(primitive.intersects(bounds) for primitive in primitives)
    if has_geometry:
        node.empty = False
        if len(primitives_in_bounds(bounds)) == 1:
            node.isleaf = True
            # Store reference in idx
        else:
            node.isleaf = False
            node.children = [NodeEntry() for _ in range(8)]
            for i in range(8):
                child_bounds = get_child_bounds(bounds, i)
                subdivide(node.children[i], child_bounds, depth + 1)
    else:
        node.empty = True
        node.isleaf = False
```

**Edge Cases and Pitfalls**
*   **Pointer Size:** The `ownerlo` field assumes 32-bit pointers [S1, unofficial].
*   **64-bit Pointers:** If 64-bit pointers are required, `ownerhi` must be included, altering the memory layout [S1, unofficial].
*   **Merged Points:** The lowest bit of `ownerlo` is reserved for merge status [S1, unofficial].
*   **Addressing Guard:** Implementers must ensure this bit is not used for addressing [S1, unofficial].
*   **Precision:** Vertex indices in quads are stored as signed chars (`i8`) [S1, unofficial].
*   **Vertex Limit:** This limits the number of vertices per quad to 256 [S1, unofficial].

## Subtopics

### Iso Surface Octree
An extension of the Leaf Octree that integrates a Bounding Volume Hierarchy (BVH) for accelerated ray tracing [S1, unofficial]. It uses a `SUBGRID` constant of 16 for spatial segmentation [S1, unofficial]. It stores points with `ownerlo` and `ownerhi` pointers and supports merged points via the LSB of `ownerlo` [S1, unofficial]. Each node contains a union of `children` and `leaf` pointers, a `bvh` reference, `org` (`vec3i`), a 30-bit `level`, `isleaf`, `empty`, and a 32-bit `flag` [S1, unofficial]. Choose this variant when ray-tracing performance is critical and the scene contains complex iso-surfaces requiring hierarchical acceleration [S1, unofficial].

## Operating characteristics
*   **Memory:** Memory usage scales with the number of surface primitives rather than volume [S1, unofficial].
*   **Performance:** Ray tracing performance is enhanced by the optional BVH integration in the Iso Surface Octree variant [S1, unofficial].
*   **Limitations:** The structure is limited to iso-surface meshes and is not suitable for volumetric data [S1, unofficial]. The 8-bit vertex index limit in quads restricts mesh complexity per leaf [S1, unofficial].

## Background
The Leaf Octree was introduced in the `mini.q` project by bsegovia as a compact structure for storing iso-surface mesh elements [S1, unofficial].

## Sources
[S1] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
