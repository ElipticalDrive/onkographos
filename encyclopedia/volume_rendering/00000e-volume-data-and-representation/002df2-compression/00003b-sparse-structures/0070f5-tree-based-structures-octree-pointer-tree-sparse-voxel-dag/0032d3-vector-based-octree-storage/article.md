# Vector-based Octree Storage

Also called: Vector3 Octree, Packed Vector Octree

## Overview
Vector-based Octree Storage packs sparse octree node geometry and branching flags into fixed-size floating-point vectors to reduce memory overhead [S1, unofficial]. It explicitly stores node centers and child masks in vector components rather than deriving positions from traversal depth or using separate pointer fields [S1, unofficial].

## How it works
**Inputs:** A constructed sparse octree where each node has a spatial center $(x, y, z)$ and a set of active children (0–8) [S1, unofficial].
**Outputs:** A linear array of floating-point vectors representing the serialized octree [S1, unofficial].

**Data Structures:**
Each octree node is represented by a single vector $V = (x, y, z, w)$ [S1, unofficial].
- $x, y, z$: The center coordinates of the node's bounding box [S1, unofficial].
- $w$: A flags field containing control information [S1, unofficial].

**Flags Layout:**
The $w$ component denotes which of the 8 possible octant children follow in the linear buffer, requiring 8 bits [S1, unofficial]. Bit $i$ is set if the $i$-th child exists in a fixed traversal order [S1, unofficial]. Additional bits in $w$ may store object counts or pointers to object lists if the node contains leaf data [S1, unofficial].

**Entity Storage:**
Entities stored in leaf nodes are represented as bounding boxes using vectors where $r, g, b$ represent dimensions and $w$ stores auxiliary data [S1, unofficial]. A special marker vector indicates that an object list follows the node's children in the buffer; the marker can be defined such that $w + z$ equals a predefined magic value [S1, unofficial].

**Algorithm:**
1. **Build:** Construct the octree recursively and populate it with objects [S1, unofficial].
2. **Flag:** For each node, determine the 8-bit child mask based on which children are non-null and encode it into the $w$ component [S1, unofficial].
3. **Serialize:** Perform a depth-first or breadth-first traversal of the tree [S1, unofficial].
4. **Output:** For each node, write its $(x, y, z, w)$ vector to a memory buffer [S1, unofficial].
5. **Append Objects:** If a node contains objects, append the special marker vector, followed by the object identifier or bounding box vectors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec4:
    def __init__(self, x, y, z, w):
        self.x, self.y, self.z, self.w = x, y, z, w

MAGIC_SUM = 1000.0  # Predefined constant for marker detection [G]

def serialize_octree(root):
    buffer = []
    def visit(node):
        if node is None:
            return
        w_flags = 0
        for i in range(8):
            if node.children[i] is not None:
                w_flags |= (1 << i)
        vec = Vec4(node.center.x, node.center.y, node.center.z, float(w_flags))
        buffer.append(vec)
        for i in range(8):
            if node.children[i] is not None:
                visit(node.children[i])
        if node.has_objects:
            marker = Vec4(0.0, 0.0, 0.0, MAGIC_SUM)
            buffer.append(marker)
            for obj in node.objects:
                obj_vec = Vec4(obj.dim.x, obj.dim.y, obj.dim.z, obj.other_data)
                buffer.append(obj_vec)
    visit(root)
    return buffer
```

**Parameters:**
- **Texture Capacity:** A 512×512 texture can hold a fully packed octree 5 levels deep (32,768 nodes) with 8 objects each, or a 4-level octree with 64 objects each [S1, unofficial].

**Edge Cases:**
- **Serialization Order:** The traversal order (depth-first or breadth-first) must be consistent between build and traversal to ensure correct child resolution [G].
- **Marker Detection:** The magic value check relies on a fixed $z$ component (typically 0.0) to guarantee $w + z$ matches the target sum without arithmetic drift [G].

## Subtopics

### Branch-On-Need Octree
A variant that stores only values located inside the original volume dataset, unlike a full octree which might pad to the next power-of-two cube [S2, unofficial]. Internal nodes store min/max values of their sub-tree [S2, unofficial]. It is constructed for the next power-of-two cube but prunes nodes outside the original volume bounds [S2, unofficial]. The number of nodes per level is calculated from the side-length using binary locational codes of the maximal position; for a $5 \times 5 \times 4$ volume (fitting in $8 \times 8 \times 8$), Level 2 nodes = $(1+1)\times(1+1)\times(0+1) = 4$, Level 3 nodes = $(3+1)\times(3+1)\times(1+1) = 32$, and Level 4 leaf nodes = $(4+1)\times(4+1)\times(3+1) = 100$ [S2, unofficial]. Each node stores a three-bit code defining whether each of the eight children branches and a pointer to the first child [S2, unofficial]. Introduced by Wilhelms et al. for non-power-of-two volumes to improve isosurface generation performance [S2, unofficial].

## Operating characteristics
- **Memory Efficiency:** Significantly reduces memory footprint compared to explicit pointer trees by eliminating pointer overhead and packing data into dense vector formats; a 512×512 texture can store tens of thousands of nodes [S1, unofficial].
- **Traversal Speed:** Requires parsing the $w$ flags to determine child existence, which may add branching overhead compared to implicit traversal, but data locality in the linear buffer can improve cache performance [G].
- **Limitations:** The reliance on fixed-size vectors limits the amount of metadata that can be stored per node [G]. The method assumes a specific serialization order which must be consistent between build and traversal [G].

## Background
The concept of storing octree nodes as `vector3` structures with a flags field in the $w$ component was proposed in the context of efficient storage for sparse octrees in graphics programming [S1, unofficial]. It was suggested as a method to pack octree data into texture buffers for GPU processing, leveraging the ability to store four floats per texel [S1, unofficial]. The approach allows for deep trees to be stored in limited texture memory, such as DX9 4K×4K limits [S1, unofficial].

## Sources
[S1] Efficient storage for a sparse octree?, https://stackoverflow.com/questions/6085209/efficient-storage-for-a-sparse-octree, fetched 2026-10-26 (unofficial)
[S2] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
