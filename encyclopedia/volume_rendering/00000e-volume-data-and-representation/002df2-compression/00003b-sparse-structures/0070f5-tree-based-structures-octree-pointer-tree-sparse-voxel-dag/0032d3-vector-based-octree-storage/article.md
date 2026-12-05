# Vector-based Octree Storage
## Overview
Vector-based Octree Storage is a compact memory layout for sparse octrees that encodes node geometry and child pointers into `vector3` (or `vec4`) structures, typically stored in linear buffers or textures [S1, unofficial]. It solves the problem of high memory overhead in traditional pointer-based octrees by replacing explicit child pointers with implicit spatial offsets and packing occupancy flags into the `w` component of the node vector [S1, unofficial].

## How it works
**Inputs:** A constructed octree hierarchy containing nodes and associated entities (e.g., bounding boxes or objects) [S1, unofficial].
**Outputs:** A linear memory buffer (or texture) of `vector3`/`vec4` elements representing the serialized octree [S1, unofficial].

**Data Structures:**
1.  **Node Vector:** A `vector3` (or `vec4`) where `x, y, z` represent the center point coordinates of the node, and `w` is a flags field [S1, unofficial]. The lower 8 bits of `w` denote which of the 8 possible child octants follow the current node [S1, unofficial].
2.  **Entity Vector:** A `vector3` (or `vec4`) where `r, g, b` represent the bounding box dimensions, and `w` stores other data or metadata [S1, unofficial].
3.  **List Marker Vector:** A special `vector3`/`vec4` indicating that a list of objects follows [S1, unofficial]. A common heuristic uses a magic value, such as `w + z` equaling a specific constant, or a function `func(x, y)` denoting the count of following objects [S1, unofficial].

**Algorithm:**
1.  **Build:** Construct the octree in memory [S1, unofficial]. Each node stores its center and occupancy flags [S1, unofficial]. Entities are stored as bounding boxes [S1, unofficial].
2.  **Serialize:** Walk the octree and output vectors to a memory buffer [S1, unofficial].
3.  **Append Entities:** If a node contains entities, output the List Marker Vector, followed by the object identifier vectors for each object [S1, unofficial].
4.  **Store:** The resulting buffer can be mapped to a 2D texture [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
MAGIC_VALUE = 0x7FFFFFFF

def serialize_octree(root_node):
    buffer = []
    
    def make_node_vector(center, child_flags):
        w = child_flags & 0xFF
        return (center[0], center[1], center[2], w)
    
    def make_entity_vector(dimensions, metadata):
        return (dimensions[0], dimensions[1], dimensions[2], metadata)
    
    def make_list_marker():
        return (0, 0, 0, MAGIC_VALUE)
    
    def walk(node):
        if node is None:
            return
        
        node_vec = make_node_vector(node.center, node.child_flags)
        buffer.append(node_vec)
        
        if node.has_objects:
            buffer.append(make_list_marker())
            
            for obj in node.objects:
                entity_vec = make_entity_vector(obj.bbox_dimensions, obj.metadata)
                buffer.append(entity_vec)
        
        for i in range(8):
            if (node.child_flags >> i) & 1:
                walk(node.children[i])
    
    walk(root_node)
    return buffer
```

**Parameters:**
*   **Texture Resolution:** A $512 \times 512$ texture can hold a fully packed octree 5 levels deep (32,768 nodes) with 8 objects each, or a 4-level octree with 64 objects each [S1, unofficial].
*   **Flags Bits:** 8 bits in the `w` component for child occupancy [S1, unofficial].

**Edge Cases:**
*   **Magic Value Collision:** The special vector for object lists must not collide with valid node or entity data [G]. The source suggests `w + z` as a magic check, but does not specify the exact value [S1, unofficial].

## Subtopics

### Branch-On-Need Octree
A variant introduced by Wilhelms et al. [S2, unofficial] for non-power-of-two volumes. Unlike a full octree that pads to the next power-of-two cube, it only stores nodes inside the original volume bounds [S2, unofficial]. Internal nodes store min/max values of their sub-tree [S2, unofficial]. Construction builds the octree for the next power-of-two cube that fits the data set, but only stores nodes/values inside the original volume bounds [S2, unofficial]. The number of nodes per level is calculated from the side-length using binary locational codes of the maximal position (e.g., for a $5 \times 5 \times 4$ volume in an $8 \times 8 \times 8$ grid, Level 2 has $(1+1)\times(1+1)\times(0+1)=4$ nodes, Level 3 has $(3+1)\times(3+1)\times(1+1)=32$ nodes, and Level 4 has $(4+1)\times(4+1)\times(3+1)=100$ leaf nodes) [S2, unofficial]. Each node stores a 3-bit code for child branching and a pointer to the first child [S2, unofficial].

## Operating characteristics
Not given in the sources [S1, S2, unofficial].

## Background
The method was proposed in a Stack Overflow discussion by Kevin Hsu in 2011 as a compact storage format for sparse octrees in HLSL [S1, unofficial]. It is not a peer-reviewed algorithm but a practical engineering solution for GPU-based rendering [S1, unofficial].

## Sources
[S1] Efficient storage for a sparse octree?, https://stackoverflow.com/questions/6085209/efficient-storage-for-a-sparse-octree, fetched 2026-10-26 (unofficial)
[S2] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
