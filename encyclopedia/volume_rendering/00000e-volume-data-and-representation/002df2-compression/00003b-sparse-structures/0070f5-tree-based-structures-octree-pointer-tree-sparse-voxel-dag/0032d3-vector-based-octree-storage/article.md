# Vector-based Octree Storage
## Overview
Vector-based Octree Storage packs sparse octree nodes into standard floating-point vectors to reduce memory overhead compared to pointer-based structures [S1, unofficial]. Each node stores its spatial center and a flags field in a single vector, enabling efficient serialization into GPU textures or linear buffers [S1, unofficial].
## How it works
**Inputs:** A constructed octree where each node has a spatial center $(x, y, z)$ and a set of active children [S1, unofficial].
**Outputs:** A linear memory buffer of 32-bit vectors [S1, unofficial].

**Data Structures:**
Each octree node is represented by a single 4-component vector $V = (x, y, z, w)$ [S1, unofficial].
- $x, y, z$: The center coordinates of the node's sub-volume [S1, unofficial].
- $w$: A flags field containing metadata [S1, unofficial].

**Flags Field ($w$):**
1. **Child Occupancy:** 8 bits of $w$ denote which of the 8 possible octant children follow the current node in the linear buffer [S1, unofficial].
2. **Object List Marker:** A special condition in $w$ (e.g., $w + z = \text{magic}$) indicates that subsequent vectors represent a list of objects associated with this node [S1, unofficial].
3. **Object Storage:** Entities are stored as bounding boxes where $r, g, b$ correspond to dimensions and $w$ holds other data [S1, unofficial].

**Algorithm:**
1. **Build:** Construct the octree recursively [S1, unofficial].
2. **Pack:** Encode the occupancy mask into the 8 bits of the $w$ component [S1, unofficial].
3. **Serialize:** Perform a traversal of the tree [S1, unofficial].
4. **Append Objects:** If the node's vector satisfies the object list marker condition, immediately append the bounding box vectors for its objects to the buffer following the node vector [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def serialize_octree(root_node, buffer):
    """
    Serializes an octree into a linear buffer of 32-bit vectors.
    Assumes node objects have attributes: center (x,y,z), children (list of 8), objects (list), has_objects (bool), 
    and object items have attributes: dim_x, dim_y, dim_z, other_data. [G]
    """
    MAGIC_VALUE = 0xFFFFFFFF  # Example magic value for object list marker [G]
    
    def pack_node(node):
        # 8 bits for child occupancy mask
        child_mask = 0
        for i in range(8):
            if node.children[i] is not None:
                child_mask |= (1 << i)
        
        has_objects = len(node.objects) > 0
        x, y, z = node.center
        
        if has_objects:
            # Set w to satisfy magic condition: w + z = MAGIC_VALUE [S1, unofficial]
            w = MAGIC_VALUE - z
        else:
            # Store child mask in w [S1, unofficial]
            w = child_mask
            
        return (x, y, z, w), child_mask

    def traverse(node):
        if node is None:
            return

        (x, y, z, w), child_mask = pack_node(node)
        buffer.append((x, y, z, w))

        # If this node has an object list, append them immediately [S1, unofficial]
        if node.has_objects:
            for obj in node.objects:
                # Store object as bounding box: r,g,b = dims, w = other [S1, unofficial]
                buffer.append((obj.dim_x, obj.dim_y, obj.dim_z, obj.other_data))

        # Recurse into children in order matching the bit mask [S1, unofficial]
        for i in range(8):
            if (child_mask >> i) & 1:
                traverse(node.children[i])

    traverse(root_node)
```

**Parameters:**
- **Texture Resolution:** A $512 \times 512$ texture can hold a fully packed octree 5 levels deep (32,768 nodes) with 8 objects each, or a 4-level octree with 64 objects each [S1, unofficial].

**Edge Cases:**
- **Precision:** Using floating-point vectors for coordinates may introduce precision issues for very large or very small volumes [G]. In practice, coordinates are often normalized to $[0, 1]$ or scaled to fit the texture's precision [G].
- **Magic Value Collision:** The special vector indicating an object list must not collide with valid coordinate/flag combinations [G]. A reserved range or a separate flag bit is recommended [G].
## Subtopics

### Branch-On-Need Octree
A variant that stores only values located inside the original volume dataset, avoiding padding to the next power-of-two cube [S2, unofficial]. Internal nodes store the minimal and maximal values of their sub-tree [S2, unofficial]. For each node, it stores a three-bit code defining whether each of the eight children branches and a pointer to the first child [S2, unofficial]. It is chosen for non-power-of-two volumes to reduce node count compared to a full octree [S2, unofficial]. The number of nodes per level is calculated from the side-length using binary locational codes of the maximal position [S2, unofficial]. For a $5 \times 5 \times 4$ volume (fitting in $8 \times 8 \times 8$), the binary locational codes are 100, 100, and 011, yielding Level 2 nodes = $(1+1) \times (1+1) \times (0+1) = 4$, Level 3 nodes = $(3+1) \times (3+1) \times (1+1) = 32$, and Level 4 leaf nodes = $(4+1) \times (4+1) \times (3+1) = 100$ [S2, unofficial]. It was introduced by Wilhelms et al. for isosurface generation [S2, unofficial].

## Operating characteristics
- **Memory Efficiency:** High. Stores one 32-bit value per node, significantly less than pointer-based structures [S1, unofficial].
- **Complexity:** Construction is $O(N)$ where $N$ is the number of nodes. Serialization is $O(N)$ [G].
- **Performance:** Fast traversal on GPUs due to linear memory layout and texture-friendly packing [G].
- **Limitations:** Fixed vector size limits the amount of metadata per node [G].
## Background
The method was proposed in online discussions as a technique for efficient storage of sparse octrees in graphics applications, leveraging the ubiquity of `vec3`/`vec4` data types in GPU programming [S1, unofficial]. It is not associated with a single peer-reviewed paper but represents a practical engineering solution for GPU-based volume rendering and ray tracing [G].
## Sources
[S1] Efficient storage for a sparse octree?, https://stackoverflow.com/questions/6085209/efficient-storage-for-a-sparse-octree, fetched 2026-10-26 (unofficial)
[S2] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
