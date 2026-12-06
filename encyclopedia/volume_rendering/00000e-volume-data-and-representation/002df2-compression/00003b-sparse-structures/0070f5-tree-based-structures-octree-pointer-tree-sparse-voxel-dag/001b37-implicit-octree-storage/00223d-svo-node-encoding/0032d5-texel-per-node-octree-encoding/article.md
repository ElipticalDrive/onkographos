# Texel-per-Node Octree Encoding

Also called: Texel-based SVO, Texture-based Octree Node Encoding

## Overview
Texel-per-Node Octree Encoding is a memory-compression technique for Sparse Voxel Octrees (SVO) that maps each octree node to a single texture texel, maximizing tree depth within fixed GPU texture size limits [S1, unofficial]. It differs from sibling methods like [Adaptive Octree Encoding](9453-adaptive-octree-encoding.md) by using a fixed 32-bit layout per node rather than variable-length bit-packing, prioritizing simple GPU texture sampling over bit-exact compactness [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A Sparse Voxel Octree structure.
- Output: A 2D texture (e.g., $4096 \times 4096$) where each texel represents one octree node.

**Data Structures:**
Each texel is a 32-bit value (e.g., `RGBA8`) with the following field layout:
- **Alpha Channel (`.a`)**: Node type indicator.
  - `0`: Empty node (no children).
  - `1`: Leaf node (contains data).
  - `2`: Internal node (has children).
  - *Note: The specific integer values for `.a` are implementation-dependent; the key is that it distinguishes the three states.*
- **Red Channel (`.r`)**: Offset to the first child.
  - Valid only if `.a` indicates an internal node.
  - Stores the index (or byte offset) of the first child node in the texture array.
- **Green/Blue Channels (`.g`, `.b`)**: Unused or reserved for future extensions.

**Numbered Steps:**
1. **Assume Root**: Start with a root node representing a unit cube.
2. **Traverse and Encode**: For each node in the octree:
   - Determine if the node is empty, leaf, or internal.
   - Set the Alpha channel (`.a`) accordingly.
   - If the node is internal, calculate the index of its first child in the linearized texture storage and store it in the Red channel (`.r`).
   - If the node is a leaf, the Red channel is unused.
   - If the node is empty, the Red channel is unused.
3. **Ordering**: Store child nodes in a specific, consistent order (e.g., Morton order or standard octree child order 0-7) to allow deterministic traversal.
4. **Bounding Boxes**: Take advantage of implied bounding boxes to skip storing explicit coordinate data for nodes, relying on the tree structure and root size.
5. **Texture Upload**: Upload the resulting array of 32-bit values to a 2D texture.

**Formulas:**
- Node Index to Texture Coordinate:
  $$ u = \text{node\_index} \pmod{W} $$
  $$ v = \lfloor \text{node\_index} / W \rfloor $$
  Where $W$ is the texture width (e.g., 4096).

**Parameters:**
- Max Texture Size: $4096 \times 4096$ (4K) for DirectX 9 compatibility [S1, unofficial].
- Bits per Node: 32 bits (1 texel).

**Edge Cases and Pitfalls:**
- **Precision**: Integer offsets must fit within the 8-bit Red channel if using `RGBA8`. If offsets exceed 255, a different format (e.g., `RGBA32F` or multiple texels) is required. The source implies a single texel per node, so this method is limited to shallow trees or requires a different offset encoding if deeper trees are needed [S1, unofficial].
- **Boundary Conditions**: The texture size limits the maximum number of nodes. A $4096 \times 4096$ texture holds $16,777,216$ nodes.
- **Empty Nodes**: Empty nodes still consume a texel, which can be inefficient for very sparse data compared to pointer-based structures.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_octree_to_texture(nodes, texture_width=4096):
    """
    Encodes an octree into a 2D texture.
    nodes: List of node objects, ordered by their index in the texture.
    Each node has: type (EMPTY, LEAF, INTERNAL), children (list of indices), data (for leaf).
    """
    texture_size = texture_width * texture_width
    texture_data = [0] * texture_size
    
    for index, node in enumerate(nodes):
        if index >= texture_size:
            raise ValueError("Tree too deep for texture size")
        
        # Calculate UV coordinates
        u = index % texture_width
        v = index // texture_width
        
        # Initialize texel components
        r = 0
        g = 0
        b = 0
        a = 0
        
        if node.type == "EMPTY":
            a = 0
        elif node.type == "LEAF":
            a = 1
            # Leaf data could be stored in g, b, or a separate texture
            # For this encoding, we assume leaf data is handled separately or not in this texel
        elif node.type == "INTERNAL":
            a = 2
            if node.children:
                # Store offset to first child
                first_child_index = node.children[0]
                # Clamp to 8-bit if necessary, or use a different format
                r = min(first_child_index, 255) 
            else:
                r = 0
        
        # Pack into 32-bit integer (RGBA8)
        texel = (a << 24) | (r << 16) | (g << 8) | b
        texture_data[index] = texel
        
    return texture_data
```

## Subtopics

### [Nested Tileboard](24155-nested-tileboard.md)
Nested Tileboard is a data structure that represents a multi-resolution octree as a rectangular texture region, enabling GPU-based volume data reconstruction and rendering without intermediate CPU transfer. It solves the problem of efficiently storing and accessing compressed, multi-resolution volume data on the GPU by mapping the hierarchical octree structure into a 2D rectangular region using a specific flattening algorithm. It differs from standard octree encodings by explicitly optimizing for GPU texture memory constraints and seamless integration with direct volume rendering pipelines, avoiding the need for complex CPU-side reconstruction logic.

### Texture-Based Octree Rendering
Texture-Based Octree Rendering is a method where an octree is built around bricks of a certain size; cuts of the octree are reconstructed into textures and sent to the GPU for volume rendering [S2, unofficial]. The octree lookup process was a bottleneck, resulting in sub-interactive frame rates for medium-sized (256^3) volumes [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Encoding is $O(N)$ where $N$ is the number of nodes. Decoding/rendering is $O(1)$ per node access via texture sampling, but traversal depth is limited by texture size.
- **Memory Complexity**: $32$ bits per node. Total memory = $N \times 4$ bytes.
- **Performance**: Limited by GPU texture size (e.g., 4K x 4K). Deep trees may exceed texture capacity [S1, unofficial].
- **Strengths**: Simple GPU implementation, no complex pointer chasing, fits in standard 2D textures.
- **Limitations**: Fixed node size, limited depth due to texture dimensions, inefficient for very sparse data (empty nodes take space).

## Background
The technique was discussed in the context of efficient storage for sparse octrees on GPUs, specifically for DirectX 9 environments [S1, unofficial]. It builds on the concept of Sparse Voxel Octrees (SVO) and aims to optimize memory usage for GPU rendering.

## Sources
[S1] Efficient storage for a sparse octree?, https://stackoverflow.com/questions/6085209/efficient-storage-for-a-sparse-octree, fetched 2026-10-26 (unofficial)
[S2] PDF A Survey of Octree Volume Rendering Methods, https://www.sci.utah.edu/~knolla/octsurvey.pdf, fetched 2026-10-29 (unofficial)
