# Texel-per-Node Octree Encoding

Also called: Texel-based SVO, Texture-based Octree Node Encoding

## Overview
Texel-per-Node Octree Encoding is a memory-compression technique for Sparse Voxel Octrees that maps each octree node to a single texture texel to maximize tree depth within fixed GPU texture size limits [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A Sparse Voxel Octree structure.
- Output: A 2D texture where each texel represents one octree node [S1, unofficial].

**Data Structures:**
Each texel stores node state and child pointers. The alpha channel (`.a`) indicates if a node is inner, leaf, or empty [S1, unofficial]. For inner nodes, the red channel (`.r`) stores an offset to the first child [S1, unofficial]. The green and blue channels are not specified for this encoding [S1, unofficial].

**Numbered Steps:**
1. Assume a root node that is a unit cube [S1, unofficial].
2. Use the alpha channel (`.a`) to indicate if a node is inner, leaf, or empty [S1, unofficial].
3. For inner nodes, store an offset to the first child in the red channel (`.r`) [S1, unofficial].
4. Keep child nodes in a specific order [S1, unofficial].
5. Take advantage of implied bounding boxes [S1, unofficial].

**Formulas:**
- Node Index to Texture Coordinate:
  $$ u = \text{node\_index} \pmod{W} $$
  $$ v = \lfloor \text{node\_index} / W \rfloor $$
  Where $W$ is the texture width [G].

**Parameters:**
- Max Texture Size: 4K by 4K 2D texture in DX9 [S1, unofficial].

**Edge Cases and Pitfalls:**
- The texture size limits the maximum number of nodes and thus the maximum tree depth [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_octree_to_texture(nodes, texture_width=4096):
    """
    Encodes an octree into a 2D texture.
    nodes: List of node objects ordered by their linear index.
    Each node has: type (EMPTY, LEAF, INTERNAL), children (list of indices).
    """
    texture_size = texture_width * texture_width
    texture_data = [0] * texture_size

    for index, node in enumerate(nodes):
        if index >= texture_size:
            raise ValueError("Tree exceeds texture capacity")

        # Initialize texel components
        r = 0
        g = 0
        b = 0
        a = 0

        if node.type == "EMPTY":
            a = 0  # [G] Implementation-specific value for empty state
        elif node.type == "LEAF":
            a = 1  # [G] Implementation-specific value for leaf state
        elif node.type == "INTERNAL":
            a = 2  # [G] Implementation-specific value for internal state
            if node.children:
                # Store offset to first child in red channel
                # [S1, unofficial] Exact offset calculation depends on linearization scheme
                r = node.children[0]

        # Pack into 32-bit integer (RGBA8)
        # [G] Channel bit-depth and packing order are implementation-specific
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
Not given in the sources.

## Background
The technique was discussed in the context of efficient storage for sparse octrees on GPUs, specifically for DirectX 9 environments [S1, unofficial].

## Sources
[S1] Efficient storage for a sparse octree?, https://stackoverflow.com/questions/6085209/efficient-storage-for-a-sparse-octree, fetched 2026-10-26 (unofficial)
[S2] PDF A Survey of Octree Volume Rendering Methods, https://www.sci.utah.edu/~knolla/octsurvey.pdf, fetched 2026-10-29 (unofficial)
