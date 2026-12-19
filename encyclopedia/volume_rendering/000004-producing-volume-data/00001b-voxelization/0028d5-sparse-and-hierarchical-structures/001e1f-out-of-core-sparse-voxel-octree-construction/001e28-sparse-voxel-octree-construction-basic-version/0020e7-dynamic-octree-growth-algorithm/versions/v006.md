# Dynamic Octree Growth Algorithm

Also called: Jan Schultke's construction method, Octree Construction from Voxels, Octree expansion method, SVO Builder, Voxel to Octree Conversion

## Overview
The Dynamic Octree Growth Algorithm constructs a Sparse Voxel Octree (SVO) by dynamically increasing its depth and spatial extent as new voxels are processed, rather than pre-calculating the size from the input data [S1, unofficial]. It handles both positive and negative coordinates by centering the root at the boundary between -1 and 0, ensuring the tree grows to encompass all input data without pre-calculating the scene's bounding box [S1, unofficial]. It differs from static voxelization by dynamically expanding its depth and spatial extent as new voxels arrive, rather than requiring a fixed grid or pre-calculated bounding box [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A stream of voxel positions (coordinates) [S1, unofficial].
- Output: A Sparse Voxel Octree structure with dynamically grown depth [S1, unofficial].

**Data Structures:**
- **Node**: Represents a voxel or a parent of 8 children [S1, unofficial].
- **Octree**: Contains a root node and manages the current depth [S1, unofficial].
- **Child Indexing**: Child 0 (binary `000`) is the lowest position; Child 7 (binary `111`) is the highest position [S1, unofficial].

**Initialization:**
1. Initialize the Octree with a root node [S1, unofficial].
2. Define the coordinate system: The root node covers the range $[-1, 0)$ for each axis [S1, unofficial].
3. A voxel $v$ is contained in an octree of depth $d$ if $v$ is in the range $[-2^{d-1}, 2^{d-1})$ [S1, unofficial].

**Processing Steps:**
For each incoming voxel $v$:
1. **Check Containment**: Determine if voxel $v$ is contained within the current octree depth $d$ [S1, unofficial].
   - If yes, proceed to Insertion [S2, unofficial].
   - If no, trigger **Growth** [S1, unofficial].

2. **Growth Loop**: The algorithm expands the octree by creating a new layer of nodes above the root [S1, unofficial]. For each child index $i$ from 1 to 8 of the root node $r$:
   1. Create a new node $n'$.
   2. Move the existing child $n$ (at index $i$) to become the child at index $8-i+1$ of $n'$ [S1, unofficial].
   3. Make $n'$ the new child of root $r$ at index $i$ [S1, unofficial].
   4. Return the updated root [S1, unofficial].

   *Pseudocode for Growth (0-based indexing):*
   ```python
   class Node:
       def __init__(self):
           self.children = [None] * 8
           self.data = None

   def grow_octree(root):
       new_children = [None] * 8
       # Source uses 1-based indexing (1 to 8) with new index 8-i+1.
       # Converted to 0-based (0 to 7) where new index becomes 7-i.
       for i in range(8):
           old_child = root.children[i]
           new_node = Node()
           new_node.children[7 - i] = old_child
           new_children[i] = new_node
       root.children = new_children
       return root
   ```

3. **Bitstream Generation**: After growth ensures containment, generate a bitstream based on the normalized position of the voxel [S1, unofficial].
   - Normalize the voxel position so no component is negative [S1, unofficial].
   - Divide the bitstream into strips of 3 bits [S1, unofficial].
   - Each strip indicates which child to follow (0 to 7) [S1, unofficial].
   - The leftmost strip represents the root's child; the rightmost represents the leaf [S1, unofficial].

4. **Insertion and Refinement**: Traverse the octree using the bitstream to find the correct leaf node and insert the voxel data [S1, unofficial]. If the target leaf already contains a node, or if a node reaches 8 children, trigger Refinement [S2, unofficial].
   - Refinement iterates from the target depth down to 0 [S2, unofficial].
   - If a node has 8 children, it is compressed: if all children are empty, an empty node is pushed to the parent level; otherwise, the 8 children are grouped into a single node and pushed to the parent level [S2, unofficial].
   - The processed node's children are cleared [S2, unofficial].

**Parameters:**
- **Coordinate System**: Root covers $[-1, 0)$ per axis [S1, unofficial].
- **Containment Range**: Voxel $v$ is in octree depth $d$ if $v \in [-2^{d-1}, 2^{d-1})$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Negative Coordinates**: The algorithm specifically handles negative coordinates by centering the root at the boundary between -1 and 0 [S1, unofficial].
- **Precision**: Normalization of voxel positions is required to generate the correct bitstream [S1, unofficial].
- **Empty Nodes**: Refinement must correctly handle fully empty subtrees to maintain sparsity [S2, unofficial].

## Subtopics

### [Octree Insertion with Growth](2387-octree-insertion-with-growth.md)
Provides the specific recursive insertion logic and boundary checks required for incremental construction, differing from static voxelization by handling out-of-bounds coordinates on-the-fly.

### [Sparse Voxel Octree (Dynamic, Origin-Centered)](3622-sparse-voxel-octree-dynamic-origin-centered.md)
Enforces a strict origin-centered coordinate system and power-of-two voxel dimensions, growing depth only when necessary.

### [Regular-Adaptive Octree Construction](6560-regular-adaptive-octree-construction.md)
Enforces a fixed regular structure at shallow depths and uses explicit topological/curvature criteria for subdivision rather than simple occupancy checks.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Handles positive and negative coordinates without pre-calculating bounding boxes; dynamically adjusts to input data size [S1, unofficial].
- **Limitations**: Not given in the sources.

## Background
The algorithm was published by Jan Schultke [S1, unofficial]. It is based on the methodology published by Jan Schultke [Eis21] [S1, unofficial]. The approach was adopted for projects requiring efficient ray tracing and memory savings, as regular grids consume considerable memory and require intersection tests for every voxel [S1, unofficial].

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S2] GilesPenfold/MasterThesisSVO, https://github.com/GilesPenfold/MasterThesisSVO, fetched 2026-10-26 (unofficial)
