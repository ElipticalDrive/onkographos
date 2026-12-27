# Octree Traversal for Surface Extraction

Also called: GenerateVertexIndices, TraverseOctree, Vertex Generation from Octree, Voxel Export to Mesh

## Overview
This method extracts a triangular mesh from a boolean voxel occupancy grid by recursively traversing an octree structure and generating geometry for leaf nodes [S1, S2, S3, unofficial]. It differs from interpolation-based methods like Marching Cubes by outputting axis-aligned cube meshes directly from octree leaves, resulting in simpler but blocky geometry unless voxel resolution is high [S2, unofficial]. It builds on [Boolean Voxel Meshing](971-boolean-voxel-meshing.md) by handling hierarchical data structures rather than flat grids [G].

## How it works
**Inputs:** An octree root node, a target depth (optional, for pseudo-leaf handling), and output containers for vertices and faces [S3, unofficial].
**Outputs:** A vertex buffer containing `MeshVertex` structures and a face list defining triangles [S1, S3, unofficial].

**Data Structures:**
*   `OctreeNode`: Contains `type` (Leaf, Empty_Leaf, Internal) [S2, unofficial], `children` (array of 8 pointers, `m_pkChildren`) [S2, unofficial], `position` (world coordinates) [S3, unofficial], `halfSize` (extent) [S3, unofficial], `isActive` (boolean) [S3, unofficial], `drawInfo` (pointer to geometry data with `position`, `averageNormal`, `index`) [S1, unofficial], and `m_fDistanceToSurface` (float, used for empty leaf culling) [S2, unofficial].
*   `MeshVertex`: Contains `position` (vec3), `normal` (vec3), and `index` (int) [S1, unofficial].
*   `Face`: Defined by 3 vertex indices [S3, unofficial].

**Algorithm Steps:**
1.  **Entry:** Call `TraverseOctree` on the root node with empty vertex and face lists [S2, unofficial].
2.  **Recursion Check:** If the current node is `Internal`, iterate through all 8 children and recursively call `TraverseOctree` on each, optionally stopping at a `target_depth` to treat deeper nodes as pseudo-leaves [S1, S2, S3, unofficial].
3.  **Leaf Processing:** If the node is a `Leaf` or `Pseudo-Leaf` (internal node at target depth), determine if it should be exported [S1, S3, unofficial].
    *   **Active Check:** If `node->isActive` is true, export [S3, unofficial].
    *   **Empty Leaf Check:** If the node is an `Empty_Leaf`, check `m_fDistanceToSurface`. If `< 0.0f`, the node lies on the interior side of a surface boundary and must be exported [S2, unofficial].
    *   **Depth Check:** If `depth >= target_depth` and the node is active, export [S3, unofficial].
4.  **Vertex Generation:** For each exported node:
    *   Define 8 cube vertices relative to `node.position` and `node.halfSize` [S3, unofficial]. Let $v_0$ to $v_7$ be the corners.
    *   Create a `MeshVertex` for the node's representative point using `drawInfo->position` and `drawInfo->averageNormal` [S1, unofficial]. Store the buffer index in `drawInfo->index` [S1, unofficial].
5.  **Face Generation:** Define 12 triangular faces (2 per side of the cube) using indices relative to the base vertex index [S3, unofficial].
6.  **Append:** Add generated vertices and faces to the output buffers [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_octree(node, vertices, faces, current_depth, target_depth):
    """
    Recursively traverse the octree and generate mesh geometry.
    Returns the populated vertices and faces lists.
    """
    # Base case: Internal node
    if node.type == "Internal":
        if current_depth < target_depth:
            for i in range(8):
                if node.children[i] is not None:
                    traverse_octree(node.children[i], vertices, faces, current_depth + 1, target_depth)
        else:
            process_leaf(node, vertices, faces)
        return vertices, faces

    # Leaf or Empty_Leaf processing
    if node.type in ("Leaf", "Empty_Leaf"):
        should_export = False
        
        if node.isActive:
            should_export = True
        elif node.type == "Empty_Leaf" and node.m_fDistanceToSurface < 0.0:
            should_export = True
        elif current_depth >= target_depth:
            should_export = True
            
        if should_export:
            process_leaf(node, vertices, faces)
            
    return vertices, faces

def process_leaf(node, vertices, faces):
    """
    Generate vertex and face data for a single leaf node.
    """
    pos = node.position
    half = node.halfSize
    
    # Define 8 cube vertices relative to node position and halfSize
    # v0: (-1,-1,-1), v1: (1,-1,-1), v2: (-1,1,-1), v3: (1,1,-1)
    # v4: (-1,-1,1), v5: (1,-1,1), v6: (-1,1,1), v7: (1,1,1)
    offsets = [
        [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1]
    ]
    
    base_idx = len(vertices)
    
    for i in range(8):
        offset = offsets[i]
        v_pos = [pos[0] + offset[0] * half, pos[1] + offset[1] * half, pos[2] + offset[2] * half]
        
        # Get normal from drawInfo if available, else use default [G]
        v_normal = node.drawInfo.averageNormal if node.drawInfo and node.drawInfo.averageNormal else [0.0, 0.0, 1.0]
            
        vertex = {"position": v_pos, "normal": v_normal, "index": base_idx + i}
        vertices.append(vertex)
        
        # Store index in drawInfo as per source [S1, unofficial]
        if node.drawInfo:
            node.drawInfo.index = base_idx + i
            
    # Define 12 triangular faces (2 per side) with correct CCW winding
    face_indices = [
        [0, 1, 3, 0, 3, 2], # Bottom (-Y)
        [4, 5, 7, 4, 7, 6], # Top (+Y)
        [0, 2, 6, 0, 6, 4], # Left (-X)
        [1, 3, 7, 1, 7, 5], # Right (+X)
        [0, 4, 5, 0, 5, 1], # Back (-Z)
        [2, 6, 7, 2, 7, 3]  # Front (+Z)
    ]
    
    for face in face_indices:
        tri = [base_idx + idx for idx in face]
        faces.append(tri)
```

**Parameters:**
*   `target_depth`: The depth at which the octree is considered a leaf. If the octree is deeper, internal nodes at this depth are treated as leaves [S3, unofficial].
*   `threshold`: Used in simplification, not directly in traversal. Not given in the sources for traversal.

**Edge Cases and Pitfalls:**
Not given in the sources.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of leaf nodes in the octree. Each leaf is visited once [G].
*   **Memory Complexity:** $O(V + F)$ where $V$ is the number of vertices and $F$ is the number of faces generated [G].
*   **Performance:** Fast for sparse data due to octree pruning. Slower than flat grid methods for dense data due to recursion overhead [G].
*   **Strengths:** Handles hierarchical data efficiently; supports variable resolution if octree is adaptive [G].
*   **Limitations:** Produces blocky geometry; not suitable for smooth surfaces [S2, unofficial].
*   **When to use:** When working with octree-based voxel data and blocky aesthetic is acceptable or desired [G].
*   **When not to use:** When smooth surfaces are required (use Marching Cubes or Dual Contouring) [G].

## Background
It is used in tools that convert 3D models to voxel representations and then export them as meshes [S3, unofficial]. The specific traversal logic is found in open-source voxelizer projects [S2, unofficial].

## Sources
[S1] nickgildea/DualContouringSample, https://github.com/nickgildea/DualContouringSample, fetched 2026-10-26 (unofficial)
[S2] itsyouyi/Voxelizer, https://github.com/itsyouyi/Voxelizer, fetched 2026-10-27 (unofficial)
[S3] GitHub - saurlax/model_voxelizer: A 3D model voxelization tool that ..., https://github.com/saurlax/model_voxelizer, fetched 2026-10-30 (unofficial)
