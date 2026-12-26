# Greedy Mesh Generation with LOD

Also called: LOD Mesh Regeneration, Voxel Greedy Meshing

## Overview
Greedy Mesh Generation with LOD converts voxel data into an optimized triangle mesh using greedy meshing, supporting multiple levels of detail (LOD) for performance tuning [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Voxel chunk data, an interner for vertex deduplication, a world-space translation offset (`Vec3`), and a level of detail specifier (`Lod`) [S1, unofficial].
*   Output: A `Mesh` asset containing position and normal attributes, and 32-bit unsigned integer indices, ready for rendering [S1, unofficial].

**Data Structures:**
*   `MeshData`: A temporary structure holding `Vec3` vertices, `Vec3` normals, and `Vec<u32>` indices [S1, unofficial].

**Steps:**
1. Initialize an empty `MeshData` instance with default values [S1, unofficial].
2. Call the chunk's greedy mesh generation function, passing the interner, the `MeshData` instance, the offset, and the LOD level to populate vertices, normals, and indices by merging voxels into boxes based on the specified LOD [S1, unofficial].
3. Create a new `Mesh` object with `PrimitiveTopology::TriangleList` and default render asset usages [S1, unofficial].
4. Insert the generated indices into the mesh as `Indices::U32` [S1, unofficial].
5. Insert the vertices as the `Mesh::ATTRIBUTE_POSITION` attribute [S1, unofficial].
6. Insert the normals as the `Mesh::ATTRIBUTE_NORMAL` attribute [S1, unofficial].
7. Add the constructed mesh to the engine's asset collection [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_greedy_mesh_with_lod(chunk, interner, offset, lod, mesh_assets):
    # Step 1: Initialize MeshData
    mesh_data = {
        'vertices': [],
        'normals': [],
        'indices': []
    }
    
    # Step 2: Populate mesh data via greedy meshing with LOD
    # The interner handles vertex deduplication.
    # offset applies world-space translation.
    # lod controls resolution and simplification.
    # Implementation of the greedy meshing algorithm is not given in the sources.
    chunk.generate_greedy_mesh_arrays(interner, mesh_data, offset, lod)
    
    # Step 3: Create Mesh object
    mesh = {
        'topology': 'TRIANGLE_LIST',
        'usages': 'DEFAULT',
        'attributes': {},
        'indices': None
    }
    
    # Step 4: Insert indices
    mesh['indices'] = mesh_data['indices']
    
    # Step 5: Insert position attribute
    mesh['attributes']['POSITION'] = mesh_data['vertices']
    
    # Step 6: Insert normal attribute
    mesh['attributes']['NORMAL'] = mesh_data['normals']
    
    # Step 7: Add to asset collection
    mesh_id = mesh_assets.add(mesh)
    
    return mesh_id
```

**Parameters:**
*   `offset` (`Vec3`): World-space translation applied during mesh generation [S1, unofficial].
*   `lod` (`Lod`): Level of detail controlling voxel resolution and mesh simplification [S1, unofficial].

**Edge Cases and Pitfalls:**
Precision issues, degenerate input handling, and LOD transition artifacts are not given in the sources.

## Subtopics

### Sprite Stack to Mesh
A host tool that converts a sprite stack (PNG slices) into a `.bmm` model file using greedy meshing to merge voxels into boxes [S2, unofficial]. It parses opaque pixels of each slice as voxels, treating alpha 0 or black as transparent, and identifies same-colour rectangles within a slice [S2, unofficial]. It joins equal rectangles on neighbouring slices into taller boxes [S2, unofficial]. Boxes use the `bm-forge bm_core` format, which consists of 8 vertices and 12 triangles per box, and are written using `export_bmm` [S2, unofficial]. The model faces the -z direction and stands on y=0 [S2, unofficial]. Slice spacing is determined by the `--step` argument [S2, unofficial]. `--dir h` specifies a horizontal stack layout, while `--dir v` specifies a vertical sheet layout, which is required because `stackv` is not in `bm-core` [S2, unofficial]. Default limits are 4096 vertices and 16384 triangles, allowing up to 512 boxes, while `--kernel-limits` increases the box limit to 8191 [S2, unofficial]. If the stack exceeds the box limit, the tool exits with code 1 and prints the voxel count, box count, and the limit [S2, unofficial]. It is used in the `bm` project, specifically in `tools/stack2mesh.py` [S2, unofficial].

### PolyVox Library Mesh Generation
A C++ library technique for generating voxel meshes efficiently, including built-in methods for triangle count reduction and ambient occlusion generation [S3, unofficial].

### [Crack Filling: Vertex Move](23898-crack-filling-vertex-move.md)
Resolves geometric discontinuities at boundaries between adjacent terrain meshes of different levels of detail (LOD) during surface extraction. It resolves the gap by moving vertices in the higher-detail mesh to the adjacent edge in the lower-detail mesh, then connecting the two meshes with a zero-area triangle. Unlike [Crack Filling: Exact Triangle](23902-crack-filling-exact-triangle.md), which preserves the original geometry of both LODs but introduces severe shading discontinuities due to horizontal triangle normals, this method merges boundaries by altering vertex positions, though it introduces normal vector mismatches.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Optimizes triangle mesh generation using greedy meshing and supports multiple LOD levels for performance tuning [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method is implemented in a Bevy-based engine to generate meshes from voxel chunks [S1, unofficial]. PolyVox provides efficient C++ implementations for triangle count reduction and ambient occlusion generation [S3, unofficial]. The integration of LOD into the mesh generation process allows for scalable rendering of large voxel environments [S1, unofficial].

## Sources
[S1] WildPixelGames/voxelis, https://github.com/WildPixelGames/voxelis, fetched 2026-10-26 (unofficial)
[S2] Stack to mesh: sprite stack to .bmm model (host tool), https://github.com/f-accomando/bm/pull/97, fetched 2026-10-26 (unofficial)
[S3] OpenGL voxel engine slow, https://stackoverflow.com/questions/4563693/opengl-voxel-engine-slow, fetched 2026-10-26 (unofficial)
