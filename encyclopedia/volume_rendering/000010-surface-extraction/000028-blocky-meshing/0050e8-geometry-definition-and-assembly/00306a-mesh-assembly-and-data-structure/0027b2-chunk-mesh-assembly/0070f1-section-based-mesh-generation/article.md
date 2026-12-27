# Section-based Mesh Generation

Also called: Sectioned Chunk Meshing, Partial Section Rebuild

## Overview
Section-based mesh generation is a chunk-level surface extraction strategy that partitions a tall voxel chunk into horizontal slabs (sections) to enable efficient, localized geometry updates when voxels change [S1, unofficial]. Unlike methods that rebuild the entire chunk mesh on every edit, this approach identifies the specific section containing the modified voxel and regenerates only that section's mesh, plus any adjacent sections if the edit occurs on a section boundary [S1, unofficial]. It solves the performance bottleneck of global remeshing in dynamic voxel worlds by limiting computational cost to the immediate vicinity of the change [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A chunk data structure containing a 3D array of voxel types (`BlockType`), the chunk's spatial coordinates, and the section dimensions (`sectionSide`, `sectionCount`).
*   **Output:** Updated mesh data (vertices, indices, normals, UVs, colors) for the affected section(s), uploaded to the rendering component.

**Data Structures:**
*   **Voxel Array:** A flattened 1D array representing the 3D volume. For a chunk with `sectionSide` width/depth and `sectionCount` height sections, the total height is `sectionSide * sectionCount`. The array includes a padding layer (extra row/column) to handle inter-chunk boundary checks [S1, unofficial].
    *   Layout: `blocks[section * sideSize^2 + j * sideSize + k]` where `sideSize = sectionSide + 1` [S1, unofficial].
    *   Indices `i` (vertical), `j` (depth), `k` (width) map to array positions via `GetPositionInTArray(i, j, k, sectionSide)` [S1, unofficial].
*   **MeshData:** A structure containing `vertices`, `Triangles` (indices), `normals`, `UV0`, `vertexColors`, and `tangents` [S1, unofficial].

**Parameters:**
*   `sectionSide`: Width and depth of a section in voxels. Typical value: 16 [S1, unofficial].
*   `sectionCount`: Number of vertical sections in a chunk. Calculated as `total_height / sectionSide`. For a 256-unit tall chunk with `sectionSide=16`, `sectionCount` is 16 [S1, unofficial].
*   `CHUNK_SIZE`: The width/depth of the entire chunk in voxels (often equal to `sectionSide` if sections are square, but distinct in logic) [S3, unofficial].

**Algorithm Steps:**
1.  **Identify Edit Location:** Determine the voxel coordinates `(i, j, k)` of the added or removed voxel [S1, unofficial].
2.  **Calculate Section Index:** Compute the section ID containing the voxel:
    $$ section = \lfloor i / \text{sectionSide} \rfloor $$
    [S1, unofficial]
3.  **Check Boundary Conditions:** Determine if the voxel lies on a vertical boundary between sections:
    $$ \text{is\_boundary} = (i \pmod{\text{sectionSide}} == 0) \lor ((i + 1) \pmod{\text{sectionSide}} == 0) $$
    [S1, unofficial]
4.  **Determine Sections to Rebuild:**
    *   Always rebuild the identified `section` [S1, unofficial].
    *   If `is_boundary` is true, also rebuild the adjacent section:
        *   If at the bottom of the section (`i % sectionSide == 0`), rebuild `section - 1` [S1, unofficial].
        *   If at the top of the section (`(i + 1) % sectionSide == 0`), rebuild `section + 1` [S1, unofficial].
5.  **Handle Inter-Chunk Boundaries (Optional/Contextual):**
    *   If the edit is on a chunk boundary (e.g., `j==0` or `k==0` in some implementations), notify adjacent chunks to update their edge voxels [S1, unofficial].
    *   Alternatively, for specific implementations, check local coordinates `(lx, ly, lz)` relative to the chunk. If `lx == 0`, rebuild chunk `(wx-1, wy, wz)`; if `lx == CHUNK_SIZE-1`, rebuild `(wx+1, wy, wz)`, etc. [S3, unofficial].
6.  **Clear Existing Data:** For each section to be rebuilt, clear the existing mesh section data in the rendering component (e.g., `ClearMeshSection`) [S1, unofficial].
7.  **Generate Mesh Data:** For each affected section, call the mesh generation routine (e.g., `GetMeshData`) which iterates through the voxels in that section (and potentially boundary padding) to extract visible faces [S1, unofficial].
    *   Iterate `i` from `sectionID * sectionSide` to `(sectionID + 1) * sectionSide` [S1, unofficial].
    *   Iterate `j` and `k` from `0` to `sectionSide` (inclusive) to cover the full section including boundary padding [S1, unofficial].
    *   For each voxel, check neighbors. If a neighbor is air, emit the face [S1, unofficial].
8.  **Upload Mesh:** Upload the generated vertices, indices, normals, UVs, and colors to the procedural mesh component (e.g., `CreateMeshSection_LinearColor`) [S1, unofficial].
9.  **Reapply Edits:** In persistent sessions, reapply any sparse session edit overlays after regeneration to ensure consistency [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rebuild_section(chunk, voxel_i, voxel_j, voxel_k, section_side):
    """
    Rebuilds mesh for the section containing the voxel and adjacent sections if on boundary.
    chunk: Object containing mBlocks, mSectionSide, mSectionCount, mesh component
    voxel_i, voxel_j, voxel_k: Coordinates of the changed voxel
    section_side: Width/depth of a section
    """
    # 1. Calculate section index
    section = voxel_i // section_side
    
    # 2. Determine sections to rebuild
    sections_to_rebuild = [section]
    
    # 3. Check if on vertical boundary
    is_bottom_boundary = (voxel_i % section_side == 0)
    is_top_boundary = ((voxel_i + 1) % section_side == 0)
    
    if is_bottom_boundary and section > 0:
        sections_to_rebuild.append(section - 1)
    if is_top_boundary and section < chunk.mSectionCount - 1:
        sections_to_rebuild.append(section + 1)
        
    # 4. Process each affected section
    for sec in sections_to_rebuild:
        # Clear existing mesh data for this section
        chunk.mesh.ClearMeshSection(sec)
        
        # Generate new mesh data
        mesh_data = get_mesh_data_for_section(
            chunk.mBlocks, 
            sec, 
            chunk.mSectionCount, 
            chunk.mSectionSide
        )
        
        # Upload to rendering component
        chunk.mesh.CreateMeshSection_LinearColor(
            sec, 
            mesh_data.vertices, 
            mesh_data.Triangles, 
            mesh_data.normals, 
            mesh_data.UV0, 
            mesh_data.vertex_colors, 
            mesh_data.tangents, 
            True
        )
        
        # Free temporary memory
        del mesh_data

def get_mesh_data_for_section(blocks, section_id, section_count, section_side):
    """
    Generates mesh data for a specific section.
    """
    result = MeshData()
    initial_i = section_id * section_side
    last_i = (section_id + 1) * section_side
    
    # Iterate through the section's vertical range
    for i in range(initial_i, last_i):
        # Iterate through j and k, including padding (0 to section_side inclusive)
        for j in range(0, section_side + 1):
            for k in range(0, section_side + 1):
                # Get block type
                block_type = blocks[get_position_in_tarray(i, j, k, section_side)]
                
                if block_type == BlockType.AIR:
                    continue
                
                # Check all 6 directions
                for direction in MeshData.Direction.SIZE:
                    if check_if_neighbor_is_air(direction, blocks, i, j, k, section_count, section_side):
                        add_voxel_face(direction, block_type, result, i, j, k)
                        
    return result

def check_if_neighbor_is_air(direction, blocks, i, j, k, section_count, section_side):
    """
    Checks if the neighbor in the given direction is air.
    Handles boundary checks for padding.
    """
    offset = MeshData.NORMALS[direction]
    new_i = i + offset.Z
    new_j = j + offset.Y
    new_k = k + offset.X
    
    # Check bounds within the padded array
    # Note: Array dimensions are (sectionSide * sectionCount + 1) x (sectionSide + 1) x (sectionSide + 1)
    max_i = section_side * section_count + 1
    max_j = section_side + 1
    max_k = section_side + 1
    
    if new_i < 0 or new_i >= max_i:
        return False
    if new_j < 0 or new_j >= max_j:
        return False
    if new_k < 0 or new_k >= max_k:
        return False
        
    # Ignore checks between blocks at the very edge (not owned by this chunk)
    if j == section_side and new_j == section_side:
        return False
    if k == section_side and new_k == section_side:
        return False
        
    neighbor_block = blocks[get_position_in_tarray(new_i, new_j, new_k, section_side)]
    return neighbor_block == BlockType.AIR
```

## Subtopics

### [Adjacency-Based Mesh Rebuilding](4817-adjacency-based-mesh-rebuilding.md)
An incremental strategy that regenerates geometry only for chunks sharing a face with a modified voxel. It differs from section-based generation by operating at the chunk level rather than the section level, triggering rebuilds for entire neighboring chunks when a boundary voxel changes. Choose this when chunk-level granularity is preferred or when section boundaries do not align with chunk boundaries.

## Operating characteristics
*   **Time Complexity:** $O(A)$ where $A$ is the number of voxels in the affected sections (typically $2 \times \text{sectionSide}^2 \times \text{sectionSide}$ for a boundary case). This is significantly faster than $O(V)$ where $V$ is the total volume of the chunk.
*   **Memory Complexity:** $O(S)$ for the temporary mesh data of the affected sections, where $S$ is the section size.
*   **Performance:** Allows for real-time voxel editing (placing/removing blocks) without frame drops associated with full chunk regeneration [S1, unofficial].
*   **Strengths:** High responsiveness for dynamic worlds; minimal GPU/CPU overhead for local edits.
*   **Limitations:** Requires careful handling of boundary conditions to avoid visual artifacts at section seams. If the mesh builder does not handle internal faces correctly, chunks sharing only an edge or corner may show inconsistencies, though face-sharing is usually sufficient for visibility [S3, unofficial].
*   **When to use:** Dynamic voxel environments where frequent local modifications occur.
*   **When not to use:** Static worlds or worlds where edits are rare and global optimization (like greedy meshing) is more important than edit latency.

## Background
Section-based mesh generation originated in early voxel game implementations, notably in Unreal Engine-based Minecraft clones, where it was used to manage the rendering of tall chunks (e.g., 16x16x256) by splitting them into manageable 16x16x16 sections [S1, unofficial]. This approach was adopted to facilitate efficient partial rebuilds when voxels changed, addressing the performance limitations of rebuilding entire chunks. It is a foundational technique in chunk-based voxel rendering, often combined with neighbor-based face culling and async chunk streaming [S1, unofficial].

## Sources
[S1] Manolo94/UE5MinecraftClone, https://github.com/Manolo94/UE5MinecraftClone, fetched 2026-10-26 (unofficial)
[S2] Phase 9: Voxel Surface Exploration, https://github.com/LundstedtAdam/SolarSystem/pull/4, fetched 2026-10-28 (unofficial)
[S3] GitHub - Shubhayu15/PYVOXEL-Procedural-World: A Python-based procedural ..., https://github.com/Shubhayu15/PYVOXEL-Procedural-World, fetched 2026-10-29 (unofficial)
