# Mesh Level of Detail
Also called: Mesh LOD

## Overview
Mesh Level of Detail is a secondary optimization system applied to individual mesh instances within a voxel-based instancing framework to reduce vertex count based on camera distance [S1]. It solves the performance bottleneck of rendering high-polygon geometry for distant objects by swapping to lower-resolution meshes, distinct from the primary volume or terrain LOD systems [S1]. It is specifically designed for use with `VoxelInstanceLibraryMultiMeshItem` to avoid the overhead of duplicating scene objects or managing visibility ranges manually [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of visible mesh instances managed by a multi-mesh library, camera position, and terrain LOD configuration [S1].
*   **Output:** A rendered frame where each instance displays a mesh from a predefined hierarchy based on its distance from the camera [S1].

**Data Structures:**
The method relies on the `VoxelInstanceLibraryMultiMeshItem` structure, which contains specific properties for mesh LOD:
*   `mesh`: The base mesh (LOD0) [S1].
*   `mesh_lod_1`: The mesh for the first LOD level [S1].
*   `mesh_lod_2`: The mesh for the second LOD level [S1].
*   `mesh_lod_3`: The mesh for the third LOD level [S1].
*   *Note:* If only `mesh` is set, no LOD is used [S1]. Fewer than four LODs can be simulated by assigning the same mesh to multiple properties [S1].

**Parameters:**
*   **LOD Switch Distances:** Defined as ratios $r_i$ (typically $0 \le r_i \le 1$) relative to the view distance of the corresponding terrain LOD level $i$ (defined by `lod_index`) [S1].
*   **Max Distance:** The distance threshold beyond which instances are hidden (not rendered), though still generated [S1].

**Steps:**
1.  **Instance Generation:** Generate instances procedurally or via editor tools. Instances are always generated regardless of distance [S1].
2.  **Distance Calculation:** Calculate the Euclidean distance $d$ from the camera to each instance's position.
3.  **Terrain LOD Selection:** Determine the active terrain LOD level $L_{\text{terrain}}$ based on the instance's `lod_index` [S1].
4.  **Mesh LOD Selection:**
    *   Retrieve the view distance $D_{\text{view}}$ for terrain level $L_{\text{terrain}}$ [S1].
    *   Calculate the switch thresholds: $T_i = r_i \times D_{\text{view}}$ for each mesh LOD level $i$ [S1].
    *   Compare instance distance $d$ against thresholds $T_i$ to select the appropriate mesh index $M_{\text{idx}}$ [S1].
    *   If $d > T_{\text{max}}$ (where $T_{\text{max}}$ is the threshold for the last LOD), mark the instance as hidden (not rendered) [S1].
5.  **Mesh Assignment:** Update the `MultiMesh.mesh` property for the instance to the selected mesh $M_{\text{idx}}$ [S1].
6.  **Culling:** If the instance distance $d$ exceeds the maximum distance of the last LOD level, mark the instance as hidden (not rendered) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_mesh_lod(instances, camera_pos, terrain_lod_view_distances, mesh_lod_ratios, mesh_lod_meshes):
    """
    instances: List of instance objects with .position, .lod_index, .mesh, and .visible attributes
    camera_pos: Vector3 position of the camera
    terrain_lod_view_distances: List of view distances for each terrain LOD level
    mesh_lod_ratios: List of ratios [r1, r2, r3] for LOD1, LOD2, LOD3
    mesh_lod_meshes: List of meshes [mesh_0, mesh_1, mesh_2, mesh_3]
    """
    for instance in instances:
        # 1. Calculate distance
        distance = (instance.position - camera_pos).length()
        
        # 2. Get terrain LOD view distance
        lod_index = instance.lod_index
        view_distance = terrain_lod_view_distances[lod_index]
        
        # 3. Determine mesh LOD index and visibility
        selected_mesh_index = 0
        is_rendered = True
        
        # Calculate thresholds from highest LOD to lowest
        # Thresholds are ratios relative to the terrain LOD view distance
        for i in range(3, 0, -1):
            threshold = mesh_lod_ratios[i - 1] * view_distance
            if distance > threshold:
                selected_mesh_index = i
                break
            else:
                # If distance is beyond the outermost threshold, hide instance
                if i == 1 and distance > mesh_lod_ratios[0] * view_distance:
                    is_rendered = False
        
        # 4. Handle max distance culling
        # Instances beyond the last LOD's threshold are hidden but still generated
        if not is_rendered:
            instance.visible = False
        else:
            instance.visible = True
            # 5. Assign mesh
            # Note: Changing MultiMesh.mesh at runtime has performance implications [S1]
            instance.mesh = mesh_lod_meshes[selected_mesh_index]
```

**Edge Cases and Pitfalls:**
*   **Performance Issue:** Changing `MultiMesh.mesh` to a different LOD at runtime can cause performance issues [S1]. This is a known limitation in the underlying engine and may require workarounds or waiting for engine updates [S1].
*   **Instance Generation:** Instances are always generated even if hidden. This consumes CPU resources for generation but saves rendering time [S1].
*   **Editor Editing:** Manual editing of instances in the editor is not supported; instances must be defined via procedural generation [S1].
*   **Engine Alternatives:** Godot 4 added automatic mesh LOD, but this system allows explicit control over mesh and material per LOD level [S1].

## Subtopics

### [Far Terrain LOD with Voxel Coverage Masking](15834-far-terrain-lod-with-voxel-coverage-masking.md)
Uses voxel coverage masks to discard distant terrain LOD meshes where voxel chunks are present, preventing z-fighting. Choose when rendering distant terrain with overlapping voxel data.

### [Tree LOD Chain with Instancing](20515-tree-lod-chain-with-instancing.md)
Transitions volumetric trees from voxel detail to baked heightfields using instancing, selecting LOD based on projected screen size. Choose for large-scale forest rendering with consistent visual quality across frustums.

## Operating characteristics
*   **Time Complexity:** $O(N)$ per frame for $N$ instances, where each instance requires distance calculation and threshold comparison [G]. Mesh assignment is $O(1)$ per instance but may incur engine-level overhead [G].
*   **Memory Complexity:** $O(M \times V)$, where $M$ is the number of LOD levels and $V$ is the vertex count of the meshes [G]. Storing multiple mesh versions increases memory usage [G].
*   **Strengths:** Reduces vertex count for distant objects; integrates with existing terrain LOD systems; avoids scene object duplication [S1].
*   **Limitations:** Limited to `VoxelInstanceLibraryMultiMeshItem`; runtime mesh switching has performance issues; instances are always generated; no manual editor editing [S1].
*   **When to Use:** When rendering large numbers of distant objects (e.g., forests) where vertex count is a bottleneck and terrain LOD is already in use [S1].
*   **When Not to Use:** When fine-grained control over mesh/material per LOD is not required (use engine's automatic LOD); when memory is constrained and multiple mesh versions are too expensive [S1].

## Background
Mesh Level of Detail was introduced in the Voxel Tools plugin for Godot 4 to address the lack of automatic mesh LOD in Godot 3 [S1]. It provides a way to control mesh and material usage per LOD level, offering an alternative to visibility ranges which require duplicating data and scene objects [S1]. The method is specific to the Voxel Tools ecosystem and relies on the `VoxelInstanceLibraryMultiMeshItem` structure [S1].

## Sources
[S1] Instancing - Voxel Tools documentation, https://voxel-tools.readthedocs.io/en/latest/instancing/, fetched 2026-10-27
