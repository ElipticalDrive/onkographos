# Append-only Merge
## Overview
Append-only Merge concatenates multiple scenes by appending transformed patch vertices to a base vertex list without modifying existing data [S1, unofficial]. It integrates new geometric or photometric patches into an existing scene representation while preserving the integrity and immutability of the base scene's vertex data [S1, unofficial]. Unlike methods requiring global optimization or re-meshing, this approach relies on strict byte-for-byte verification of the base data prefix to ensure consistency [S1, unofficial].
## How it works
**Inputs and Outputs:**
- **Inputs:** Base scene vertex data, patch data (transformed vertices), and optional metadata (camera parameters, masks) [S1, unofficial].
- **Outputs:** A merged scene file containing the base vertices followed by the appended patch vertices [S1, unofficial].
**Data Structures:**
The method operates on vertex lists. The base scene is stored as a contiguous block of vertex data [G]. The patch data is stored separately before merging [S1, unofficial]. The merged output is a single vertex list where the base data occupies the initial indices and the patch data occupies the subsequent indices [S1, unofficial].
**Steps:**
1. Retain base vertex data as is [S1, unofficial].
2. Append transformed patch data to base data [S1, unofficial].
3. Verify that the merged file's prefix matches the base vertex data byte-for-byte [S1, unofficial].
4. Ensure that the merged file count equals base count plus patch count [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def append_only_merge(base_vertices: list, patch_vertices: list, transform_matrix: list) -> list:
    # Step 1: Retain base vertex data as is
    base_data = list(base_vertices)
    
    # Step 2: Append transformed patch data to base data
    transformed_patch_vertices = []
    for v in patch_vertices:
        x, y, z = v[0], v[1], v[2]
        w = 1.0
        tx = transform_matrix[0][0]*x + transform_matrix[0][1]*y + transform_matrix[0][2]*z + transform_matrix[0][3]*w
        ty = transform_matrix[1][0]*x + transform_matrix[1][1]*y + transform_matrix[1][2]*z + transform_matrix[1][3]*w
        tz = transform_matrix[2][0]*x + transform_matrix[2][1]*y + transform_matrix[2][2]*z + transform_matrix[2][3]*w
        transformed_patch_vertices.append([tx, ty, tz])
        
    merged_vertices = base_data + transformed_patch_vertices
    
    # Step 3: Verify that the merged file's prefix matches the base vertex data byte-for-byte
    if merged_vertices[:len(base_data)] != base_data:
        raise RuntimeError("Merged file prefix does not match base vertex data byte-for-byte")
        
    # Step 4: Ensure that the merged file count equals base count plus patch count
    expected_count = len(base_data) + len(transformed_patch_vertices)
    if len(merged_vertices) != expected_count:
        raise RuntimeError("Merged file count does not equal base count plus patch count")
        
    return merged_vertices
```
**Parameters:**
- **Transform Matrix:** A 4x4 matrix representing the rigid body transformation (rotation and translation) required to align the patch with the base scene [S1, unofficial].
- **Base Data:** The original vertex list of the base scene [S1, unofficial].
- **Patch Data:** The vertex list of the patch to be merged [S1, unofficial].
**Edge Cases and Pitfalls:**
- **Degenerate Input:** If the patch data is empty, the merged result should be identical to the base data [G].
## Subtopics

### Hard-anchored SHARP Layer-0 Merge
**Definition:** Selects the hard-anchored SHARP layer-0 lattice and merges it into a base PLY without alignment [S1, unofficial]. Selection follows SHARP row provenance [S1, unofficial]. Camera centers and covariance frames are transformed by the exact inverse SuperSplat model-view matrix [S1, unofficial]. No depth scale, offset, Poisson field, or post-hoc warp is applied [S1, unofficial].
**Steps:**
1. Parse arguments: base_ply, sharp_camera_ply, hole_mask, source_rgba, target_rgb, target_depth, anchored_layer0_z, camera_json, output_dir, render_scale, opacity_weight_min, opacity_weight_floor, blend_expand_reference_pixels, blend_reference_short_side, blend_ring_count, blend_core_opacity_mode, max_depth_median_relative_error, max_depth_p90_relative_error, min_depth_coverage [S1, unofficial].
2. Load base PLY and SHARP camera PLY. Load hole mask. Load source RGBA, target RGB, target depth, anchored layer 0 Z, and camera JSON [S1, unofficial].
3. Transform patch to scene using transform_patch_to_scene [S1, unofficial].
4. Append patch to base using append_patch_to_base [S1, unofficial].
5. Render merged gaussians using render_gaussians with extrinsics, intrinsic, native width, native height, scale, and device [S1, unofficial].
6. Compute depth metrics using depth_metrics with depth, alpha, target_native, and hole_native [S1, unofficial].
**When to Choose:** Use this variant when integrating SHARP layer-0 data into a base PLY scene where strict alignment is not required, and camera parameters need to be transformed using the inverse SuperSplat model-view matrix [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources [S1, unofficial].
**Measured Performance:** Not given in the sources [S1, unofficial].
**Scaling:** Not given in the sources [S1, unofficial].
**Strengths and Limitations:** Not given in the sources [S1, unofficial].
**When to Use:** Not given in the sources [S1, unofficial].
**When Not to Use:** Not given in the sources [S1, unofficial].
## Background
**Origin:** Not given in the sources [S1, unofficial].
**History and Development:** Not given in the sources [S1, unofficial].
**Usage:** Not given in the sources [S1, unofficial].
## Sources
[S1] zjllllllllll/SplatMend, https://github.com/zjllllllllll/SplatMend, fetched 2026-10-27 (unofficial)
