# Volumetric Occlusion Culling via Occlusion Queries

Also called: Ray-based occlusion culling, Visibility detection using occlusion queries

## Overview
This method determines the visibility of voxel blocks by rasterizing each block's bounding box and checking for fragment depth test passes against a depth buffer modified by a ray marching pass [S1, unofficial]. A block is considered visible if at least one fragment passes the depth test, indicating that at least one voxel is not fully occluded by foreground matter [S1, unofficial].

## How it works
**Inputs:**
- A voxel dataset organized into blocks [S1, unofficial].
- A ray marching rendering algorithm that computes accumulated opacity [S1, unofficial].
- A GPU supporting asynchronous occlusion queries [S1, unofficial].

**Outputs:**
- A boolean visibility flag for each voxel block [S1, unofficial].
- A list of blocks marked as visible for loading and rendering [S1, unofficial].

**Data Structures:**
1.  **Opacity Depth Buffer:** A framebuffer attachment storing the depth $D_{opacity}$ at which each ray reaches total opacity [S1, unofficial].
    -   Value: $D_{opacity} \in [0, 1]$ (normalized device coordinates) [S1, unofficial].
    -   Default: If a ray does not reach total opacity within the volume, the value is $1.0$ [S1, unofficial].
2.  **Block Bounding Box:** Axis-aligned bounding box (AABB) for each voxel block, represented as a triangulated surface (e.g., 12 triangles for a cube) for rasterization [S1, unofficial].

**Numbered Steps:**
1.  Modify the ray marching rendering algorithm to write to the framebuffer: the depth at which the ray reached maximum opacity (if reached), or 1.0 (maximum depth) if not [S1, unofficial].
2.  For a candidate voxel block, initialize an asynchronous occlusion query [S1, unofficial].
3.  Rasterize the triangulated bounding box of the voxel block without actual tracing, activating the occlusion query mechanism [S1, unofficial].
4.  End the query; the GPU continues execution asynchronously while the CPU program continues immediately [S1, unofficial].
5.  Interrogate the test result to check if execution is complete and the fragment count is available; this interrogation is a synchronization point that waits if the test is not done [S1, unofficial].
6.  Determine visibility: a block is considered visible if at least one of its voxels is not occluded by the foreground (i.e., at least one fragment passes the depth test) [S1, unofficial].

**Formulas:**
-   Visibility Condition: A voxel is visible if the depth at which the ray reaches total opacity is greater than the voxel's depth [S1, unofficial]. If the ray reaches total opacity at depth $D_{opacity}$ and the voxel is at depth $D_{voxel}$, the voxel is visible if $D_{voxel} > D_{opacity}$ [S1, unofficial].

**Parameters:**
-   **Fragment Threshold ($N_{thresh}$):** The number of fragments required to trigger block loading can be adjusted based on load to prioritize the most visible blocks [S1, unofficial]. Default is 1.

**Edge Cases and Pitfalls:**
-   **Projection Alignment:** Requires perfect alignment between the OpenGL projection/viewpoint and the ray tracing projection/viewpoint to ensure correct visibility detection [S1, unofficial].
-   **Asynchronicity Scheduling:** Occlusion queries take time (they are a simplified render) [S1, unofficial]. The visibility test must be anticipated before tracing, but too much anticipation ignores unrendered foreground matter that might occlude the block [S1, unofficial]. Scheduling must overlap query times with loading times of already detected visible blocks [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_block_visible(block_bbox, opacity_depth_buffer, projection_matrix, viewpoint, fragment_threshold=1):
    # Step 1: Initialize asynchronous occlusion query
    query_id = allocate_query_object()
    start_query(query_id)

    # Step 2: Set up rendering state matching the ray marching pass
    set_viewport(0, 0, frame_width, frame_height)
    load_projection_matrix(projection_matrix)
    load_view_matrix(viewpoint)
    disable_color_buffer_writes()
    disable_depth_buffer_writes()
    enable_depth_test()
    set_depth_comparison_function(GREATER)

    # Step 3: Rasterize the block's bounding box (triangulated surface)
    # Only depth test is performed; no color or depth writes occur
    rasterize_mesh(block_bbox)

    # Step 4: End query
    finish_query(query_id)

    # Step 5: Interrogate result (synchronization point)
    while not is_query_complete(query_id):
        pass # Wait for GPU completion
    fragment_count = retrieve_query_result(query_id)

    # Step 6: Determine visibility
    return fragment_count >= fragment_threshold

# Helper definitions (standard graphics operations)
def allocate_query_object(): return 0
def start_query(q): pass
def set_viewport(x, y, w, h): pass
def load_projection_matrix(m): pass
def load_view_matrix(v): pass
def disable_color_buffer_writes(): pass
def disable_depth_buffer_writes(): pass
def enable_depth_test(): pass
def set_depth_comparison_function(func): pass
def rasterize_mesh(mesh): pass
def finish_query(q): pass
def is_query_complete(q): return True
def retrieve_query_result(q): return 0
```

## Subtopics

### [Potentially Visible Hidden Volume (PVHV)](17007-potentially-visible-hidden-volume-pvhv.md)
PVHVs are 3D volumes occluded at a known source view but potentially visible at novel views. They solve redundant fragment capture in multi-view warping by batch-testing source fragment visibilities. Unlike this method, which uses rasterization of bounding boxes, PVHVs use edge-based geometric analysis of foreground fragments.

## Operating characteristics
-   **Time Complexity:** Not given in the sources.
-   **Memory Complexity:** Not given in the sources.
-   **Performance:** Efficient for sparse volumes where most blocks are occluded [S1, unofficial]. Performance degrades if the fragment threshold is set high or if the volume is dense, as many blocks will pass the test [S1, unofficial].
-   **Strengths:** Handles semi-transparent data correctly via opacity depth; leverages GPU hardware for parallel visibility testing [S1, unofficial].
-   **Limitations:** Synchronization overhead can stall the CPU; requires precise projection matching; scheduling must carefully overlap query times with loading times of already detected visible blocks [S1, unofficial].

## Background
This method is implemented within a system for the interactive exploration of extended and detailed procedural volumes [S1, unofficial]. It adapts traditional hardware occlusion culling to volumetric rendering by modifying the depth buffer to store opacity thresholds rather than geometric depth [S1, unofficial]. The approach addresses the specific challenge of visibility detection in ray marching, where standard depth tests fail because voxels are semi-transparent [S1, unofficial].

## Sources
[S1] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
