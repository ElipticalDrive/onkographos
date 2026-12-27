# GPU Octree Volume Rasterization with Shadow Mapping

Also called: asvo renderer, voxel-based octree traversal

## Overview
This method accelerates GPU-based volume rendering by decoupling the branch-intensive octree traversal from the raycasting loop, using rasterization to identify occupied regions and shadow mapping for occlusion culling [S2, abstract only, unofficial]. It achieves 2 to 4 times faster rendering speeds than state-of-the-art algorithms by performing two levels of empty-space skipping (brick and macrocell) and restricting raycasting to tighter segments [S2, abstract only, unofficial]. Unlike sibling methods that traverse the octree per-ray, this approach rasterizes proxy geometry to build a per-pixel list of penetrated bricks in front-to-back order [S2, abstract only, unofficial].

## How it works
The method operates in two main phases: a rasterization pass to identify relevant volume data and a raycasting pass to compute the final color, optionally preceded by a shadow map pass.

**Inputs and Outputs:**
*   **Input:** Volume data stored in an octree composed of bricks, where each brick is split into regular macrocells [S2, abstract only, unofficial]. Camera parameters, light position, and frame dimensions ($m\_frameWidth, m\_frameHeight$) [S1, unofficial].
*   **Output:** A rendered image (RGBA) and optionally a shadow map [S1, unofficial].

**Data Structures:**
*   **Octree:** Hierarchical structure of bricks and macrocells [S2, abstract only, unofficial].
*   **Per-pixel List:** Captures all bricks penetrated by the ray in front-to-back order during rasterization [S2, abstract only, unofficial].
*   **Shadow Map:** Depth buffer storing the minimum depth of voxels for shadow testing [S1, unofficial].
*   **Traversal Queue:** A GPU-accessible pointer (`dTravQueuePtr`) used to manage iterative traversal levels [S1, unofficial].
*   **Texture Descriptor:** `depthBufferTexDesc` configured with `cudaAddressModeClamp`, `cudaFilterModePoint`, `normalizedCoords = false`, and `cudaReadModeElementType` [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Set `hStartIndex = 0` and `hEndIndex = obj.data()->jobs().size()` [S1, unofficial].
    *   Initialize `dTravQueuePtr[0]` to `hEndIndex` [S1, unofficial].
    *   Initialize `minDepth` in the shadow map kernel to `INT_MAX` [S1, unofficial].

2.  **Iterative Traversal Loop:**
    *   While `hEndIndex - hStartIndex > 0`:
        *   Launch the **traverse kernel** with the job range `[hStartIndex, hEndIndex)` [S1, unofficial].
        *   Update `hStartIndex = hEndIndex` [S1, unofficial].
        *   Update `hEndIndex = dTravQueuePtr[0]` [S1, unofficial].
        *   Increment `octreeLevel` and pass it to the traverse kernel [S1, unofficial].
    *   *Pitfall:* If `dTravQueuePtr[0]` is not updated correctly by the kernel, the loop may infinite loop or terminate prematurely [S1, unofficial].

3.  **Shadow Map Pass (Optional):**
    *   If `shadowPass` is true, launch the **drawShadowMap kernel** [S1, unofficial].
    *   *Pitfall:* If no voxels are found, `minDepth` remains `INT_MAX` and `shadowMap[index]` is not written [S1, unofficial].

4.  **Rendering Pass:**
    *   If `shadowPass` is false, launch the **draw kernel** [S1, unofficial].
    *   The draw kernel uses the per-pixel list of bricks (captured in front-to-back order) to cast rays only inside the tighter ray segments [S2, abstract only, unofficial].
    *   This achieves two levels of empty space skipping: brick level and macrocell level [S2, abstract only, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume(model, camera, light, frame_width, frame_height):
    # Initialize job ranges
    h_start_index = 0
    h_end_index = model.data.jobs.size()
    octree_level = 0
    
    # Initialize traversal queue pointer
    # d_trav_queue_ptr[0] is initialized to h_end_index
    d_trav_queue_ptr = [h_end_index]
    
    # Iterative traversal loop
    while h_end_index - h_start_index > 0:
        # Launch traverse kernel with job range [h_start_index, h_end_index)
        # The kernel updates d_trav_queue_ptr[0] with the new end index
        launch_traverse_kernel(h_start_index, h_end_index, octree_level, d_trav_queue_ptr)
        
        # Update indices for next iteration
        h_start_index = h_end_index
        h_end_index = d_trav_queue_ptr[0]
        octree_level += 1
        
        # Pitfall: Check if d_trav_queue_ptr[0] was updated correctly
        # to avoid infinite loops or premature termination [S1, unofficial]

    # Shadow Map Pass
    shadow_map = None
    if shadow_pass:
        shadow_map = launch_draw_shadow_map_kernel(camera, light, model)
        # Pitfall: min_depth initialized to INT_MAX; if no voxels, shadow_map[index] not written [S1, unofficial]

    # Rendering Pass
    # Uses per-pixel list of bricks captured in front-to-back order
    # Casts rays only inside tighter ray segments [S2, abstract only, unofficial]
    image = launch_draw_kernel(camera, light, model, shadow_map, frame_width, frame_height)
    
    return image
```

## Subtopics

### Octree Rasterization for Volume Rendering
A GPU-based high-quality volume rendering approach for large out-of-core volume data that reduces rendering time by moving branch-intensive accelerating structure traversal out of the GPU raycasting loop and introducing efficient empty-space culling via rasterization [S2, abstract only, unofficial]. It stores the volume in an octree of bricks, further splitting every brick into regular macrocells [S2, abstract only, unofficial]. The method rasterizes the proxy geometry of a view-dependent cut of the octree nodes to capture all penetrated bricks in a per-pixel list in front-to-back order [S2, abstract only, unofficial]. This allows the raycasting pass to cast rays only inside tighter segments, achieving two levels of empty space skipping (brick and macrocell) [S2, abstract only, unofficial]. It achieved 2 to 4 times faster rendering speed than state-of-the-art algorithms across various datasets [S2, abstract only, unofficial].

## Operating characteristics
*   **Performance:** Achieves 2 to 4 times faster rendering speed than current state-of-the-art algorithms across a variety of datasets [S2, abstract only, unofficial].
*   **Complexity:** Reduces branch divergence by moving traversal out of the raycasting loop [S2, abstract only, unofficial].
*   **Memory:** Requires storage for the octree of bricks and macrocells, plus per-pixel lists of penetrated bricks [S2, abstract only, unofficial].
*   **Strengths:** Efficient empty-space culling at two levels (brick and macrocell); suitable for large out-of-core volume data [S2, abstract only, unofficial].
*   **Limitations:** Requires additional rasterization pass and per-pixel list management; potential for infinite loops if traversal queue pointer is not updated correctly [S1, unofficial].

## Background
The method is based on the "asvo@cuda" implementation and the research paper "Octree rasterization: accelerating high-quality out-of-core GPU volume rendering" [S1, unofficial][S2, abstract only, unofficial]. The approach focuses on the locations and costs of ray traversal to significantly reduce rendering time over traditional algorithms [S2, abstract only, unofficial].

## Sources
[S1] denniskb/asvo, https://github.com/denniskb/asvo, fetched 2026-10-26 (unofficial)
[S2] accelerating high-quality out-of-core GPU volume rendering, https://pubmed.ncbi.nlm.nih.gov/22778151/, fetched 2026-10-29 (abstract only, unofficial)
