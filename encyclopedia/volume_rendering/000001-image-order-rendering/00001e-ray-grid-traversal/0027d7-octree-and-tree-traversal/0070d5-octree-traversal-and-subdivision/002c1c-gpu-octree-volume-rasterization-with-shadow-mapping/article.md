# GPU Octree Volume Rasterization with Shadow Mapping

Also called: asvo renderer, voxel-based octree traversal

## Overview
This method renders large out-of-core volume data on the GPU by decoupling branch-intensive octree traversal from the raycasting loop [S2, abstract only, unofficial]. It rasterizes proxy geometry of a view-dependent cut of octree nodes to cull empty space, capturing a per-pixel front-to-back list of penetrated bricks [S2, abstract only, unofficial]. This allows the subsequent raycasting pass to operate only on tighter ray segments, achieving two levels of empty space skipping (brick and macrocell) [S2, abstract only, unofficial].

## How it works
The method consists of a rasterization pass to identify occupied regions and a raycasting pass to compute color [S2, abstract only, unofficial]. It supports an optional shadow mapping pass for lighting [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** Volume data stored in an octree composed of bricks, where each brick is further split into regular macrocells [S2, abstract only, unofficial]. Camera and light parameters. Frame dimensions $m\_frameWidth$, $m\_frameHeight$ [S1, unofficial].
*   **Outputs:** Final color buffer via a pixel buffer object (PBO) and texture [S1, unofficial]. Shadow map depth buffer (conditional) [S1, unofficial].

### Data Structures
*   **Octree:** Hierarchical structure of bricks containing macrocells [S2, abstract only, unofficial].
*   **Per-pixel List:** Captures all bricks penetrated by the ray in front-to-back order during rasterization [S2, abstract only, unofficial].
*   **Traversal Queue:** A GPU-accessible queue pointer $dTravQueuePtr$ used to manage traversal jobs [S1, unofficial].
*   **Shadow Map:** Depth buffer initialized with $minDepth = \text{INT\_MAX}$ [S1, unofficial].

### Algorithm Steps
1.  **Initialization:** Set $hStartIndex = 0$ and $hEndIndex = \text{job count}$ [S1, unofficial]. Initialize $dTravQueuePtr[0] = hEndIndex$ [S1, unofficial]. Set $octreeLevel = 0$ [S1, unofficial].
2.  **Traversal Loop:** While $hEndIndex - hStartIndex > 0$: launch the traverse kernel with job range $[hStartIndex, hEndIndex)$ and current $octreeLevel$ [S1, unofficial]. Update $hStartIndex = hEndIndex$ [S1, unofficial]. Update $hEndIndex = dTravQueuePtr[0]$ [S1, unofficial]. Increment $octreeLevel$ by 1 [S1, unofficial]. *Pitfall:* If $dTravQueuePtr[0]$ is not updated correctly by the kernel, the loop may infinite loop or terminate prematurely [S1, unofficial].
3.  **Rasterization Culling:** Rasterize proxy geometry of a view-dependent cut of octree nodes [S2, abstract only, unofficial]. Capture penetrated bricks into a per-pixel list in front-to-back order [S2, abstract only, unofficial]. This achieves two levels of empty space skipping: brick level and macrocell level [S2, abstract only, unofficial].
4.  **Raycasting:** Cast rays only inside the tighter ray segments identified by the per-pixel list [S2, abstract only, unofficial]. Sample volume data within the leaf nodes (macrocells) using fixed-step traversal [G].
5.  **Shadow Pass:** If $shadowPass$ is true, launch the drawShadowMap kernel [S1, unofficial]. *Pitfall:* If no voxels are found, $minDepth$ remains $\text{INT\_MAX}$ and $shadowMap[index]$ is not written [S1, unofficial]. Else, launch the draw kernel (raycasting pass) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(model_jobs, frame_width, frame_height, shadow_pass):
    # Initialization
    h_start_index = 0
    h_end_index = len(model_jobs)
    octree_level = 0
    d_trav_queue_ptr = [h_end_index]
    per_pixel_bricks = [[] for _ in range(frame_width * frame_height)]
    shadow_map = [2147483647] * (frame_width * frame_height)  # INT_MAX

    # Traversal Loop
    while h_end_index - h_start_index > 0:
        # Launch traverse kernel with job range [h_start_index, h_end_index)
        # and current octree_level
        d_trav_queue_ptr[0] = process_traverse_kernel(
            jobs=model_jobs[h_start_index:h_end_index],
            octree_level=octree_level,
            per_pixel_bricks=per_pixel_bricks
        )
        
        # Update indices
        h_start_index = h_end_index
        h_end_index = d_trav_queue_ptr[0]
        octree_level += 1
        
        # Pitfall guard: if queue_ptr not updated correctly, loop may infinite loop
        if h_end_index <= h_start_index:
            break

    # Rendering Pass
    if shadow_pass:
        render_shadow_map(per_pixel_bricks, shadow_map)
    else:
        render_volume(per_pixel_bricks, shadow_map)

def process_traverse_kernel(jobs, octree_level, per_pixel_bricks):
    # GPU Kernel: traverses octree, rasterizes proxy geometry,
    # captures penetrated bricks into per-pixel lists front-to-back.
    # Returns the next job index or end index.
    next_index = len(jobs)
    for job in jobs:
        # Rasterize proxy geometry for this job
        # Update per_pixel_bricks for affected pixels
        pass
    return next_index

def render_shadow_map(per_pixel_bricks, shadow_map):
    min_depth = 2147483647  # INT_MAX
    for pixel_idx, bricks in enumerate(per_pixel_bricks):
        # Cast ray to light, find closest intersection
        depth = cast_ray_to_light(bricks)
        if depth < min_depth:
            min_depth = depth
    # Pitfall: if no voxels found, min_depth remains INT_MAX and shadow_map is not written
    if min_depth < 2147483647:
        shadow_map = [min_depth] * len(shadow_map)

def render_volume(per_pixel_bricks, shadow_map):
    for pixel_idx, bricks in enumerate(per_pixel_bricks):
        # Cast rays only inside tighter segments from per-pixel list
        color = cast_ray_tight_segments(bricks)
        # Sample volume data in macrocells using fixed-step traversal [G]
        pass

def cast_ray_to_light(bricks):
    # Returns intersection depth or INT_MAX
    return 2147483647

def cast_ray_tight_segments(bricks):
    # Returns accumulated color
    return (0.0, 0.0, 0.0)
```

## Subtopics

### Octree Rasterization for Volume Rendering
A GPU-based high-quality volume rendering approach for large out-of-core volume data [S2, abstract only, unofficial]. It reduces rendering time by moving branch-intensive accelerating structure traversal out of the GPU raycasting loop and introducing efficient empty-space culling via rasterization [S2, abstract only, unofficial]. The volume is stored in an octree of bricks, further split into regular macrocells [S2, abstract only, unofficial]. It rasterizes proxy geometry of a view-dependent cut of octree nodes to capture penetrated bricks in a per-pixel front-to-back list [S2, abstract only, unofficial]. This allows raycasting only inside tighter ray segments, achieving two levels of empty space skipping (brick and macrocell) [S2, abstract only, unofficial]. It achieved 2 to 4 times faster rendering speed than state-of-the-art algorithms across various datasets [S2, abstract only, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Requires storage for the octree (bricks and macrocells) and per-pixel lists [S2, abstract only, unofficial]. Out-of-core support implies efficient memory management for large datasets [S2, abstract only, unofficial].
*   **Performance:** Achieved 2 to 4 times faster rendering speed than current state-of-the-art algorithms across a variety of data sets [S2, abstract only, unofficial].
*   **Strengths:** Efficient empty-space culling via rasterization; two levels of empty space skipping (brick and macrocell) [S2, abstract only, unofficial].
*   **Limitations:** Requires correct management of the traversal queue pointer to avoid infinite loops or premature termination [S1, unofficial].
*   **When to use:** Large out-of-core volume datasets [S2, abstract only, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The method was introduced for GPU-based high-quality volume rendering of large out-of-core volume data [S2, abstract only, unofficial]. The "asvo" (Adaptive Sparse Voxel Octree) renderer implementation is available on GitHub [S1, unofficial]. The approach focuses on the locations and costs of ray traversal to reduce rendering time over traditional algorithms [S2, abstract only, unofficial].

## Sources
[S1] denniskb/asvo, https://github.com/denniskb/asvo, fetched 2026-10-26 (unofficial)
[S2] accelerating high-quality out-of-core GPU volume rendering, https://pubmed.ncbi.nlm.nih.gov/22778151/, fetched 2026-10-29 (abstract only, unofficial)
