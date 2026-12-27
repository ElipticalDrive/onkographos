# Ray-Guided Streaming with Interrupt/Resume

Also called: Basic Tree Updates via Interrupting and Resuming, Simple Interrupting and Resuming, Tree Updates via Interrupting and Resuming

## Overview
A method to handle missing GPU memory data by stopping ray tracing, communicating to the CPU for loading, and resuming the algorithm at the last ray position, requiring multiple passes per frame [S1][S2, unofficial]. It is a rudimentary but effective approach that lets rays themselves indicate which precision is needed, avoiding explicit frustum or LOD culling by the CPU [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray state (position, direction), partial volume data structure in GPU memory, Z-Buffer.
*   **Output:** Final color accumulation for the frame.

**Data Structures:**
Ray status information is maintained in two Multiple Render Targets (MRTs) [S1][S2, unofficial]:
1.  **MRT 0:** Stores preliminary output color accumulation and current marching position in space.
2.  **MRT 1:** Stores the missing node ID.

**Numbered Steps:**
1.  **Block Terminated Pixels:** Use the Z-Buffer to block terminated pixels, relying on z-cull and early-Z GPU features to prevent execution of inactive pixels [S1][S2, unofficial].
2.  **Start Ray Tracing:** Begin the ray tracing process for active pixels [S2, unofficial].
3.  **Check Data Availability & Maintain Status:** If data is missing for the current ray step, stop the ray. Store the ray's preliminary output color accumulation, the missing node ID, and the current marching position in the two MRTs [S1][S2, unofficial].
4.  **Download Missing IDs:** Download the missing node IDs from the GPU to the CPU [S1][S2, unofficial].
5.  **CPU Adaptation & Loading:** The CPU adapts the data structure based on the missing node IDs and initiates the loading of the missing data [S1][S2, unofficial].
6.  **Resume Ray Tracing:** Initiate the next rendering pass using a proxy surface. Use the MRTs as input textures. The early-Z technique ensures that only active pixels (those with missing data or continuing rays) execute the fragment shader [S1][S2, unofficial].
7.  **Repeat:** Continue the process until the frame is complete or all rays have terminated [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame_with_interrupt_resume(num_pixels, ray_origin, ray_direction, step_size):
    # Initialize ray state arrays (simulates MRT contents)
    ray_active = [True] * num_pixels
    ray_color = [0.0] * num_pixels
    ray_position = list(ray_origin)
    ray_missing_id = [-1] * num_pixels

    while any(ray_active):
        current_missing_ids = []

        # Step 1 & 2: GPU fragment shader executes only for active pixels
        # due to Z-Buffer early-Z culling of terminated pixels [S1][S2, unofficial]
        for i in range(num_pixels):
            if not ray_active[i]:
                continue

            # Step 3: Check if volume data exists at current ray position
            if volume_data_exists(ray_position[i]):
                # Advance ray and accumulate color
                ray_position[i] = [ray_position[i][d] + ray_direction[i][d] * step_size for d in range(3)]
                ray_color[i] = ray_color[i] + sample_volume(ray_position[i])
            else:
                # Data missing: interrupt ray and record status
                ray_active[i] = False
                ray_missing_id[i] = get_node_id(ray_position[i])
                current_missing_ids.append(ray_missing_id[i])

        # Step 4: Download missing IDs to CPU
        if current_missing_ids:
            gpu_to_cpu_copy(current_missing_ids)

        # Step 5: CPU adapts data structure and loads missing data
        if current_missing_ids:
            cpu_adapt_data_structure(current_missing_ids)
            cpu_load_missing_data(current_missing_ids)

        # Step 6: Resume next pass via proxy surface
        # MRTs (ray_color, ray_position, ray_missing_id) are bound as input textures
        # early-Z ensures only resumed/interrupted pixels execute the shader
        render_proxy_surface_with_mrt_inputs(ray_color, ray_position, ray_missing_id)

        # Step 7: Update ray state for next iteration
        for i in range(num_pixels):
            if ray_missing_id[i] != -1:
                ray_active[i] = True
                ray_missing_id[i] = -1  # Clear for next pass

    return ray_color
```

**Parameters:**
*   **Proxy Surface:** A simple geometry (e.g., a plane covering the screen) used to trigger the fragment shader for active pixels in subsequent passes [S1][S2, unofficial].
*   **Early-Z:** A GPU hardware feature that discards fragments behind the Z-Buffer before fragment shader execution, used here to skip terminated pixels [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Multiple Passes:** The method requires multiple rendering passes per frame to complete the output, which impacts performance if data is frequently missing [S1][S2, unofficial].
*   **CPU-GPU Synchronization:** Downloading missing IDs and loading data introduces synchronization overhead between the CPU and GPU [S1][S2, unofficial].
*   **Frustum Culling:** Data lying outside the frustum is not explicitly tested for by the system, but is not loaded because rays do not traverse it [S1][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Multiple passes per frame, scaling with the frequency of missing data events [S1][S2, unofficial].
*   **Memory Complexity:** Requires two MRTs for ray status (color accumulation, position, missing node ID) plus CPU memory for data structure adaptation [S1][S2, unofficial].
*   **Strengths:** Loaded data is directly traversed by the ray; no data outside the frustum is loaded; the CPU does not need to track needed LODs, as rays indicate required precision per screen area [S1][S2, unofficial].
*   **Limitations:** Described as a very rudimentary system; multiple passes and CPU-GPU synchronization overhead can degrade performance; not suitable when data fits entirely in GPU memory [S1][S2, unofficial].

## Background
The method is described in the context of handling complex volume data that does not fully reside in GPU memory [S1][S2, unofficial]. It is presented as a straightforward technique for ray-guided streaming that defers data loading decisions to the ray traversal process itself [S1][S2, unofficial].

## Sources
[S1] GigaVoxels, https://doi.org/10.1145/1507149.1507152, fetched 2026-10-24
[S2] [PDF] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
