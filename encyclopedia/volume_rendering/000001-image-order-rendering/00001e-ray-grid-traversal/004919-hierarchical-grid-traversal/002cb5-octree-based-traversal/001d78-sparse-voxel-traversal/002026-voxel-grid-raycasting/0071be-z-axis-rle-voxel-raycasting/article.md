# Z-axis RLE Voxel Raycasting

Also called: Column-based RLE traversal, RLE-Encoded Voxel Data Traversal, RLE-encoded Z-axis voxel raycasting, Z-column RLE iteration, Z-column RLE raytracing

## Overview
Z-axis RLE Voxel Raycasting is a traversal method for voxel volumes that compresses voxel attributes (such as normals and colors) per X,Y column using run-length encoding (RLE) along the Z-axis to reduce memory bandwidth and accelerate ray intersection [S1, unofficial]. It separates the structural voxel grid from its metadata, allowing the renderer to linearly iterate through compressed attribute data after an initial voxel hit is identified [S1, unofficial]. Unlike raw voxel textures which allow fast runtime editing but lack compression, this method optimizes rendering speed at the cost of dynamic volume modification difficulty [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A ray defined by origin and direction; a 3D voxel grid defining occupancy; an RLE index texture mapping (X,Y) to RLE data pointers; an RLE data texture storing compressed attributes [S1, unofficial].
*   **Output:** The color, normal, and other attributes of the first opaque voxel hit by the ray [S1, unofficial].

**Data Structures**
1.  **Voxel Grid:** A 3D array or texture storing the binary occupancy or density of voxels [S1, unofficial]. Size is fixed for the scene [S1, unofficial].
2.  **RLE Index Texture:** A 2D texture mapping 2D voxel coordinates $(X, Y)$ to a pointer (or texture coordinate) [S1, unofficial]. This pointer indicates the start of the RLE element list in the RLE data texture for that specific column [S1, unofficial].
3.  **RLE Data Texture:** A 1D or 2D texture storing RLE elements sequentially per column, encoded along the Z-axis [S1, unofficial]. Each element contains voxel metadata (colors, normals, etc.) [S1, unofficial].

**Algorithm Steps**
1.  **Initial Hit:** Perform standard 3D slab-based voxel grid traversal to find the first occupied voxel intersected by the ray [S1, unofficial].
2.  **Index Lookup:** Use the X,Y coordinates of the hit voxel to index into the RLE index texture [S1, unofficial]. Retrieve the pointer/texture coordinate pointing to the first RLE element for that specific X,Y column [S1, unofficial].
3.  **RLE Iteration:** Linearly iterate through the RLE elements starting from the retrieved pointer [S1, unofficial].
4.  **Attribute Resolution:** Compare the Z value (or Z-range) of each RLE element against the ray's current Z position [S1, unofficial]. Stop when the Z value matches or exceeds the ray's Z to identify the correct hit voxel [S1, unofficial].
5.  **Return:** Return the attributes (normal, color) associated with the matched RLE element [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cast_ray_with_rle(ray_origin, ray_direction, voxel_grid, rle_index_texture, rle_data_texture):
    # Initialize current voxel coordinates by flooring the ray origin
    current_x = int(math.floor(ray_origin[0]))
    current_y = int(math.floor(ray_origin[1]))
    current_z = int(math.floor(ray_origin[2]))

    # Handle axis-aligned rays and compute t_max and t_delta for Amanatides & Woo traversal
    step = [0, 0, 0]
    t_max = [0.0, 0.0, 0.0]
    t_delta = [0.0, 0.0, 0.0]

    for i in range(3):
        if ray_direction[i] > 0:
            step[i] = 1
            t_max[i] = (current_x + 1 - ray_origin[i]) / ray_direction[i]
        elif ray_direction[i] < 0:
            step[i] = -1
            t_max[i] = (current_x - ray_origin[i]) / ray_direction[i]
        else:
            step[i] = 0
            t_max[i] = float('inf')
        t_delta[i] = step[i] / ray_direction[i] if ray_direction[i] != 0 else float('inf')

    # Traverse the voxel grid to find the first occupied voxel
    while True:
        if voxel_grid[current_x, current_y, current_z]:
            hit_x, hit_y, hit_z = current_x, current_y, current_z
            break

        # Advance to the next voxel along the axis with the smallest t_max
        if t_max[0] < t_max[1]:
            if t_max[0] < t_max[2]:
                current_x += step[0]
                t_max[0] += t_delta[0]
            else:
                current_z += step[2]
                t_max[2] += t_delta[2]
        else:
            if t_max[1] < t_max[2]:
                current_y += step[1]
                t_max[1] += t_delta[1]
            else:
                current_z += step[2]
                t_max[2] += t_delta[2]

        # Boundary check
        if current_x < 0 or current_x >= 1024 or current_y < 0 or current_y >= 1024 or current_z < 0 or current_z >= 256:
            return None

    # Step 2: Index Lookup
    rle_start_ptr = rle_index_texture.sample(hit_x, hit_y)

    # Step 3 & 4: RLE Iteration
    current_ptr = rle_start_ptr
    while current_ptr is not None:
        rle_element = rle_data_texture.read(current_ptr)
        # Compare ray's Z position against RLE element's Z range
        if rle_element.z_start <= hit_z < rle_element.z_end:
            # Step 5: Return the attributes for this voxel
            return {
                'normal': rle_element.normal,
                'color': rle_element.color
            }
        # Move to the next RLE element in the column
        current_ptr = rle_element.next_ptr

    return None  # Should not be reached if voxel grid and RLE are consistent
```

**Parameters**
*   **Base Scene Resolution:** 1024x1024x256 voxels [S1, unofficial].
*   **Voxel Data Size:** 16MB (static, does not change with scene complexity) [S1, unofficial].
*   **RLE Data Size:** 6.4MB (varies based on color and normal variety) [S1, unofficial].
*   **RLE Indexing Data Size:** 4MB [S1, unofficial].
*   **Total Memory Footprint:** 26.4MB [S1, unofficial].
*   **Maximum Iterations per Ray:** Z (height of the voxel dataset) [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Transformations:** Applying geometric transformations to RLE-encoded data is expensive because it requires shifting large blocks of data (hurting performance) or pre-padding the data (hurting memory usage) [S1, unofficial].
*   **Dynamic Updates:** RLE encoding makes dynamic volume modification difficult compared to raw voxel textures, which support fast runtime editing via render-to-texture [S1, unofficial].
*   **Axis-Aligned Rays:** Zero direction components must be handled explicitly to avoid division-by-zero and infinite `t_max` values during slab traversal [G].
*   **Origin Flooring:** The ray origin must be floored to the correct voxel coordinate before traversal initialization to prevent off-by-one errors at boundaries [G].

## Subtopics

### [Voxel Neighbor Packing with Directional Iteration](23083-voxel-neighbor-packing-with-directional-iteration.md)
A method to process voxel data efficiently by packing four neighboring voxels into one INT32 variable to allow skipping zero regions, while maintaining correct back-to-front rendering order based on a pre-computed boolean `forward.x`. It operates on fixed-width subcubes with byte-level packing to accelerate rendering passes.

## Operating characteristics
*   **Complexity:** The method is bandwidth-bound; performance is limited by memory bus throughput rather than arithmetic compute [S1, unofficial].
*   **Performance:** Increasing ray count (e.g., from 1000 to 4000) does not increase render time if memory access patterns remain constant [S1, unofficial].
*   **Scaling:** The maximum iterations per ray is Z (the height of the dataset), but the performance impact is negligible compared to the voxel grid traversal algorithm [S1, unofficial].
*   **Strengths:** Significantly reduces memory bandwidth requirements by compressing attribute data per column [S1, unofficial].
*   **Limitations:** Poor suitability for dynamic scenes or real-time editing due to the cost of shifting RLE data [S1, unofficial].
*   **When to Use:** Static voxel scenes where rendering speed is critical and memory bandwidth is the bottleneck [S1, unofficial].
*   **When Not to Use:** Scenes requiring frequent dynamic updates or geometric transformations of the voxel data [S1, unofficial].

## Background
This method was proposed as the core traversal method for a real-time voxel raytracing engine by IJs (Ken Silverman forum, March 2008) [S1, unofficial]. It was developed in the context of exploring GPU-based voxel raytracing, aiming to overcome memory bus bottlenecks inherent in high-resolution voxel datasets [S1, unofficial]. The approach separates the structural grid from attribute data to optimize for the specific access patterns of raycasting [S1, unofficial].

## Sources
[S1] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)
