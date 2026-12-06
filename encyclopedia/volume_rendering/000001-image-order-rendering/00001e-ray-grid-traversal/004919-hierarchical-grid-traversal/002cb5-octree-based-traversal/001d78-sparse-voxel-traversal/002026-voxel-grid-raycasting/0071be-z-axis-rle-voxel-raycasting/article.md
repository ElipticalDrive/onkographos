# Z-axis RLE Voxel Raycasting

Also called: Column-based RLE traversal, RLE-Encoded Voxel Data Traversal, RLE-encoded Z-axis voxel raycasting, Z-column RLE iteration, Z-column RLE raytracing

## Overview
Z-axis RLE Voxel Raycasting is a traversal method for voxel volumes that compresses voxel attributes (such as normals and colors) per X,Y column using run-length encoding along the Z-axis to reduce memory bandwidth and accelerate ray intersection [S1, unofficial]. It builds on [Voxel Grid Raycasting](2218-voxel-grid-raycasting.md) by separating the structural voxel grid from its metadata, storing the latter in a compressed format that allows linear iteration after the initial geometric hit is found [S1, unofficial]. Unlike raw voxel textures which allow fast runtime editing but lack compression, this method optimizes rendering speed at the cost of dynamic volume modification difficulty [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A ray defined by origin and direction; a pre-computed voxel grid for spatial traversal; an RLE index texture; an RLE data texture [S1, unofficial].
*   **Output:** Voxel attributes (color, normal) for each hit along the ray [S1, unofficial].

**Data Structures**
1.  **Voxel Grid:** The standard sparse or dense voxel structure used for initial geometric intersection [S1, unofficial].
2.  **RLE Index Texture:** A 2D texture mapping 2D voxel coordinates $(X, Y)$ to a pointer (texture coordinate) [S1, unofficial]. This pointer indicates the start of the RLE element list in the RLE data texture for that specific column [S1, unofficial].
3.  **RLE Data Texture:** A 1D or 2D texture storing RLE elements sequentially per column, encoded along the Z-axis [S1, unofficial]. Each element contains voxel metadata (colors, normals, etc.) [S1, unofficial].

**Algorithm Steps**
1.  Cast a ray and compute its intersection X,Y voxel coordinates [S1, unofficial].
2.  Use the X,Y coordinates to index into the RLE index texture, retrieving a pointer to the start of the RLE element list for that column [S1, unofficial].
3.  Iterate sequentially through the RLE elements starting from the retrieved pointer [S1, unofficial].
4.  Compare the Z value of each RLE element against the ray's Z position [S1, unofficial].
5.  Stop when the Z value matches or exceeds the ray's Z to identify the hit voxel and retrieve its attributes [S1, unofficial].
6.  Repeat the process for subsequent hits along the ray [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cast_ray_z_rle(ray_origin, ray_direction, voxel_grid, rle_index, rle_data):
    # Step 1: Perform voxel grid traversal to find initial hit [G]
    hit = voxel_grid.find_first_hit(ray_origin, ray_direction)
    if hit is None:
        return []

    results = []
    while hit is not None:
        # Step 2: Use X,Y coordinates to index into RLE index texture
        ptr = rle_index[hit.x][hit.y]

        # Step 3: Iterate sequentially through RLE elements
        while True:
            element = rle_data[ptr]

            # Step 4 & 5: Compare Z value against ray's Z position
            if element.z >= hit.z:
                results.append({
                    'position': hit.position,
                    'normal': element.normal,
                    'color': element.color
                })
                break

            ptr += 1
            # Guard against exceeding allocated column memory [G]
            if ptr >= rle_index[hit.x][hit.y + 1]:
                break

        # Advance to next hit along ray
        hit = voxel_grid.find_next_hit(hit.position, ray_direction)

    return results
```

**Parameters**
*   **Base Scene Resolution:** 1024x1024x256 voxels [S1, unofficial].
*   **Voxel Data Size:** 16MB (static, does not change with scene complexity) [S1, unofficial].
*   **RLE Data Size:** 6.4MB (varies based on color and normal variety) [S1, unofficial].
*   **RLE Indexing Data Size:** 4MB [S1, unofficial].
*   **Total Memory Footprint:** 26.4MB [S1, unofficial].
*   **Maximum Iterations per Ray:** $Z$ (height of the voxel dataset) [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Transformations:** Applying geometric transformations to RLE-encoded data is expensive because it requires shifting large blocks of data (hurting performance) or pre-padding the data (hurting memory usage) [S1, unofficial].
*   **Dynamic Updates:** RLE encoding makes dynamic volume modification difficult compared to raw voxel textures which support fast runtime editing via render-to-texture [S1, unofficial].
*   **Iteration Cost:** The maximum iteration of $Z$ per ray is considered to have a negligible performance impact compared to the voxel grid traversal algorithm itself [S1, unofficial].

## Subtopics

### [Voxel Neighbor Packing with Directional Iteration](23083-voxel-neighbor-packing-with-directional-iteration.md)
A high-performance voxel rendering method that accelerates ray traversal by packing four consecutive voxels into a single 32-bit integer to enable bulk zero-skipping, while maintaining strict back-to-front rendering order via a pre-computed directional flag. It differs from Z-axis RLE Voxel Raycasting by operating on fixed-width subcubes with byte-level packing rather than variable-length run-length encoding, optimizing for dense or semi-dense regions where RLE overhead might outweigh packing benefits.

## Operating characteristics
*   **Complexity:** The method is bandwidth-bound, meaning performance is limited by memory bus throughput rather than arithmetic compute [S1, unofficial].
*   **Scaling:** Ray count increases (e.g., from 1000 to 4000 rays) do not increase render time if memory access patterns remain constant [S1, unofficial].
*   **Strengths:** Reduces memory bandwidth requirements by compressing attribute data per column, making it suitable for real-time rendering where memory bus is the bottleneck [S1, unofficial].
*   **Limitations:** Poor support for dynamic scene modifications and expensive transformations due to data shifting requirements [S1, unofficial].
*   **When to Use:** Static or semi-static voxel volumes where rendering performance is critical and memory bandwidth is the primary bottleneck [S1, unofficial].
*   **When Not to Use:** Scenes requiring frequent dynamic updates or geometric transformations of the voxel attributes [S1, unofficial].

## Background
This method was proposed by IJs (Ken Silverman forum, March 2008) as the core traversal method for a real-time voxel raytracing engine [S1, unofficial]. It was developed in the context of exploring GPU-based voxel raytracing, aiming to overcome memory bandwidth limitations inherent in high-resolution voxel datasets [S1, unofficial]. The approach was part of an experimental engine design intended to leverage parallel processing power for volumetric effects [S1, unofficial].

## Sources
[S1] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)
