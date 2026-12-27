# PRI Texture Storage

Also called: PRI data layout, PRI index and knots textures

## Overview
PRI Texture Storage is the GPU-friendly data layout for the Pixel Ray Image (PRI), a semi-regular structure for unstructured grid volume rendering [S1, unofficial][S2, unofficial]. It solves the difficulty of mapping irregular unstructured grid data efficiently to GPU hardware by leveraging coherent sample placement and 2D texture storage [G]. It sets itself apart from general unstructured grid raycasting by replacing explicit cell traversal with packed 1D linear splines stored in textures, enabling fast slice-based rendering [S1, unofficial][S2, unofficial].

## How it works
The method converts the PRI into two 2D textures: an Index Texture and a Knots Texture [S1, unofficial][S2, unofficial]. This layout allows the GPU to sample scalar values and distances for any pixel in the sampling plane via standard texture lookups, avoiding complex pointer chasing or irregular memory access patterns inherent to unstructured meshes [G].

### Inputs and Outputs
*   **Input:** The PRI data structure, consisting of a set of sampling rays (pixels) and, for each ray, a list of intersection points (knots) with the unstructured grid cells [S1, unofficial][S2, unofficial]. Each knot has a position (distance from the sampling plane) and a scalar value [S1, unofficial][S2, unofficial].
*   **Output:** Two 2D textures (Index Texture and Knots Texture) ready for GPU sampling [S1, unofficial][S2, unofficial].

### Data Structures

#### Index Texture
A 2D texture with the same resolution as the PRI pixel plane (sampling plane) [S1, unofficial][S2, unofficial]. Each texel corresponds to one pixel/ray [S1, unofficial][S2, unofficial].
*   **Format:** RGBA (or similar 4-component format) [S1, unofficial][S2, unofficial].
*   **Layout:** `(r, g, b, a) => (s_0, t_0, \#knots, depth)`
    *   `r, g`: The 2D address (coordinates) of the first knot in the Knots Texture [S1, unofficial][S2, unofficial].
    *   `b`: The number of knots in the linear spline for this pixel [S1, unofficial][S2, unofficial].
    *   `a`: The normalized distance of the last knot from the sampling plane [S1, unofficial][S2, unofficial].
*   **Special Case:** If `b == 0`, the sampling ray does not intersect the grid [S1, unofficial][S2, unofficial].

#### Knots Texture
A 2D texture containing the actual data for all knots across all pixels [S1, unofficial][S2, unofficial].
*   **Storage Strategy:** Per-pixel splines are laid out onto the knots texture in a packed fashion using a pre-determined traversal of pixels (e.g., row-order or column-order) [S1, unofficial][S2, unofficial].
*   **Precision:** To ensure high precision, the knots texture is stored as two separate float-format textures [S1, unofficial][S2, unofficial]:
    1.  One texture holds the scalar values of the knots [S1, unofficial][S2, unofficial].
    2.  One texture holds the distance values (positions) of the knots [S1, unofficial][S2, unofficial].
*   **Addressing:** The `r, g` channels of the Index Texture point to the starting location in this texture [S1, unofficial][S2, unofficial]. The `b` channel indicates how many consecutive entries belong to the current pixel's spline [S1, unofficial][S2, unofficial].

### Algorithm: Building the Textures
1.  **Traverse Pixels:** Iterate through all pixels in the PRI sampling plane in a fixed order (e.g., row-major) [S1, unofficial][S2, unofficial].
2.  **Collect Knots:** For each pixel, retrieve the list of knots (intersections) associated with its ray [S1, unofficial][S2, unofficial].
3.  **Pack Knots:** Append the scalar values and distance values of these knots to the end of the current Knots Texture buffers [S1, unofficial][S2, unofficial].
4.  **Write Index:** For the current pixel, write the following into the corresponding texel of the Index Texture:
    *   `r, g`: The 2D coordinates of the first knot just written in the Knots Texture [S1, unofficial][S2, unofficial].
    *   `b`: The count of knots for this pixel [S1, unofficial][S2, unofficial].
    *   `a`: The distance of the last knot (normalized) [S1, unofficial][S2, unofficial].
5.  **Handle Empty Rays:** If a pixel has no intersections, set `b = 0` in the Index Texture [S1, unofficial][S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_pri_textures(pri_pixels, texture_width):
    """
    pri_pixels: list of dicts with keys 'id' (tuple x,y), 'knots' (list of dicts with 'distance', 'scalar')
    texture_width: width of the 2D knots texture in knots
    Returns: index_texture_data (dict mapping (x,y) to (s0, t0, num_knots, last_depth)), 
             knots_scalar_buffer (list), knots_distance_buffer (list)
    """
    knots_scalar_buffer = []
    knots_distance_buffer = []
    index_texture_data = {}
    
    # Pre-determined traversal order (e.g., row-major)
    pixel_order = sorted(pri_pixels, key=lambda p: (p['id'][1], p['id'][0]))
    
    current_knot_index = 0
    
    for pixel in pixel_order:
        knots = pixel['knots']
        num_knots = len(knots)
        
        if num_knots > 0:
            # Pack knots into buffers
            for knot in knots:
                knots_scalar_buffer.append(knot['scalar'])
                knots_distance_buffer.append(knot['distance'])
            
            # Calculate 2D address (s0, t0) from 1D index
            s0 = current_knot_index % texture_width
            t0 = current_knot_index // texture_width
            
            last_depth = knots[-1]['distance']
            
            # Write to Index Texture
            index_texture_data[pixel['id']] = (s0, t0, num_knots, last_depth)
            
            # Advance buffer pointer
            current_knot_index += num_knots
        else:
            # Ray does not intersect grid
            index_texture_data[pixel['id']] = (0, 0, 0, 0)
            
    return index_texture_data, knots_scalar_buffer, knots_distance_buffer
```

### Edge Cases and Pitfalls
*   **Pixels Outside the Volume:** A slicing plane can be quickly identified as lying outside the unstructured grid if:
    1.  Its z-location overlaps a spline with zero knots (i.e., `b=0` in the Index Texture), meaning the sampling ray does not enter the volume grid [S1, unofficial][S2, unofficial].
    2.  Its distance to the sampling plane is less than the distance to the first knot or greater than the distance to the last knot of the spline [S1, unofficial][S2, unofficial].
*   **Precision:** Using separate float textures for scalar and distance values is critical to maintain high precision, as integer indices in the Index Texture alone cannot store the continuous distance values required for accurate interpolation [S1, unofficial][S2, unofficial].
*   **Traversal Order Consistency:** The pre-determined traversal order (e.g., row-order or column-order) used to pack the knots must be consistent with the GPU-side sampling logic to ensure correct addressing [S1, unofficial][S2, unofficial].

## Subtopics

### Compact Node Index Texture Generation
A variant used when transferring data back to the CPU or when memory bandwidth is constrained [S3, unofficial]. During texture transfer to the CPU, the original pixel position is lost [S3, unofficial]. To recover it, 20 bits of a 32-bit entry are used to encode the pixel position of the ray, alongside 12 node entries per list [S3, unofficial]. After reduction, each pixel contains a ray pixel-position and a bitmask [S3, unofficial]. This information allows the creation of a compact node index texture that will be read back by the CPU [S3, unofficial]. The bitmask usually contains 2-3 non-zero entries [S3, unofficial]. The final compacted texture is a single RGBA32 texture, storing indices of four nodes per pixel [S3, unofficial]. If the bitmask exceeds the limit (more than 4 nodes), requests are automatically postponed to the next frame [S3, unofficial].

### GPU Raycasting Implementation for Unstructured Meshes
A variant that renders a quadrilateral the size of the screen and creates a ray for each pixel [S4]. Rays are traversed by finding the intersection with the current cell and moving to the adjacent cell using cell-to-cell connectivity [S4]. This implementation requires the storage of cell-to-cell connectivity [S4]. It uses a Vertex Texture (verts), a 2D texture where each texel stores x, y, z coordinates in color components (RGB) and a scalar value in the alpha channel [S4]. Cell information is stored in a Cell Texture (cells), a 2D texture where each channel encodes an index to the vertex array [S4]. Per-vertex gradients can be stored in a Gradient Texture, a 2D texture with a layout similar to the verts texture, computed during preprocessing [S4].

## Operating characteristics
*   **Time Complexity:** Building the textures is linear in the total number of knots across all rays [S1, unofficial][S2, unofficial]. Sampling during rendering is O(1) per sample point, as it involves simple texture lookups and linear interpolation between knots [G].
*   **Memory Complexity:** Proportional to the total number of knots [S1, unofficial][S2, unofficial]. The Index Texture uses 4 components per pixel [S1, unofficial][S2, unofficial]. The Knots Textures use 1 component (float) per knot for scalars and 1 component (float) per knot for distances [S1, unofficial][S2, unofficial].
*   **Strengths:**
    *   **GPU Efficiency:** Leverages hardware texture units for fast, coherent memory access [G].
    *   **Simplicity:** Rendering algorithm reduces to standard slice-based rendering with texture lookups [S1, unofficial][S2, unofficial].
    *   **Precision:** Separate float textures for distances and scalars avoid quantization errors [S1, unofficial][S2, unofficial].
*   **Limitations:**
    *   **Packing Overhead:** Requires pre-computation and packing of knots, which can be complex for dynamic meshes [G].
    *   **Memory Fragmentation:** If the number of knots per ray varies significantly, the packed layout may lead to inefficient memory usage if not carefully managed [G].
    *   **Not Given in the sources:** Specific performance benchmarks (FPS, memory usage in MB) for standard resolutions are not provided in the cited sources.

## Background
The PRI Texture Storage method was introduced in the context of GPU-based unstructured grid volume rendering [S1, unofficial][S2, unofficial]. It was presented in the paper "An Image-Based Modelling Approach To GPU-based Unstructured Grid Volume Rendering" [S1, unofficial][S2, unofficial]. The approach addresses the bottlenecks of traditional raycasting on unstructured grids by using an image-based modeling approach, where the PRI is represented in texture form [S1, unofficial][S2, unofficial]. This allows for efficient rendering using standard graphics hardware [S1, unofficial][S2, unofficial]. The compact node index variant was later discussed in "Ray-Guided Streaming for Efficient and Detailed Voxel Rendering" [S3, unofficial], focusing on optimizing data transfer and storage for streaming applications [S3, unofficial].

## Sources
[S1] An Image-Based Modelling Approach To GPU-based Unstructured Grid Volume Rendering, https://doi.org/10.2312/vg/vg06/031-038, fetched 2026-10-24 (unofficial)
[S2] PDF An Image-Based Modelling Approach To GPU-based Unstructured Grid Volume ..., https://www3.cs.stonybrook.edu/~mueller/papers/vg06_ibr.pdf, fetched 2026-10-27 (unofficial)
[S3] [PDF] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
[S4] A Comparison of Gradient Estimation Methods for Volume Rendering on Unstructured Meshes, https://www.computer.org/csdl/journal/tg/2011/03/ttg2011030305/13rRUx0xPi5, fetched 2026-11-01
