# Parallel Sphere Rendering with Global Z-Buffer Reduction

Also called: CM-5/T3D Sphere Renderer, Parallel Sphere Rendering

## Overview
This method performs parallel volume rendering of atomic data by treating atoms as opaque spheres and resolving visibility through a global z-buffer reduction across distributed processors [S1, unofficial]. It solves the problem of correct front-to-back compositing in a distributed memory environment without requiring a global sort of all primitives [S1, unofficial]. Unlike hierarchical approaches that rely on spatial partitioning for load balancing, this method uses a trivial load-balancing strategy where each processor renders a disjoint subset of the atom list, relying on the global reduction to resolve occlusion [S1, unofficial]. It is distinct from standard ray-casting volume rendering by explicitly rasterizing geometric primitives rather than sampling a scalar field [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   A dataset of atoms, where each atom is defined by position and radius [S1, unofficial].
*   Image dimensions $W \times H$ (pixels) [S1, unofficial].
*   Number of processors $P$ [S1, unofficial].
*   Camera parameters (viewpoint, projection matrix) [G].

**Outputs:**
*   A final $W \times H$ RGB image buffer [S1, unofficial].

### Data Structures
Each processor maintains local buffers for the current chunk of atoms:
1. **Local Z-Buffer:** An array of size $W \times H$ storing the depth ($z$) of the closest primitive rendered to each pixel by this processor [S1, unofficial]. Initialized to $\infty$ for new chunks, or retained from previous chunks if processing partial datasets [S1, unofficial].
2. **Local Image Buffer:** An array of size $W \times H$ storing the RGB color of the closest primitive [S1, unofficial]. Initialized to black $(0,0,0)$ for new chunks [S1, unofficial].
3. **Composite Z-Buffer:** An array of size $W \times H$ used to store the result of the global minimum reduction [S1, unofficial].
4. **Composite Image Buffer:** An array of size $W \times H$ used to store the result of the global maximum reduction [S1, unofficial].

**T3D Specific Packing:**
On the T3D architecture, the z-buffer and RGB color are combined into a single 64-bit integer to optimize reduction operations [S1, unofficial].
*   **Bits 63–24 (40 bits):** Depth value ($z$) [S1, unofficial].
*   **Bits 23–0 (24 bits):** RGB color value [S1, unofficial].
This packing allows a single integer maximum reduction to simultaneously resolve depth occlusion and select the correct color [S1, unofficial].

### Parameters
*   **Tessellation Factor:** For comparison benchmarks, an SGI sphere drawing routine uses a tessellation factor of 3 with an octahedral tessellation method [S1, unofficial].
*   **Projection:** Orthogonal projection is used for bit-mapped sphere primitives on SGI hardware [S1, unofficial].

### Algorithm Steps
1. **Data Distribution:** If parallel disk I/O is unavailable (e.g., T3D Alpha processors), Processor 0 reads the atom data from disk and distributes it to other processors [S1, unofficial]. Each processor $p$ receives a subset of atoms $A_p$ [S1, unofficial].
2. **Local Rendering:** Each processor renders its assigned atoms into its local z-buffer and image buffer [S1, unofficial].
3. **Global Z-Buffer Reduction:** Processors perform a global reduction on the z-buffer using a minimum operator to find the closest z-value for each pixel across all processors [S1, unofficial].
4. **Visibility Masking:** Processors loop over the composite z-buffer. If the value at a pixel matches the processor's original local z-buffer value, the pixel is kept; otherwise, it is obscured by a closer pixel on another processor and set to black (minimal value) [S1, unofficial].
5. **Global Image Reduction:** Processors perform a second global reduction on the image buffer using a maximum operator. Only pixels that were not set to black contribute to the final image, resulting in each processor having an identical image for the current chunk [S1, unofficial].
6. **Iteration:** If the dataset does not fit in memory, the renderer reads the next portion of atoms and renders them into the existing (non-empty) z-buffer and image buffers, repeating the reduction and compositing steps until the entire dataset is processed [S1, unofficial].
7. **Tiling:** If the image is computed in tiles, the process repeats for the next tile until a full image is rendered [S1, unofficial].
8. **Output:** Processor 0 writes the final image to the image file [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_sphere_rendering(local_atoms, width, height, num_processors, my_rank, is_first_chunk):
    # Initialize buffers
    if is_first_chunk:
        z_buffer = [float('inf')] * (width * height)
        image_buffer = [0] * (width * height)
    else:
        z_buffer = previous_z_buffer
        image_buffer = previous_image_buffer

    # Local rendering
    for atom in local_atoms:
        # [G] Project sphere to screen space and rasterize
        pixels = project_sphere_to_pixels(atom, width, height)
        for px in pixels:
            # [G] Calculate depth and color for the pixel
            z_val = calculate_depth(atom, px)
            color_val = atom.color
            if z_val < z_buffer[px]:
                z_buffer[px] = z_val
                image_buffer[px] = color_val

    # Global Z-buffer reduction (MIN)
    composite_z_buffer = all_reduce_min(z_buffer, num_processors)

    # Visibility masking
    for px in range(width * height):
        if z_buffer[px] != composite_z_buffer[px]:
            image_buffer[px] = 0

    # Global Image reduction (MAX)
    composite_image_buffer = all_reduce_max(image_buffer, num_processors)

    # Update buffers for next chunk
    previous_z_buffer = composite_z_buffer
    previous_image_buffer = composite_image_buffer

    if has_more_data:
        return parallel_sphere_rendering(next_chunk, width, height, num_processors, my_rank, False)
    else:
        if my_rank == 0:
            write_image(composite_image_buffer)
        return composite_image_buffer

def all_reduce_min(arr, num_processors):
    # [G] Standard parallel minimum reduction across processors
    return [min(arr[p][i] for p in range(num_processors)) for i in range(len(arr))]

def all_reduce_max(arr, num_processors):
    # [G] Standard parallel maximum reduction across processors
    return [max(arr[p][i] for p in range(num_processors)) for i in range(len(arr))]
```

### Edge Cases and Pitfalls
*   **I/O Bottleneck:** On the T3D, parallel disk I/O is not available to Alpha processors. If all processors try to read the data file, the YMP host becomes overloaded. The solution is to have Processor 0 read the data and distribute it to other processors [S1, unofficial].
*   **Precision:** On the T3D, the z-buffer and RGB color are combined into a single 64-bit integer. The depth value occupies the most significant 40 bits, and the RGB color occupies the remaining 24 bits. Depth values must fit within 40 bits to avoid overflow into the color channel [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
*   **Compositing Time (CM-5):** The compositing operation takes $O(N \log P)$ time, where $N$ is the number of pixels and $P$ is the number of processors [S1, unofficial].
*   **Compositing Time (T3D):** The Binary Swap compositing scheme runs in $O(N/2 + N/4 + N/8 + \dots + N/P)$ time, which simplifies to $O(N)$ as $P \to \infty$ [S1, unofficial]. This is optimal for a dense image distribution on $P$ processors [S1, unofficial].
*   **Memory:** Each processor stores $O(N)$ for the z-buffer and image buffer, where $N = W \times H$ [S1, unofficial].

### Measured Performance
Rendering rates for 5 million spheres on a $1024 \times 1024$ image [S1, unofficial]:

| Platform | With I/O (spheres/sec) | Computation Only (spheres/sec) |
| :--- | :--- | :--- |
| T3D | 660,000 | 1,689,000 |
| CM-5 | 318,000 | 334,000 |
| SGI Onyx (Tessellated) | 19,000 | 19,000 |
| SGI Onyx (Bit-mapped) | 79,000 | 87,000 |

*Note: SGI times do not include data transfer time from SDA to local disk, which takes several minutes over Ethernet [S1, unofficial].*

### Strengths and Limitations
*   **Strengths:** High performance on massively parallel supercomputers [S1, unofficial]. Portable to other supercomputers or workstation clusters using basic message passing primitives [S1, unofficial]. Does not rely on hardware-specific rendering engines, allowing integration with polygonal and volumetric renderers [S1, unofficial]. The T3D optimization merges two global reductions and the comparison into one operation using 64-bit integer packing, reducing compositing overhead [S1, unofficial].
*   **Limitations:** The algorithm uses trivial but efficient load balancing, which may not account for spheres of varying radii [S1, unofficial]. Requires significant memory for z-buffers if image resolution is very high [S1, unofficial].

## Background

### Origin and History
The method was developed for the CM-5 and later ported to the T3D supercomputers [S1, unofficial]. The CM-5 version used two separate global reductions (minimum for z-buffer, maximum for image) [S1, unofficial]. The T3D version improved upon this by merging the z-buffer comparison and color compositing into a single 64-bit integer maximum reduction operation, utilizing the Binary Swap compositing scheme [S1, unofficial].

### Usage
The algorithm is designed for rendering atomic data (spheres) in scientific visualization [S1, unofficial]. It is particularly suited for environments where global sorting is too expensive and hardware-accelerated rasterization is not available or portable [S1, unofficial]. It serves as a building block for hybrid renderers that combine polygon, sphere, and volume rendering [S1, unofficial].

## Sources

[S1] Parallel sphere rendering, https://digital.library.unt.edu/ark:/67531/metadc678482/?q=parallel volume rendering, fetched 2026-10-29 (unofficial)
