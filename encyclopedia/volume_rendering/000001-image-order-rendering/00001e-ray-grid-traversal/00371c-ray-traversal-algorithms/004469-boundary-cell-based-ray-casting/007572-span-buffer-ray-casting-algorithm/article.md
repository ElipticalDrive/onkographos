# Span-Buffer Ray-Casting Algorithm
Also called: SBRC
## Overview
The Span-Buffer Ray-Casting (SBRC) algorithm is a hybrid volume rendering method that accelerates rendering by traversing the object space in image order, thereby supporting early ray termination and ensuring non-redundant cell processing [S1]. Unlike its parent [Boundary Cell-Based Ray Casting](11256-boundary-cell-based-ray-casting.md), which processes cells based on spatial connectivity regardless of image coverage, SBRC changes the computational traversal order from object-then-image to image-then-object, allowing it to exploit image-space coherency to skip empty regions and terminate rays early [S1].
## How it works
**Inputs:** A volume dataset represented as a grid of cells; a set of rays defined by their origin and direction, typically aligned with pixel coordinates [G].
**Outputs:** A rendered image where each pixel contains the accumulated color and opacity along the ray path [G].

**Data Structures:**
The algorithm maintains three specific data structures to manage active geometry [S1]:
1.  **Active Cells:** A map from cell identifiers to their span buffers for the current scanline [S1].
2.  **Active Edges:** A set of edges shared between active cells that define the boundaries for ray traversal within the scanline [S1].
3.  **Span Buffers:** For each active cell, a buffer storing ray-specific exit information [S1]. Each pixel in the span buffer contains a tuple $(z, s)$, where $z$ is the exit point coordinate along the ray and $s$ is the exit-face identifier indicating which face of the cell the ray exits through [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize the active cells, active edges, and span buffers as empty for the current scanline [S1].
2.  **Ray Traversal (Image-Order):** Iterate through pixels (rays) in image order, typically scanline by scanline [S1].
3.  **Cell Hit Detection:** For each ray, determine if it intersects a new cell based on the observation that a ray intersects a face if and only if the pixel is covered by the projected area of that face [S1].
4.  **Span Buffer Creation:** When a ray hits a cell for the first time during the current scanline, create and buffer its span [S1]. The buffer is initialized with the entry point of the ray into the cell [G].
5.  **Sampling and Accumulation:** Use the entry point information to sample the volume data within the current cell and accumulate color and opacity using front-to-back compositing [G]:
    $$C_{out} = C_{in} + c \cdot \alpha \cdot (1 - \alpha_{in})$$
    $$\alpha_{out} = \alpha_{in} + \alpha \cdot (1 - \alpha_{in})$$
    where $C$ and $\alpha$ are color and opacity, and $c, \alpha$ are the sample's color and opacity [G].
6.  **Exit and Neighbor Transition:** Determine the exit point $z$ and exit-face identifier $s$ for the current ray within the current cell [S1]. Store these values in the corresponding pixel of the cell's span buffer [S1]. Identify the neighbor cell sharing the exit face $s$ and use the stored exit point $z$ as the entry point for the ray in the neighbor cell [S1].
7.  **Early Ray Termination:** Terminate the ray early when the accumulated opacity reaches a predefined threshold [G].
8.  **Scanline Cleanup:** After processing all rays for a scanline, clear the active structures for the next scanline [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def span_buffer_ray_casting(volume, rays, num_pixels, threshold=0.99):
    # Initialize data structures for the current scanline
    active_cells = {}  # cell_id -> list of (exit_z, exit_face) for each pixel
    active_edges = set()
    
    # Process rays in image order (scanline by scanline)
    for ray in rays:
        pixel_id = ray.pixel_id
        current_cell = find_first_hit_cell(ray)  # [G] Standard traversal to find initial intersection
        if current_cell is None:
            continue
            
        current_z = ray.origin
        color = 0.0
        opacity = 0.0
        
        while opacity < threshold and current_cell is not None:
            # Sample volume at current_z within current_cell
            sample = volume.sample(current_cell, current_z)
            
            # Front-to-back compositing
            alpha = sample.opacity
            color = color + sample.color * alpha * (1.0 - opacity)
            opacity = opacity + alpha * (1.0 - opacity)
            
            if opacity >= threshold:
                break
                
            # Find exit point and face
            exit_z, exit_face = current_cell.compute_exit(ray, current_z)
            
            # Initialize span buffer for this cell if first ray hits it this scanline
            if current_cell.id not in active_cells:
                active_cells[current_cell.id] = [None] * num_pixels
                active_edges.update(current_cell.edges)
                
            # Store exit info in span buffer for potential reuse by other rays
            active_cells[current_cell.id][pixel_id] = (exit_z, exit_face)
            
            # Move to neighbor cell using exit info as new entry
            current_cell = current_cell.get_neighbor(exit_face)
            current_z = exit_z
            
        # Write result to image
        image[pixel_id] = color

    # Clear active structures for next scanline
    active_cells.clear()
    active_edges.clear()
```

**Edge Cases and Pitfalls:**
*   **Small Projection Areas:** Cells with very small projected areas may incur overhead in span buffer management that outweighs the benefit of coherency [S1].
*   **Cyclic Meshes:** The underlying connectivity traversal must correctly handle cyclic meshes, addressing a known deficiency in earlier hybrid methods [S1].
*   **Precision:** Floating-point precision in exit point calculation can lead to gaps or overlaps between cells if not handled carefully [G].
## Subtopics

### [Koyamada-SBRC](23260-koyamada-sbrc.md)
A hybrid variant that dynamically selects traversal methods per cell to reduce space complexity and handle small projection areas efficiently.

## Operating characteristics
*   **Time Complexity:** Depends on the number of active cells and the length of ray segments within them; image-order traversal reduces redundant processing compared to object-order methods [S1].
*   **Memory Complexity:** Requires additional memory for active cells, active edges, and span buffers; the size of span buffers is proportional to the number of active cells and the number of rays intersecting them [S1].
*   **Strengths:** Supports early ray termination; ensures non-redundant cell processing; exploits image-space coherency [S1].
*   **Limitations:** Overhead for cells with small projection areas; requires careful management of active data structures [S1].
*   **When to Use:** Suitable for dense volumes where early termination is effective and image-space coherency is high [S1].
*   **When Not to Use:** Not ideal for sparse volumes with many small, scattered objects where the overhead of span buffer management is high [S1].
## Background
The Span-Buffer Ray-Casting algorithm was proposed by H. Berk et al. in 2003 as a solution to the limitations of existing hybrid methods, which could not handle cyclic meshes or support early ray termination and non-redundant cell processing [S1]. It builds on the principles of Koyamada’s algorithm but modifies the traversal order to image-then-object [S1].
## Sources
[S1] Direct volume rendering of unstructured grids, https://doi.org/10.1016/s0097-8493(03)00034-7, fetched 2026-10-24
