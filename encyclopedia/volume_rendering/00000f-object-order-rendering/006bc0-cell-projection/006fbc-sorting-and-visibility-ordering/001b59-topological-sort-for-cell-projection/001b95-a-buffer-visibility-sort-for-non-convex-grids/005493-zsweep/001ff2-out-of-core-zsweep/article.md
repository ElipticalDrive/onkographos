# Out-of-Core ZSWEEP

Also called: OOC-ZSWEEP

## Overview
Out-of-Core ZSWEEP is a direct volume rendering technique for large unstructured grids that extends the in-core [ZSWEEP](1280-zsweep.md) algorithm to handle datasets exceeding available RAM by processing data in tiles and loading meta-cells from disk only when needed [S1, unofficial]. It differs from its sibling [MIR](1281-mir.md) by being substantially faster and leveraging the ZSWEEP optimization of front-to-back sorting, at the cost of more complex preprocessing and higher main-memory requirements [S1, unofficial].

## How it works
The algorithm is divided into two distinct phases: a view-independent preprocessing phase performed once to generate disk files, and a view-dependent rendering phase [S1, unofficial].

### Inputs and Outputs
*   **Input:** An unstructured volumetric grid defined by vertices and cells [S1, unofficial].
*   **Output:** A rendered image with compositing results (lighting calculations are deferred to a later phase) [S1, unofficial].

### Data Structures
The preprocessing generates two primary files on disk:
1.  **Meta-cell File:** A small file containing a high-level description for each meta-cell [S1, unofficial]. Each entry includes:
    *   Bounding box [S1, unofficial].
    *   Number of vertices [S1, unofficial].
    *   Number of cells [S1, unofficial].
    *   Pointer to the start of the meta-cell's data in the main data file [S1, unofficial].
2.  **Meta-cell Data File:** A larger file containing the actual list of vertices and cells for each meta-cell [S1, unofficial]. Vertices and cells may appear repeated across different meta-cells because each meta-cell is a self-contained unit [S1, unofficial].

During rendering, the following in-memory structures are used:
*   **Pixel Intersection Lists:** For each pixel in the current tile, a sorted list of intersections storing z-values and auxiliary information [S1, unofficial].
*   **Vertex Queue:** A priority queue used for sweeping vertices [S1, unofficial]. Vertices are tagged as either 'bounding-box' or 'dataset' vertices [S1, unofficial].
*   **Meta-cell Memory Buffer:** Holds the vertices and cells of the currently active meta-cell(s) loaded from disk [S1, unofficial].

### Preprocessing Steps
1.  **Chunk Creation (Meta-cell Generation):**
    *   Let $v$ be the total number of vertices and $m$ be the target number of vertices per meta-cell [S1, unofficial].
    *   Externally sort all vertices by their x-values [S1, unofficial].
    *   Partition the sorted vertices into $v/m$ consecutive parts [S1, unofficial].
    *   For each part, externally sort its vertices by y-values [S1, unofficial].
    *   Partition each part into $v/m$ sub-parts [S1, unofficial].
    *   For each refined part, externally sort its vertices by z-values [S1, unofficial].
    *   Take the final parts as chunks (meta-cells) [S1, unofficial]. These chunks have roughly the same number of vertices but may differ in volume [S1, unofficial].
2.  **Meta-cell Association:**
    *   Compute which cells spatially intersect each meta-cell and identify the vertices belonging to those cells [S1, unofficial].
    *   This is performed in external memory [S1, unofficial]. The output is the two files described above [S1, unofficial].
    *   *Note:* Unlike the meta-cells in Chiang et al. [2], a cell in this variant can belong to as many meta-cells as it spatially intersects [S1, unofficial].

### Rendering Steps
The rendering is performed tile by tile.
1.  **Tile Division:** Subdivide the screen into tiles [S1, unofficial].
2.  **Tile Processing:** For each tile:
    1.  Compute the set of meta-cells that project into (intersect) the current tile [S1, unofficial].
    2.  Sort these meta-cells in a front-to-back order based on their depth relative to the camera [S1, unofficial].
    3.  Initialize the vertex queue and pixel intersection lists for the tile [S1, unofficial].
    4.  **Sweep Loop:**
        *   While the queue is not empty:
            *   Dequeue the next vertex $v$ (sorted by depth).
            *   If $v$ is a **bounding-box** vertex:
                *   If the meta-cell $m$ associated with this bounding box has not been loaded:
                    *   Retrieve all vertices and cells of $m$ from the disk files [S1, unofficial].
                    *   Transform the vertices to view space [S1, unofficial].
                    *   Insert these vertices into the queue, tagging them as **dataset** vertices [S1, unofficial].
                *   Increment the counter of bounding-box vertices seen for meta-cell $m$ [S1, unofficial].
                *   If the counter for $m$ reaches 8:
                    *   Deallocate the memory for meta-cell $m$ (free memory from disk) [S1, unofficial].
            *   If $v$ is a **dataset** vertex:
                *   Project the faces incident to $v$ [S1, unofficial].
                *   For each pixel covered by the face, compute the intersection of the ray emanating from the pixel with the face [S1, unofficial].
                *   Store the z-value and auxiliary information in the pixel's intersection list in sorted order [S1, unofficial].
        *   **Compositing:** As the sweep plane reaches the "target Z" plane for each pixel, perform compositing using the accumulated intersection list for that pixel [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq
from bisect import insort

def render_tile(tile_pixels, meta_cells):
    # Sort meta-cells front-to-back by bounding box minimum depth
    meta_cells.sort(key=lambda mc: mc.bounding_box.min_depth)

    # Priority queue for sweep: (depth, vertex_id, vertex_data, tag)
    queue = []
    for mc in meta_cells:
        for v in mc.bounding_box_vertices:
            heapq.heappush(queue, (v.depth, v.id, v, 'bounding-box'))

    pixel_lists = {p: [] for p in tile_pixels}
    loaded_meta_cells = {}
    bbox_counters = {mc.id: 0 for mc in meta_cells}

    while queue:
        depth, vid, vertex, tag = heapq.heappop(queue)

        if tag == 'bounding-box':
            mc = vertex.meta_cell
            if mc.id not in loaded_meta_cells:
                # Load from disk, transform to view space
                data = load_meta_cell_from_disk(mc)
                loaded_meta_cells[mc.id] = data
                # Insert dataset vertices into queue maintaining depth order
                for v in data.vertices:
                    heapq.heappush(queue, (v.depth, v.id, v, 'dataset'))
            bbox_counters[mc.id] += 1
            if bbox_counters[mc.id] == 8:
                del loaded_meta_cells[mc.id]
        elif tag == 'dataset':
            for face in vertex.faces:
                for pixel in tile_pixels:
                    t = ray_face_intersection(pixel.origin, pixel.direction, face)
                    if t is not None:
                        insort(pixel_lists[pixel], (t, face.aux))

    for pixel in tile_pixels:
        composite(pixel_lists[pixel])

def load_meta_cell_from_disk(mc):
    # Reads vertices and cells from disk using mc.data_pointer
    # Transforms vertices to view space, computes depth
    return mc.loaded_data

def ray_face_intersection(ray_origin, ray_direction, face):
    # Standard ray-polygon intersection algorithm
    # Returns intersection distance t along ray, or None
    pass

def composite(intersection_list):
    # Alpha compositing through sorted intersections
    pass
```

### Parameters
*   **Target vertices per meta-cell ($m$):** Determines the size of the chunks [S1, unofficial]. The number of meta-cells should be small enough to fit in memory [S1, unofficial].
*   **Tile Size:** Determines the granularity of screen subdivision [S1, unofficial].

### Edge Cases and Pitfalls
*   **Memory Usage:** Main memory usage is dominated by pixel intersection lists and the "use set" of each vertex (cells incident to each vertex) for the currently loaded meta-cells [S1, unofficial].
*   **Cell Overlap:** A single cell may be stored in multiple meta-cells if it spatially intersects multiple meta-cells [S1, unofficial]. Vertices and cells may appear repeated across different meta-cells because each meta-cell is a self-contained unit [S1, unofficial].
*   **Bounding Box Count:** The algorithm assumes 8 bounding-box vertices per meta-cell (likely corresponding to a hexahedral bounding box) [S1, unofficial].

## Operating characteristics
*   **Memory Complexity:** Constant memory usage with respect to dataset size [S1, unofficial]. For a large 2048-by-2048 image of the Delta dataset, in-core ZSWEEP requires over 380 MB, while OOC-ZSWEEP requires about 24 MB [S1, unofficial].
*   **Time Complexity:** Rendering times depend on the number of cells and resolution [S1, unofficial]. For the SPX3 dataset at 2048^2 resolution, OOC-ZSWEEP took 1157 seconds to generate the image, with a cost of 174 µs per cell [S1, unofficial].
*   **Comparison with MIR:** OOC-ZSWEEP is usually more efficient than MIR (Memory Insensitive Rendering), sometimes by a factor of 10 or more [S1, unofficial]. However, it requires preprocessing and uses more memory than MIR [S1, unofficial]. MIR is simpler to implement but considerably slower due to more sorting and disk I/O [S1, unofficial].
*   **Strengths:** Enables rendering of datasets larger than RAM; faster than purely disk-based methods like MIR; leverages ZSWEEP's early compositing and sorting optimizations [S1, unofficial].
*   **Limitations:** Complex preprocessing; higher memory usage than MIR; implementation complexity due to lazy loading and queue management [S1, unofficial].

## Background
Out-of-Core ZSWEEP was introduced by Farias et al. as an extension of the ZSWEEP algorithm [4] to handle unstructured grids that do not fit in main memory [S1, unofficial]. It builds on the meta-cell concept from Chiang et al. [2], adapting it for the specific needs of the ZSWEEP sweep process [S1, unofficial]. The method was designed to address the limitations of in-core algorithms when dealing with large scientific datasets, providing a balance between the speed of in-core rendering and the capacity of out-of-core techniques [S1, unofficial].

## Sources
[S1] Out-of-core rendering of large, unstructured grids, https://www.researchgate.net/publication/3208958_Out-of-core_rendering_of_large_unstructured_grids, fetched 2026-10-26 (unofficial)
