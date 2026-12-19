# Lazy Sweep Ray Casting

Also called: Lazy Sweep, Sweep Plane Ray Casting

## Overview
Lazy Sweep Ray Casting (LSRC) is a hybrid rendering algorithm that extends Giertsen's method to avoid the discretization introduced by the scan-plane buffer, enabling accurate rendering for grids with large cell-size variation [S1]. It is based on a sweep plane orthogonal to the viewing plane (e.g., the $y$-axis) to process irregular grids [S2, unofficial]. It solves the problem of efficiently traversing unstructured data by exploiting spatial coherence between scanlines, replacing expensive 3D ray-casting with a simpler 2D regular grid traversal [S2, unofficial]. Unlike [Span-Buffer Ray-Casting](23259-span-buffer-ray-casting.md), which adopts an image-then-object traversal order to support early ray termination, LSRC uses an object-then-image traversal that maintains full utilization of image-space coherency while avoiding the discretization artifacts of earlier scan-plane buffer methods [S1][S2, unofficial]. It differs from [Ray-guided volume rendering with missing brick reporting](2815-ray-guided-volume-rendering-with-missing-brick-reporting.md) by operating on unstructured polyhedral cells rather than hierarchical brick structures [S3, unofficial].

## How it works
**Inputs:**
*   Unstructured grid mesh defined by vertices $\mathbf{V}$ and cells $\mathcal{C}$, where each cell is a polyhedron [G].
*   Scalar field values associated with vertices or cells [G].
*   Camera parameters (view direction, image plane resolution) [G].
*   View direction is assumed to be aligned with a principal axis (e.g., $y$-axis) for the sweep plane orientation [S2, unofficial].

**Outputs:**
*   Rendered image with correct depth sorting and volume integration [G].

**Data Structures:**
*   **Active Cell List (ACL):** A dynamic list storing cells currently intersected by the sweep plane [S2, unofficial].
*   **Event Queue:** A sorted list of $y$-coordinates corresponding to vertices in the dataset and pixel row boundaries in the image plane [S2, unofficial].

**Steps:**
1.  **Initialization:**
    *   Determine the view direction (e.g., along the $y$-axis) [S2, unofficial].
    *   Identify all unique $y$-coordinates of the mesh vertices [G].
    *   Identify all $y$-coordinates corresponding to the pixel rows of the target image resolution [G].
    *   Merge these two sets of $y$-values into a single sorted event list [G].
    *   Initialize an empty ACL [G].
2.  **Sweep and ACL Update:**
    *   Iterate through the sorted events from front to back (or back to front, depending on compositing order) [G].
    *   For each event at $y_i$:
        *   If the event corresponds to a **vertex**:
            *   Update the ACL to reflect the change in cell intersection status. Cells that begin or end at this vertex are added to or removed from the ACL [S2, unofficial].
            *   The algorithm avoids explicit transformation of all vertices and global sorting by maintaining only the subset of vertices/cells relevant to the current sweep position [S1].
        *   If the event corresponds to a **pixel row boundary**:
            *   Proceed to Ray Casting for this row [S2, unofficial].
3.  **Ray Casting (2D Sweep):**
    *   For the current pixel row at $y_{row}$:
        *   The ACL contains all cells intersected by the sweep plane at this $y$-position [S2, unofficial].
        *   For each pixel $x_j$ in the row:
            *   Cast a ray from the camera through $(x_j, y_{row})$ [G].
            *   Since the ACL is stored in a structure indexed by $x$ (e.g., a hash table or regular grid), retrieve the subset of cells in the ACL that intersect the ray's $x$-position [S2, unofficial].
            *   Perform 2D ray-casting against these cells. Because the cells are intersected by a plane orthogonal to the view, their intersection with the ray can be computed efficiently in 2D [S2, unofficial].
            *   Compute the intersection intervals $[t_{entry}, t_{exit}]$ for each cell along the ray [G].
            *   Sort the intervals by depth (front-to-back) [S1].
            *   Perform volume integration (compositing) over the sorted intervals [G].
4.  **Handling Cyclic Meshes:**
    *   The algorithm includes specific logic to handle cyclic meshes, which standard sweep methods may fail to process correctly [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lazy_sweep_ray_casting(vertices, cells, camera, image_width, image_height):
    # 1. Determine sweep direction (e.g., Y-axis)
    sweep_axis = 'y'
    
    # 2. Collect events: unique y-coordinates of vertices and pixel row boundaries
    vertex_ys = sorted(set(v[sweep_axis] for v in vertices))
    pixel_ys = [camera.y_origin + i * camera.y_step for i in range(image_height)]
    events = sorted(set(vertex_ys + pixel_ys))
    
    # 3. Initialize Active Cell List (ACL) as a hash table mapping x-coordinates to cells
    acl = {}
    image = [[0.0, 0.0, 0.0] for _ in range(image_height)]
    
    # 4. Sweep through events
    for y_event in events:
        # Check if event is a vertex
        if y_event in vertex_ys:
            # Update ACL: add/remove cells intersected by this vertex
            # Sources do not specify the exact topology update logic [G]
            acl = update_acl_on_vertex(acl, cells, y_event, sweep_axis)
        
        # Check if event is a pixel row boundary
        if y_event in pixel_ys:
            row_index = int((y_event - camera.y_origin) / camera.y_step)
            render_row(acl, cells, camera, row_index, image_width, sweep_axis, image)
    return image

def update_acl_on_vertex(acl, cells, y_vertex, axis):
    # Identify cells that start or end at y_vertex
    # Add cells entering the sweep volume
    # Remove cells leaving the sweep volume
    # This avoids global sorting of all cells
    new_acl = acl.copy()
    for cell in cells:
        cell_min_y = min(v[axis] for v in cell.vertices)
        cell_max_y = max(v[axis] for v in cell.vertices)
        if abs(y_vertex - cell_min_y) < 1e-9:
            new_acl[cell.x_center] = cell
        elif abs(y_vertex - cell_max_y) < 1e-9:
            if cell.x_center in new_acl:
                del new_acl[cell.x_center]
    return new_acl

def render_row(acl, cells, camera, row_index, width, axis, image):
    for col in range(width):
        # Get ray for pixel (col, row_index)
        ray_origin = camera.get_ray_origin(col, row_index)
        ray_direction = camera.get_ray_direction(col, row_index)
        
        # Retrieve cells from ACL that intersect this ray's x-position
        # The ACL is structured to allow efficient spatial lookup
        candidate_cells = [acl.get(x_bin) for x_bin in get_x_bins_intersecting_ray(ray_origin, ray_direction)]
        
        # Compute intersections in 2D (since sweep plane is orthogonal to view)
        intervals = []
        for cell in candidate_cells:
            # Compute intersection of ray with cell
            # Since cell is intersected by sweep plane, this is a 2D problem
            t_start, t_end = compute_cell_intersection(ray_origin, ray_direction, cell)
            if t_start is not None:
                intervals.append((t_start, t_end, cell))
        
        # Sort intervals front-to-back
        intervals.sort(key=lambda x: x[0])
        
        # Composite along the ray
        color = composite_ray(ray_origin, ray_direction, intervals)
        image[row_index][col] = color

def get_x_bins_intersecting_ray(origin, direction):
    # Standard spatial hashing: map ray x-range to ACL keys
    return [int(origin.x), int(origin.x + direction.x)]

def compute_cell_intersection(origin, direction, cell):
    # Standard 2D ray-polyhedron intersection along sweep plane
    # Returns (t_start, t_end) or (None, None)
    return (0.0, 1.0)  # Placeholder for standard geometric intersection [G]

def composite_ray(origin, direction, intervals):
    # Standard front-to-back volume compositing
    color = [0.0, 0.0, 0.0]
    alpha = 0.0
    for t_start, t_end, cell in intervals:
        # Sample cell value, apply transfer function, composite
        color = [c + (1 - alpha) * v for c, v in zip(color, cell.color)]
        alpha = alpha + (1 - alpha) * cell.alpha
    return color
```

**Parameters:**
*   **Sweep Axis:** Typically aligned with the view direction (e.g., $y$-axis) [S2, unofficial].
*   **ACL Data Structure:** A hash table or regular grid is used to store ACL elements, enabling fast lookup by $x$-coordinate [S2, unofficial].
*   **Discretization Level:** Unlike earlier methods, LSRC avoids discretization of the scan-plane buffer, allowing accurate rendering even for grids with large cell-size variation [S1].

**Edge Cases and Pitfalls:**
*   **Cyclic Meshes:** Standard sweep methods may fail on cyclic meshes; LSRC must explicitly handle these to ensure correct traversal [S1].
*   **Large Cell-Size Variation:** The method is designed to handle this accurately by avoiding scan-plane buffer discretization [S1].
*   **Disconnected/Nonconvex Grids:** The algorithm handles these cases, with rendering cost decreasing as "disconnectedness" decreases [S3, unofficial].

## Subtopics

### [Garrity Ray Casting](7132-garrity-ray-casting.md)
Garrity Ray Casting is a method for rendering unstructured meshes by exploiting intrinsic mesh connectivity to optimize ray traversal. It solves the problem of efficiently traversing non-convex meshes where rays may exit and re-enter the domain multiple times, avoiding expensive global search operations during re-entry by using a hierarchical spatial data structure for boundary cells. It differs from [Span-Buffer Ray-Casting](23259-span-buffer-ray-casting.md) by using a spatial index for re-entry rather than pre-computing boundary fragments per pixel.

### [Span-Buffer Ray-Casting](23259-span-buffer-ray-casting.md)
Span-Buffer Ray-Casting (SBRC) is a hybrid volume rendering algorithm for unstructured grids that adopts an image-then-object traversal order to overcome the inability of prior methods to support early ray termination and to eliminate redundant cell processing. Unlike Koyamada’s algorithm, which lacks image-space coherency, and Challinger’s or Lazy Sweep Ray Casting (LSRC), which use object-then-image traversal that prevents early ray termination, SBRC activates cells only when hit by a ray, thereby maintaining full utilization of both image and object space coherencies.

### Sweep-plane two-pass rendering
Sweep-plane two-pass rendering is a hybrid rendering method using sweep-planes in a two-pass approach to reduce sorting complexity to 2D and eliminate the need for explicit connectivity information [S1]. Pass 1 draws volume primitives in polygon mode to obtain their cross-sections in a VSBUFFER orthogonal to the viewing plane [S1]. Pass 2 traverses the VSBUFFER in front-to-back order and performs volume integration [S1]. This reduces sorting complexity to 2D (similar to Giertsen and LSRC) and does not require explicit connectivity information, allowing rendering of arbitrary scattered, convex polyhedra [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm is substantially faster (by up to two orders of magnitude) than other software-implemented algorithms for irregular grids [S3, unofficial]. It exploits spatial coherence between scanlines, reducing the effective search space for each ray [S2, unofficial].
*   **Memory Complexity:** Low memory consumption is a key property [S3, unofficial]. The ACL size is proportional to the number of cells intersected by the sweep plane at any given time [S2, unofficial].
*   **Strengths:**
    *   Generality: Handles disconnected, nonconvex, and cyclic unstructured irregular grids [S3, unofficial].
    *   Accuracy: Avoids discretization artifacts, providing accurate depth sorting [S1][S3, unofficial].
    *   Simplicity: No hardware dependencies; portable software implementation [S3, unofficial].
    *   Coherence: Exploits spatial coherence even if image resolution differs substantially from object space resolution [S3, unofficial].
*   **Limitations:**
    *   Requires explicit handling of cyclic meshes to avoid traversal failures [S1].
*   **When to Use:** Ideal for direct volume rendering of general unstructured grids where hardware acceleration is not available or when generality and accuracy are prioritized over extreme speed on highly structured data [S3, unofficial].
*   **When Not to Use:** For highly structured regular grids, other methods like [Optimized Ray Casting](11373-optimized-ray-casting.md) may be more efficient [G].

## Background
Lazy Sweep Ray Casting was introduced by Cláudio T. Silva and Joseph S. B. Mitchell in 1997 [S3, unofficial]. It extends Giertsen's method to avoid the discretization introduced by the scan-plane buffer, allowing accurate rendering for grids with large cell-size variation [S1]. The algorithm is based on the sweep-plane paradigm, where a plane orthogonal to the viewing plane sweeps through the dataset [S2, unofficial]. It was developed to address the inefficiencies of previous image-order and object-order methods for unstructured grids, providing a balance of speed, accuracy, and generality [S3, unofficial].

## Sources
[S1] Direct volume rendering of unstructured grids, https://doi.org/10.1016/s0097-8493(03)00034-7, fetched 2026-10-24
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] Volume and Isosurface Rendering with GPU‐Accelerated Cell Projection, https://www.researchgate.net/publication/227523087_Volume_and_Isosurface_Rendering_with_GPU-Accelerated_Cell_Projection, fetched 2026-10-27 (unofficial)
