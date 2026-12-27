# Span-Buffer Ray-Casting


## Overview
Span-Buffer Ray-Casting (SBRC) is a hybrid volume rendering algorithm for unstructured grids that adopts an image-then-object traversal order to overcome the inability of prior methods to support early ray termination and to eliminate redundant cell processing [S1]. Unlike Koyamada’s algorithm, which lacks image-space coherency, and Challinger’s or Lazy Sweep Ray Casting (LSRC), which use object-then-image traversal that prevents early ray termination, SBRC activates cells only when hit by a ray, thereby maintaining full utilization of both image and object space coherencies [S1].

## How it works
**Inputs:** A tetrahedral (or general irregular) grid, a camera position, and a screen resolution [S1].
**Outputs:** A rendered image [S1].

**Data Structures:**
1.  **Active Cell List:** Stores entries for cells currently being processed [S1].
2.  **Y-Bucket List:** An array of size equal to the screen height ($H$) [S1]. Each bucket contains a list of pointers to entries in the Active Cell List, indexed by the cell's bottom $y$-coordinate [S1].
3.  **Active Edge List:** A hash table mapping edge identifiers to edge data [S1]. Stores edges currently intersecting the current scanline [S1].
4.  **Span Buffer:** A data structure associated with each active cell for the current scanline [S1].
    *   **Layout:** An array indexed by pixel column ($x$).
    *   **Fields per pixel:**
        *   $z$: The depth (z-coordinate) of the ray exit point from the cell [S1].
        *   $s$: The accumulated sample value (e.g., opacity/intensity) at the exit point [S1].
        *   $f_{id}$: The identifier of the exit face used to determine the next cell [S1].

**Algorithm Steps:**

1.  **Ray Traversal Initialization:**
    *   Iterate through pixels in image order (scanline by scanline, top to bottom) [S1].
    *   For each pixel, shoot a ray into the volume [S1].

2.  **Cell Hit and Activation:**
    *   If the ray hits a cell that is not in the Active Cell List:
        *   **Activate Cell:** Allocate an entry in the Active Cell List [S1].
        *   **Identify Back-Face Edges:** Determine the edges of the cell that belong to at least one back-face (back-face edges) [S1]. For a tetrahedron, there are 6 edges; depending on the viewpoint, between 2 and 6 edges may be back-face edges [S1].
        *   **Sort Edges:** Sort the back-face edges such that their intersection points with a virtual line parallel to the scanline (constant $y$) appear in increasing order of $x$ coordinates [S1]. This sorting is performed once per cell activation [S1].
        *   **Y-Bucket Insertion:** Calculate the bottom $y$-coordinate of the cell. Insert a pointer to the Active Cell List entry into the Y-Bucket List at the index corresponding to this $y$-coordinate [S1].
        *   **Create Span Buffer:** Initialize the Span Buffer for the current scanline [S1].

3.  **Scan Conversion and Span Buffer Update:**
    *   **Edge State Management:** For each back-face edge in the Active Edge List (or newly identified):
        *   Compare the edge's $y$-extent with the current scanline $y$ [S1].
        *   Update states:
            *   If edge $y$-extent is above current scanline: State = `done` [S1].
            *   If edge intersects current scanline: State = `active` [S1].
            *   If edge $y$-extent is below current scanline: State = `inactive` [S1].
        *   If an edge transitions from `inactive` to `active`, insert it into the Active Edge List via hashing [S1].
    *   **Compute Intersections:** Using the sorted list of active back-face edges, compute the intersection points of the current scanline with these edges. Let the sorted intersection points be $(x_i, z_i, s_i)$ for $i=0 \dots k$ [S1].
    *   **Fill Span Buffer:** For the pixels covered by the cell along the current scanline:
        *   Interpolate $z$ and $s$ values between successive intersection points [S1].
        *   Store the interpolated $(z, s)$ values and the exit-face identifier in the Span Buffer for the respective pixel column [S1].

4.  **Ray Sampling and Propagation:**
    *   **First Hit (New Span):** If the current ray hits the cell for the first time (creating the span buffer):
        *   Use the $(z, s)$ values from the first pixel of the Span Buffer (corresponding to the ray's entry point or the first intersection) for sampling [S1].
        *   Determine the exit face from the Span Buffer [S1].
        *   Use the exit-point $(z, s)$ values as the entry-point values for the neighbor cell [S1].
        *   Follow the ray to the neighbor cell using connectivity relations (as in Koyamada’s algorithm) [S1].
    *   **Subsequent Hit (Same Scanline):** If a ray from the *same* scanline hits the cell:
        *   Retrieve the $(z, s)$ values and exit-face identifier directly from the Span Buffer at the current pixel's column [S1].
        *   Use these values for sampling and to determine the next cell. No new span buffer creation is needed [S1].
    *   **Subsequent Hit (Next Scanline):** If a ray from the *next* scanline hits the cell for the first time:
        *   Create a new Span Buffer for the cell for this new scanline [S1].
        *   Proceed with scan conversion for the new scanline [S1].

5.  **Deletion and Cleanup:**
    *   **Span Buffer Deletion:** After processing a scanline, initialize the span buffer list via a pointer operation to overwrite previous span buffers with new ones for the next scanline [S1].
    *   **Edge Deletion:** Traverse the Active Edge List after each scanline. Delete edges that are in the `done` state and will never be accessed again. Rasterize remaining active edges by updating their coordinates for the next scanline [S1].
    *   **Cell Deletion:** After processing a scanline, use the Y-Bucket List. For the current scanline $y$, access the Y-Bucket at index $y$. Delete the cell entries in the Active Cell List pointed to by this bucket [S1]. This handles the uncertainty caused by early ray termination, as we cannot guarantee that rays from the rightmost pixels will hit the cell [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def span_buffer_ray_casting(grid, camera, width, height):
    active_cell_list = {}
    y_bucket_list = [[] for _ in range(height)]
    active_edge_list = {}
    output = [0.0] * (width * height)

    for y in range(height):
        for x in range(width):
            ray = camera.get_ray(x, y)
            cell = find_first_hit(grid, ray)
            if cell is None: continue

            if cell.id not in active_cell_list:
                activate_cell(cell, active_cell_list, y_bucket_list, y)

            cell_data = active_cell_list[cell.id]
            if cell_data['current_scanline'] != y:
                create_span_buffer(cell, y, active_cell_list, active_edge_list)
                cell_data['current_scanline'] = y

            span = cell_data['span_buffer']
            exit_z, exit_s, exit_face = span[x]

            sample = sample_volume(grid, cell, exit_z, exit_s)
            output[y * width + x] = accumulate(output[y * width + x], sample)

            next_cell = get_neighbor(cell, exit_face, grid)
            if next_cell is not None:
                ray.entry_z = exit_z
                ray.entry_s = exit_s
                current = next_cell
                while current is not None:
                    if current.id not in active_cell_list:
                        activate_cell(current, active_cell_list, y_bucket_list, y)
                    c_data = active_cell_list[current.id]
                    if c_data['current_scanline'] != y:
                        create_span_buffer(current, y, active_cell_list, active_edge_list)
                        c_data['current_scanline'] = y
                    c_span = c_data['span_buffer']
                    s_z, s_s, s_face = c_span[x]
                    sample = sample_volume(grid, current, s_z, s_s)
                    output[y * width + x] = accumulate(output[y * width + x], sample)
                    current = get_neighbor(current, s_face, grid)
        delete_done_edges(active_edge_list)
        delete_cells_for_scanline(y, active_cell_list, y_bucket_list)

def activate_cell(cell, active_cell_list, y_bucket_list, y):
    active_cell_list[cell.id] = {'y_bottom': cell.get_bottom_y(), 'span_buffer': None, 'current_scanline': -1, 'edges': []}
    back_faces = identify_back_face_edges(cell)
    sorted_edges = sort_edges_by_x_intercept(back_faces)
    active_cell_list[cell.id]['edges'] = sorted_edges
    y_bucket_list[cell.get_bottom_y()].append(cell.id)

def create_span_buffer(cell, y, active_cell_list, active_edge_list):
    edges = active_cell_list[cell.id]['edges']
    current_active = []
    for edge in edges:
        if edge.y_min <= y <= edge.y_max:
            if edge.state == 'inactive':
                edge.state = 'active'
                active_edge_list[edge.id] = edge
            current_active.append(edge)
        elif edge.state == 'active' and y > edge.y_max:
            edge.state = 'inactive'
    intersections = compute_intersections(current_active, y)
    intersections.sort(key=lambda p: p.x)
    span = [None] * cell.x_range
    for i in range(len(intersections) - 1):
        x_start, x_end = intersections[i].x, intersections[i+1].x
        z0, s0 = intersections[i].z, intersections[i].s
        z1, s1 = intersections[i+1].z, intersections[i+1].s
        for px in range(x_start, x_end):
            t = (px - x_start) / (x_end - x_start)
            span[px] = (z0 + t * (z1 - z0), s0 + t * (s1 - s0), intersections[i].face_id)
    active_cell_list[cell.id]['span_buffer'] = span

def delete_done_edges(active_edge_list):
    for eid in list(active_edge_list.keys()):
        if active_edge_list[eid].state == 'done':
            del active_edge_list[eid]

def delete_cells_for_scanline(y, active_cell_list, y_bucket_list):
    for cell_id in y_bucket_list[y]:
        del active_cell_list[cell_id]
    y_bucket_list[y] = []
```

## Operating characteristics
*   **Time Complexity:** The algorithm avoids the extensive sorting operations of Challinger’s algorithm by using connectivity information [S1]. However, it requires sorting back-face edges upon cell activation [S1]. The scan conversion step involves hashing and linear traversal of active edges [S1]. Overall, it is efficient for general irregular grids [S1].
*   **Memory Complexity:** Requires three additional data structures: Active Cell List, Active Edge List, and Span Buffers [S1]. The memory usage is proportional to the number of active cells and edges per scanline [S1].
*   **Strengths:** Supports early ray termination, which is not possible in object-then-image methods like Challinger’s or LSRC [S1]. Utilizes both image-space and object-space coherencies [S1].
*   **Limitations:** The sorting of back-face edges adds overhead per cell activation [S1]. The span buffer management and edge state updates add complexity compared to simpler ray casting methods [S1].
*   **When to Use:** Suitable for rendering general irregular grids (e.g., tetrahedral meshes) where early ray termination is beneficial and image-space coherency is high [S1].
*   **When Not to Use:** If the grid is highly convex and simple, or if early ray termination is not a primary concern, simpler methods might be faster due to lower overhead [S1].

## Background
Span-Buffer Ray-Casting (SBRC) was proposed by H. Berk et al. in 2003 [S1]. It is a hybrid method that combines aspects of Koyamada’s algorithm, Challinger’s algorithm, and Lazy Sweep Ray Casting (LSRC) [S1]. It was designed to address the deficiencies of prior hybrid methods, specifically their inability to support early ray termination and their redundant cell processing [S1].

## Sources
[S1] Direct volume rendering of unstructured grids, https://doi.org/10.1016/s0097-8493(03)00034-7, fetched 2026-10-24
