# A-buffer visibility sort for non-convex grids

Also called: Topological Sort with A-Buffer for Non-Convex Grids, Visibility sorting for non-convex grids

## Overview
This method extends the [Topological Sort for Cell Projection](999-topological-sort-for-cell-projection.md) to handle non-convex grids by resolving visibility relations across gaps between boundary cells [S3, unofficial]. It rasterizes exterior faces into a software A-buffer to extract occlusion relations for viewing rays that exit and re-enter the grid volume, ensuring correct hardware rendering order without requiring a true global visibility sort [S1][S3, unofficial]. It differs from [Exact Visibility Ordering for Cell Projection Volume Rendering (SXMPVO)](944-exact-visibility-ordering-for-cell-projection-volume-renderi.md) by using pixel-level fragment lists rather than object-space geometric decomposition, and from [ZSWEEP](1280-zsweep.md) by maintaining a general A-buffer structure rather than a sweep-plane optimization [S1][S3, unofficial].

## How it works
The algorithm computes a topological sort of cells by adding relations derived from pixel-space intersections to the relations derived from shared faces [S1][S3, unofficial].

**Inputs:**
*   Non-convex curvilinear grid cells [S1][S3, unofficial].
*   Exterior faces (faces of boundary cells not shared with other cells) [S1][S3, unofficial].
*   Image dimensions $w \times h$ [S1][S3, unofficial].
*   Viewing rays aligned with pixel sample rays for final rendering [S1][S3, unofficial].

**Outputs:**
*   A sorted list of cells in back-to-front order suitable for object-order volume rendering [S1][S3, unofficial].

**Data Structures:**
*   **A-Buffer:** A per-pixel data structure that maintains a sorted linked list of fragments [S1][S2, unofficial][S3, unofficial].
*   **Fragment:** A record stored in the A-buffer list containing `depth` (intersection distance), `face_id`, and `cell_id` [S1][S2, unofficial][S3, unofficial].
*   **Relation List:** A set of directed edges $(u, v)$ indicating cell $u$ must be rendered before cell $v$ [S1][S3, unofficial].

**Steps:**

1.  **Sort Exterior Faces:** Sort the list of all exterior faces by the depth of their centroids relative to the viewpoint [S1][S3, unofficial]. This ensures that when rasterizing, new intersections are likely to occur at the head of the A-buffer lists, minimizing insertion cost [S1][S3, unofficial].
2.  **Initialize A-Buffer:** Create an empty linked list for each pixel in the $w \times h$ image grid [S1][S3, unofficial]. This incurs an overhead of $O(wh)$ [S1][S3, unofficial].
3.  **Rasterize Exterior Faces:** Scan-convert each exterior face (sorted by centroid depth) into the A-buffer [S1][S3, unofficial]. For each pixel covered by the face, compute the intersection depth $d$ of the viewing ray with the face and insert a fragment `(depth=d, face_id, cell_id)` into the sorted linked list for that pixel [S1][S2, unofficial][S3, unofficial]. The list is maintained in increasing order of depth (front-to-back) or decreasing (back-to-front) depending on the rendering convention [S1][S3, unofficial].
4.  **Extract Gap Relations:** Iterate through each pixel's A-buffer list to identify successive pairs of fragments [S1][S3, unofficial]. For each pair of consecutive intersections $(f_i, f_{i+1})$ along the viewing ray, extract a visibility relation [S1][S3, unofficial]. If $f_i$ belongs to cell $C_i$ and $f_{i+1}$ belongs to cell $C_{i+1}$, and the ray travels from $C_i$ through a gap to $C_{i+1}$, add a directed relation $(C_i, C_{i+1})$ to the relation list [S1][S3, unofficial]. This handles occlusions across gaps where cells do not share a face [S1][S3, unofficial].
5.  **Process Shared Face Relations:** Generate relations for cells sharing internal faces as described in [Topological Sort for Cell Projection](999-topological-sort-for-cell-projection.md) [S1][S3, unofficial]. Let $n$ be the number of cells in the grid, which corresponds to the number of relations across shared faces in the convex case [S1][S3, unofficial].
6.  **Topological Sort:** Perform a topological sort on the graph formed by the union of shared-face relations and extracted gap relations [S1][S3, unofficial].
7.  **Render:** Render the cells in the sorted order using standard hardware rasterization [S1][S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def a_buffer_visibility_sort(exterior_faces, grid, w, h, viewpoint):
    # 1. Sort exterior faces by centroid depth
    def centroid_depth(face):
        # Standard geometric operation [G]
        centroid = sum(face.vertices) / len(face.vertices)
        return distance(viewpoint, centroid)
    sorted_faces = sorted(exterior_faces, key=centroid_depth)

    # 2. Initialize A-Buffer: list of lists
    a_buffer = [[[] for _ in range(h)] for _ in range(w)]

    # 3. Rasterize exterior faces
    for face in sorted_faces:
        # Standard scan conversion [G]
        covered_pixels = rasterize_face_to_pixels(face, w, h)
        for (x, y) in covered_pixels:
            # Standard ray-face intersection [G]
            depth = ray_face_intersection(viewpoint, (x, y), face)
            fragment = {'depth': depth, 'face_id': face.id, 'cell_id': face.cell_id}
            # Insert maintaining sorted order by depth [G]
            insert_sorted_fragment(a_buffer[x][y], fragment)

    # 4. Extract gap relations
    relations = set()

    # 4a. Relations from shared faces (from parent algorithm) [G]
    shared_relations = compute_shared_face_relations(grid)
    relations.update(shared_relations)

    # 4b. Relations from A-buffer gaps
    for x in range(w):
        for y in range(h):
            pixel_list = a_buffer[x][y]
            if len(pixel_list) < 2:
                continue
            for i in range(len(pixel_list) - 1):
                frag_curr = pixel_list[i]
                frag_next = pixel_list[i+1]
                if frag_curr['cell_id'] != frag_next['cell_id']:
                    relations.add((frag_curr['cell_id'], frag_next['cell_id']))

    # 5. Topological Sort [G]
    sorted_cells = topological_sort(relations)
    return sorted_cells

# Standard helper definitions [G]
def distance(p1, p2):
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)**0.5

def insert_sorted_fragment(lst, frag):
    # Binary search or linear insertion to maintain depth order
    lst.append(frag)
    lst.sort(key=lambda f: f['depth'])

def rasterize_face_to_pixels(face, w, h):
    # Standard triangle/quadrilateral rasterization [G]
    return [(x, y) for x in range(w) for y in range(h) if point_in_face((x,y), face)]

def ray_face_intersection(origin, pixel, face):
    # Standard ray-plane intersection [G]
    return distance(origin, project_ray_to_face(origin, pixel, face))

def compute_shared_face_relations(grid):
    # Standard graph construction from grid topology [G]
    return set()

def topological_sort(relations):
    # Kahn's algorithm [G]
    in_degree = {u: 0 for u, v in relations for u in [u]}
    for u, v in relations:
        in_degree[u] = in_degree.get(u, 0)
        in_degree[v] = in_degree.get(v, 0) + 1
    queue = [u for u in in_degree if in_degree[u] == 0]
    sorted_cells = []
    while queue:
        u = queue.pop(0)
        sorted_cells.append(u)
        for v in [v for u2, v in relations if u2 == u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)
    return sorted_cells
```

**Parameters:**
*   $w, h$: Image width and height in pixels [S1][S3, unofficial].
*   Sorting order: Exterior faces are sorted by centroid depth [S1][S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-Planar Faces:** In curvilinear grids, quadrilateral faces may be non-planar [S1][S3, unofficial]. A viewing ray can leave a cell and re-enter it across the same face, making a true visibility sort impossible for that specific face [S1][S3, unofficial].
*   **Approximate Sort:** The algorithm does not produce a true visibility sort because cells may occlude each other along viewing rays that do not pass through pixel centers [S1][S3, unofficial]. However, since the A-buffer rays match the pixel sample rays used in final hardware rendering, the resulting image is correct [S1][S3, unofficial].
*   **Memory:** The memory requirements are substantial due to the per-pixel linked lists [S2, unofficial].

## Subtopics

### [ZSWEEP](1280-zsweep.md)
Optimizes memory and sorting efficiency for unstructured grids using a sweep-plane approach instead of a general A-buffer.

### [k*-Buffer Analysis](3932-k-buffer-analysis.md)
A diagnostic method to determine optimal fixed buffer size $k$ for hardware k-buffers, avoiding unbounded A-buffer memory.

### [k-buffer](6024-k-buffer.md)
A hardware-assisted, fixed-size fragment buffer for Order-Independent Transparency, limiting storage to $K$ fragments per pixel.

## Operating characteristics
*   **Time Complexity:** $O(b \log b + wh + a + n)$, where:
    *   $b$ is the number of exterior faces (or boundary cells) [S1][S3, unofficial].
    *   $wh$ is the number of pixels, representing the overhead for setting up and checking A-buffer lists [S1][S3, unofficial].
    *   $a$ is the projected area of external faces in pixels, representing the cost of scan conversion, extraction, and processing gap relations [S1][S3, unofficial].
    *   $n$ is the number of cells in the grid, corresponding to the number of relations across shared faces in the convex case [S1][S3, unofficial].
*   **Memory Complexity:** Substantial, proportional to the number of pixels and the average number of fragments per pixel due to linked list overhead [S2, unofficial].
*   **Performance:** Faster than other methods tried for general non-convex grids, such as pairwise occlusion tests ($O(b^2)$) or BSP-tree based approaches with significant preprocessing overhead [S1][S3, unofficial].
*   **Strengths:** Handles non-convex grids with gaps; avoids complex object-space geometric decomposition; ensures image correctness by aligning with hardware sampling rays [S1][S3, unofficial].
*   **Limitations:** High memory usage; not a true visibility sort (relies on pixel alignment); struggles with non-planar faces where rays re-enter the same cell [S1][S3, unofficial].

## Background
The A-buffer was introduced by Loren Carpenter to resolve visibility and aliasing problems using multiple fragments per pixel [S4, unofficial]. This method adapts the A-buffer concept to volume rendering on non-convex grids, specifically to extract relations for ray segments across gaps in curvilinear grids [S1][S3, unofficial]. It was developed as an alternative to $O(b^2)$ pairwise tests and BSP-tree methods with high preprocessing costs [S3, unofficial].

## Sources
[S1] Volume Rendering for Curvilinear and Unstructured Grids, https://www.sci.utah.edu/~csilva/papers/cgi2003.pdf, fetched 2026-10-27
[S2] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S3] Volume rendering for curvilinear and unstructured grids, https://www.researchgate.net/publication/4023713_Volume_rendering_for_curvilinear_and_unstructured_grids, fetched 2026-10-30 (unofficial)
[S4] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
