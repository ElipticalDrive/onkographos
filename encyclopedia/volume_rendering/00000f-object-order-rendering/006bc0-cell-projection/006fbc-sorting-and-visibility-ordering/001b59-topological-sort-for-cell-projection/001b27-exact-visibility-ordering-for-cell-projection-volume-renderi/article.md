# Exact Visibility Ordering for Cell Projection Volume Rendering (SXMPVO)

Also called: Scanning Exact Meshed Polyhedra Visibility Ordering, SXMPVO algorithm

## Overview
SXMPVO is an algorithm that computes image-precision visibility ordering for volume rendering of unstructured meshes by scan-converting exterior faces into an A-Buffer to determine occlusion relations (Pseudoneighbor or PN relations) between cells, rather than computing object-precision ray shooting queries [S1][S6, unofficial]. It guarantees correct visibility order for a particular image resolution by using image-precision scan conversion rather than strict object-space visibility ordering [S1][S2, unofficial][S3, unofficial]. It sets itself apart from its parent [Topological Sort for Cell Projection](999-topological-sort-for-cell-projection.md) and sibling [XMPVO](1363-xmpvo.md) by replacing expensive object-precision ray shooting with efficient scan conversion, achieving "image-space correctness" where the rendering resolution matches the ordering resolution [S1][S5, unofficial]. Unlike [BSP-XMPVO](1160-bsp-xmpvo.md), it avoids BSP tree construction and exact arithmetic, making it simpler and faster for general acyclic meshes [S1][S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An unstructured mesh (tetrahedral, hexahedral, or "zoo" mesh) consisting of $n$ cells. The mesh must be acyclic. Cells may have nonplanar surfaces provided their edges do not project to crossing lines ("bow tie" projections) [S1][S5, unofficial].
*   **Output:** A total ordering sequence of cells $b = c_{im} < c_{im-1} < \dots < c_{i1} < c_{i0} = a$, where $b$ comes before $a$ in the sorted sequence (back-to-front) [S5, unofficial].

**Data Structures:**
1.  **MPVO Structures:** Standard adjacency graph, cell vertices, plane equation coefficients, arrows on shared faces, and a sink cell flag per cell. Storage: $4f + 14n$ words, where $f$ is the number of interior faces ($O(n)$) [S5, unofficial][S6, unofficial].
2.  **Exterior Face List:** A list holding a record for each exterior face. Each record contains: pointer to the face, pointer to the owning cell, face centroid, and next pointer. Storage: $O(b)$ words, where $b$ is the number of exterior cells [S5, unofficial][S6, unofficial].
3.  **A-Buffer:** Implemented as an array of pixel (PIX) lists, one per pixel in the screen image ($w \times h$).
    *   **PIX Entry:** Contains: distance $z$ from the screen to the intersection point where the ray through pixel $p$ intersects face $f$, pointer to face $f$, and next pointer for the PIX list. Storage: $O(wh + a)$ words, where $a$ is the total projected area (number of pixels scanned) [S5, unofficial][S6, unofficial].
4.  **PN List:** Every cell has a PN list pointer (initially NULL). The PN list for a cell contains all exterior cells it occludes (its dependencies).
    *   **PN Entry:** Contains: cell number of the occluded cell, and next pointer. Storage: $O(a)$ words for entries, plus $O(n)$ words for head pointers [S5, unofficial][S6, unofficial].

**Algorithm Steps:**

1.  **Phase I: Create Partial Ordering (Interior)** [S6, unofficial]
    *   Traverse all cells to mark arrows on shared faces exactly as in MPVO Phase I, determining "behind" relations for adjacent cells [S1][S5, unofficial].
    *   Set a `sink_cell` flag in each cell to true or false based on the arrows [S1][S5, unofficial].
    *   Complexity: $O(n)$ [S5, unofficial][S6, unofficial].

2.  **Phase II: Sort Exterior Faces**
    *   Create the exterior face list.
    *   Sort the exterior faces by increasing distance from the screen to the face's centroid [S1][S5, unofficial].
    *   Complexity: $O(b \log b)$ [S5, unofficial][S6, unofficial].

3.  **Phase III: Scan Faces and Add Dependencies** [S5, unofficial]
    *   Create the A-Buffer (array of PIX lists) [S1].
    *   Remove exterior faces from the sorted queue one at a time [S6, unofficial].
    *   Scan-convert the interior of each exterior face $f$ in 3D (sampling at pixel centers) [S1][S5, unofficial].
    *   For each pixel $p$ of face $f$ enumerated by scan conversion:
        *   Create a PIX entry with $z$ (distance to intersection), pointer to $f$, and next pointer [S6, unofficial].
        *   Insert the PIX entry into the PIX list for pixel $p$ in the A-Buffer in order of decreasing $z$ [S1].
    *   After rasterizing all exterior faces, process each PIX list:
        *   Discard the first entry of every PIX list (the back-facing face where the ray exits the mesh for the last time, which has no matching front-facing face behind it) [S1][S5, unofficial][S6, unofficial].
        *   If the viewpoint is outside the mesh, also discard the last entry (the face where the ray enters the mesh for the first time) [S1][S5, unofficial].
    *   Traverse the remaining PIX lists to discover Pseudoneighbor (PN) relations:
        *   Between each consecutive front-facing/back-facing face pair on the PIX list, there is a "ray-gap" [S5, unofficial].
        *   The two cells whose faces make up this pair are pseudoneighbors (PNs) [S5, unofficial].
        *   The cell contributing the back-facing face is the **occluding PN** [S1].
        *   The other cell (contributing the front-facing face) is the **occluded PN** [S1][S5, unofficial][S6, unofficial].
        *   Add a PN entry (cell number of occluded PN) to the PN list of the occluding PN [S1][S5, unofficial].
        *   Set the `sink_cell` flag of the occluded PN to false [S5, unofficial].
        *   **Duplicate Handling:** To prevent duplicate entries in PN lists, scanning costs could be $O(b^2)$ per list, but keeping PN lists sorted reduces searching to $O(\log b)$ and insertion to $O(b \log b)$. In practice, coherence and moving duplicates to the head of the list reduce this to $O(1)$ [S1][S5, unofficial][S6, unofficial].
    *   Complexity: $O(wh + a)$ for most data sets [S5, unofficial][S6, unofficial].

4.  **Phase IV: Depth First Search (DFS)**
    *   Examine each cell to identify those still marked as sink cells (cells with no outbound arrows AND not an occluded PN) [S1][S5, unofficial][S6, unofficial].
    *   Execute a Depth First Search (DFS) on the directed graph to determine the final visibility order [S1].
    *   Traverse each edge in the directed graph twice [S1].
    *   **Modification:** Occluded neighbors (cells on the PN list of cell $c$) are now eligible neighbors of $c$ in the recursive DFS step [S5, unofficial].
    *   Complexity: $O(n + a)$ [S5, unofficial][S6, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sxmpvo(mesh, image_width, image_height, viewpoint, viewpoint_outside):
    cells = mesh.cells
    cells_by_id = {c.id: c for c in cells}
    for cell in cells:
        cell.sink_flag = True
        cell.pn_list_head = None
        cell.outbound_neighbors = []
        
    # Phase I: Mark arrows on shared faces (MPVO Phase I)
    for cell in cells:
        for face in cell.faces:
            if face.is_shared:
                neighbor = face.other_cell(cell)
                view_dir = normalize(viewpoint - face.centroid)
                if dot(face.normal, view_dir) > 0:
                    cell.outbound_neighbors.append(neighbor)
                    neighbor.sink_flag = False
                    
    # Phase II: Sort Exterior Faces
    exterior_faces = [f for f in mesh.faces if not f.is_shared]
    exterior_faces.sort(key=lambda f: distance(viewpoint, f.centroid))
    
    # Create A-Buffer
    a_buffer = [[] for _ in range(image_width * image_height)]
    
    # Phase III: Scan Faces and Add Dependencies
    for face in exterior_faces:
        # [G] Standard scan conversion to get pixels_covered
        pixels_covered = [] 
        for p in pixels_covered:
            z = distance(viewpoint, p.intersection_point)
            pix_entry = {'z': z, 'face': face, 'next': None}
            pix_list = a_buffer[p.index]
            # Insert in decreasing z order using insertion sort
            inserted = False
            prev = None
            curr = pix_list[0] if pix_list else None
            while curr:
                if curr['z'] < z:
                    if prev:
                        prev['next'] = pix_entry
                        pix_entry['next'] = curr
                    else:
                        pix_list.insert(0, pix_entry)
                    inserted = True
                    break
                prev = curr
                curr = curr['next']
            if not inserted:
                if prev:
                    prev['next'] = pix_entry
                else:
                    pix_list.insert(0, pix_entry)
            
    for pix_list in a_buffer:
        if not pix_list:
            continue
        # Discard first entry (back-facing face exiting mesh last)
        pix_list.pop(0)
        if viewpoint_outside and pix_list:
            # Discard last entry (face entering mesh first)
            pix_list.pop()
            
        for i in range(len(pix_list) - 1):
            entry1 = pix_list[i]
            entry2 = pix_list[i+1]
            # [G] Check face orientation relative to view direction
            if is_back_face(entry1.face, viewpoint) and is_front_face(entry2.face, viewpoint):
                occluding_cell = entry1.face.cell
                occluded_cell = entry2.face.cell
                add_pn_relation(occluding_cell, occluded_cell)
                occluded_cell.sink_flag = False
                
    # Phase IV: DFS
    sink_cells = [c for c in cells if c.sink_flag]
    sorted_order = []
    for sink in sink_cells:
        if not sink.visited:
            dfs(sink, sorted_order, cells_by_id)
            
    return sorted_order[::-1]

def is_back_face(face, viewpoint):
    view_dir = normalize(viewpoint - face.centroid)
    return dot(face.normal, view_dir) <= 0

def is_front_face(face, viewpoint):
    view_dir = normalize(viewpoint - face.centroid)
    return dot(face.normal, view_dir) > 0

def add_pn_relation(occluding_cell, occluded_cell):
    current = occluding_cell.pn_list_head
    while current:
        if current.cell_id == occluded_cell.id:
            if current != occluding_cell.pn_list_head:
                # Move to head to exploit coherence
                prev = None
                temp = occluding_cell.pn_list_head
                while temp != current:
                    prev = temp
                    temp = temp.next
                if prev:
                    prev.next = current.next
                else:
                    occluding_cell.pn_list_head = current.next
                current.next = occluding_cell.pn_list_head
                occluding_cell.pn_list_head = current
            return
        current = current.next
    new_entry = {'cell_id': occluded_cell.id, 'next': occluding_cell.pn_list_head}
    occluding_cell.pn_list_head = new_entry

def dfs(cell, order, cells_by_id):
    cell.visited = True
    order.append(cell)
    for neighbor in cell.outbound_neighbors:
        if not neighbor.visited:
            dfs(neighbor, order, cells_by_id)
    current_pn = cell.pn_list_head
    while current_pn:
        occluded_id = current_pn.cell_id
        occluded_cell = cells_by_id[occluded_id]
        if not occluded_cell.visited:
            dfs(occluded_cell, order, cells_by_id)
        current_pn = current_pn.next
```

## Subtopics

### [BSP-XMPVO](1160-bsp-xmpvo.md)
Combines BSP tree of exterior faces with MPVO adjacency to handle non-convex meshes. Chosen when object-precision exactness is required or when scan-conversion is insufficient, but at the cost of higher complexity and memory.

### [SXMPVO Total Ordering (Phase II Modification)](5894-sxmpvo-total-ordering-phase-ii-modification.md)
Completes SXMPVO by generating a global topological sort using Pseudo-Neighbor relations derived from image-space occlusion. Chosen when a strict total order is needed for rendering pipelines that require it.

## Operating characteristics
**Time Complexity:**
*   Overall: $O(wh + a + n)$ for most data sets, where $w, h$ are image dimensions, $a$ is the projected area (pixels scanned), and $n$ is the number of cells [S1][S5, unofficial][S6, unofficial].
*   Expected cost: $O(wh(\hat{d}_e + 1) + n)$, where $\hat{d}_e$ is the average depth complexity of exterior faces [S1][S5, unofficial].
*   Phase I: $O(n)$ [S5, unofficial].
*   Phase II: $O(b \log b)$ [S5, unofficial].
*   Phase III: $O(wh + a)$ [S5, unofficial].
*   Phase IV: $O(n + a)$ [S5, unofficial].

**Memory Complexity:**
*   MPVO structures: $4f + 14n$ words ($O(n)$) [S1].
*   A-Buffer: $O(wh + a)$ words [S1].
*   PN Lists: $O(a)$ words for entries, $O(n)$ for head pointers [S1].
*   Exterior Face List: $O(b)$ words [S1].
*   Total overhead over MPVO is modest. For helix3.5 (3.57M cells, 375x450 image), SXMPVO uses 367 MB vs MPVONC's 347.4 MB [S1][S6, unofficial].

**Performance:**
*   On a 250 MHz MIPS R10000: 0.32s for 187,395 cells; 10.85s for 4,500,000 cells [S1].
*   On a 2.53 GHz Pentium 4: 500K-600K tetrahedra per second for a 1,050,000 pixel image [S1].
*   Faster than all published exact visibility ordering algorithms in object or image space [S1].
*   Slower than MPVONC but generates exact images at comparable speed for datasets >100,000 cells [S6, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Simpler and more stable than extending MPVO to exact object-space ordering [S2, unofficial][S3, unofficial]. No extra preprocessing compared to MPVO [S6, unofficial]. Handles nonconvex boundaries, disconnected meshes, and mixed cell types (zoo meshes) [S1]. Faster than BSP-XMPVO [S1].
*   **Limitations:** Requires the mesh to be acyclic [S1]. Sorting errors may occur for "tiny cells" (not projecting to any pixel) if antialiasing via splatting is used, as the behind relation is only guaranteed across continuous adjacent cells or sampled ray-gaps [S1]. Image-space correctness is tied to the rendering resolution [S5, unofficial].

## Background
SXMPVO was introduced to address the failure of MPVO on nonconvex meshes, where ray-gaps between cells cause incorrect ordering [S5, unofficial]. It was developed as a more stable and simple alternative to conceptually extending MPVO with strict object-space visibility ordering [S2, unofficial][S3, unofficial]. It improves upon XMPVO by using image-precision ray shooting via scan conversion and an A-Buffer, rather than object-precision queries [S1]. It is used in volume rendering systems for unstructured grids, specifically tetrahedral and zoo meshes [S1][S5, unofficial].

## Sources
[S1] Image-space visibility ordering for cell projection volume rendering of unstructured data, https://doi.org/10.1109/tvcg.2004.45, fetched 2026-10-25
[S2] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S3] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S4] (PDF) Tetrahedral projection using vertex shaders - ResearchGate, https://www.researchgate.net/publication/221247894_Tetrahedral_projection_using_vertex_shaders, fetched 2026-10-28 (unofficial)
[S5] (PDF) Image-space visibility ordering for cell projection volume ..., https://www.researchgate.net/publication/8193687_Image-space_visibility_ordering_for_cell_projection_volume_rendering_of_unstructured_data, fetched 2026-10-29 (unofficial)
[S6] PDF 0078-0903-2 1..13, https://sci.utah.edu/~csilva/papers/tvcg2004cr.pdf, fetched 2026-10-28 (unofficial)
