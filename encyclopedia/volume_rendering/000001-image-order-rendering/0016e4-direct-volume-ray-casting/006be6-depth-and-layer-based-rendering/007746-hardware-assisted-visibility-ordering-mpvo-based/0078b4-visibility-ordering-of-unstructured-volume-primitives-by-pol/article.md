# Visibility Ordering of Unstructured Volume Primitives by Polygon Drawing

Also called: Hardware-assisted sorting of unstructured grids, VSBUFFER, VSBUFFER Visibility Ordering with k-d Tree/Octree, Visibility Sorting Buffer

## Overview
This method determines the front-to-back visibility ordering of convex, volumetric polyhedra on arbitrary grid topologies by using hardware-assisted polygon drawing to generate cross-sections in a buffer (VSBUFFER), thereby avoiding the global sorting of primitives [S2]. It differs from sweep-plane methods that use cutting planes in object space to reduce the 3D problem to a 2D problem within each plane; instead, it obtains relevant intersection information directly via two specific rendering passes orthogonal to the viewing direction [S2].

## How it works
**Inputs:** A linear list of convex polyhedra, where each polyhedron is composed of triangles [S2]. Each primitive is assigned a unique integer ID [S2].
**Outputs:** A VSBUFFER containing the front-to-back ordered cross-sections of the primitives for each scanline, allowing direct volume integration without per-scanline sorting [S2].

**Assumptions:**
1. Polyhedra are convex and built from triangles stored in a linear list [S2].
2. Orthographic projection is used for the final image, ensuring all scanlines share the same viewing direction and sweep-plane orientation [S2].
3. Lighting, anti-aliasing, and standard depth buffering logic are disabled or modified to prevent rounding errors and averaging [S2].

**Data Structures:**
*   **Primitive List:** An array of primitives, each containing a unique ID [S2].
*   **VSBUFFER:** A 2D buffer where pixel values encode the primitive ID. For an RGB visual with 8 bits per channel, $2^{24}$ primitives can be coded [S2].

**Parameters:**
*   **Clipping Plane:** A plane in object space perpendicular to the viewing plane and parallel to the current scanline (the sweep-plane) [S2]. Its position corresponds to the current scanline's depth [S2].
*   **Viewing Direction:** Orthographic, parallel to the former screen y-axis (looking down onto the sweep-plane) [S2].

**Algorithm:**
1.  **Pre-processing:** Build a spatial tree (k-d tree or regular octree) where polygons are inserted at the deepest node that completely contains them [S2]. For a regular octree, the domain is equally partitioned [S2].
2.  **Tree Traversal:** For each scanline, traverse the tree and check for intersection between the scanline and the bounding box of each node [S2].
3.  **Polygon Collection:** If a node's bounding box intersects the scanline, draw all polygons stored at that node into the VSBUFFER [S2].
4.  **Pass 1 (Back-Facing/Behind):** Temporarily change viewing parameters to an orthographic projection perpendicular to the sweep-plane [S2]. The observer looks down onto the sweep-plane with the viewing direction parallel to the former screen y-axis [S2]. Clip everything away that is in front of the clipping plane (set to the sweep-plane orientation) [S2]. Draw only back-facing polygons of the convex polyhedra [S2]. Set depth test to less, so objects behind the clipping plane nearest to the plane are visible [S2].
5.  **Pass 2 (Front-Facing/Front):** Reverse the normal of the clipping plane [S2]. Clip everything behind the plane [S2]. Draw only front-facing polygons [S2]. Set depth test to greater, so objects in front of the plane closest to it are drawn [S2].
6.  **Encoding:** The unique ID of each primitive is encoded as the color value of the drawn pixels [S2].
7.  **Integration:** Traverse the VSBUFFER in front-to-back order and perform volume integration [S2]. The sorting of primitives within each scanline is avoided because the cross-sections are already in correct order [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_vsbuffer(primitives, spatial_tree, viewport_width, viewport_height, scanline_count):
    # VSBUFFER stores primitive IDs encoded as RGB color values
    # Resolution in x is fixed by viewport; y is adjusted based on grid bounding box [S2]
    # If resolution exceeds framebuffer extent, split VSBUFFER into distinct parts [S2]
    vsbuffer = [[0] * viewport_width for _ in range(viewport_height)]
    
    # Pre-processing: Build spatial tree (k-d tree or regular octree) where polygons are inserted at deepest containing node [S2]
    # For a regular octree, the domain is equally partitioned [S2]
    for scanline_idx in range(scanline_count):
        # Determine sweep-plane position for this scanline
        sweep_plane_y = get_scanline_depth(scanline_idx)  # Not given in the sources.
        view_direction = (0, -1, 0)  # Orthographic, parallel to former screen y-axis [S2]
        
        # Traverse tree and collect polygons intersecting the scanline's bounding boxes [S2]
        candidate_polygons = []
        for node in spatial_tree:
            if node.bounding_box.intersects_scanline(scanline_idx):
                candidate_polygons.extend(node.polygons)
                
        # Optimization: Compute facing of all primitives relative to sweep-plane orientation in advance [S2]
        for poly in candidate_polygons:
            poly.facing = 'back' if dot(poly.normal, view_direction) > 0 else 'front'
                
        # Pass 1: Back-facing polygons behind the sweep-plane [S2]
        # Avoid OpenGL clipping planes by adjusting ortho near/far values [S2]
        # Set projection to look down sweep-plane, near=sweep_plane_y, far=max_scene_depth [S2]
        # Set depth test to less [S2]
        # Disable lighting, flat shading, anti-aliasing [S2]
        for poly in candidate_polygons:
            if poly.facing == 'back':
                # Hardware rasterization draws poly into buffer with color=poly.id [S2]
                # Not given in the sources.
                pass
                
        # Pass 2: Front-facing polygons in front of the sweep-plane [S2]
        # Set projection to look down sweep-plane, near=min_scene_depth, far=sweep_plane_y [S2]
        # Set depth test to greater [S2]
        for poly in candidate_polygons:
            if poly.facing == 'front':
                # Hardware rasterization draws poly into buffer with color=poly.id [S2]
                # Not given in the sources.
                pass
                
    return vsbuffer
```

**Edge Cases and Pitfalls:**
*   **Rounding Errors:** Standard graphics libraries (e.g., OpenGL) may produce incorrect or empty results if standard front/back clipping planes are used due to floating-point rounding errors [S2].
*   **Clipping Plane Configuration:** Using the same front and back clipping plane simultaneously only shows the surrounding polygons of the cross-section, not the filled cross-section itself [S2].
*   **Primitive Count:** The number of primitives is limited by the color bit depth. With 8 bits per RGB channel, up to $2^{24}$ primitives can be uniquely coded [S2].
*   **Vertex Sharing:** If the same vertex is drawn twice for different triangles, color values may be incorrect. This is solved by skipping zero-ID points in the VSBUFFER and checking a list of already traversed IDs [S2].
*   **Resolution Limits:** Small objects may be missed if buffer resolution is not adapted to the smallest primitives. This is solved by adjusting the y-resolution and splitting buffers if necessary [S2].
*   **Discretization Error Correction:** At borders between objects, if a triangle overlaps a pixel column but is not drawn there, check direct neighbors in the VSBUFFER for intersection to correct the error [S2].
*   **Connectivity Optimization:** Store the last exit point and its barycentric coordinates. For the next cell, if it shares a face with the last cell and the ray left on that face, use the previous exit point as the new entry point, reducing numerical complexity by a factor of two [S2].
*   **Perspective Projection:** The method assumes orthographic projection. Perspective projections change sweep-plane orientation per scanline, which complicates the process, though the text notes it can be handled by modifying the projection matrix and applying a 90-degree rotation around the screen x-axis [S2].
*   **Buffer Management:** Use the SGIX_pbuffer extension for the VSBUFFER to avoid destroying back buffer contents and overlay issues, and lock the p-buffer exclusively [S2].

## Operating characteristics
*   **Complexity:** The sorting complexity is reduced because the cross-sections are obtained in the correct order by the hardware, avoiding the need to sort primitives within each scanline [S2].
*   **Strengths:** It efficiently uses hardware-assisted polygon drawing. It allows rendering of arbitrary scattered, convex polyhedra without requiring connectivity information [S2].
*   **Limitations:** It does not optimize the integration process itself, only the sorting and intersection determination [S2]. It is limited by the color buffer's ability to encode primitive IDs and by resolution limits for small objects [S2].
*   **Performance:** On a Silicon Graphics Indigo2 IMPACT (250 Mhz R4400) with a 450x450 image: ell64 (44689 tetra, 954317 drawn) took 46.9s total (9.2s GrOps, 36.6s Int); fedata (99306 tetra, 1498032 drawn) took 56.0s total (12.4s GrOps, 42.1s Int); bluntfin (224874 tetra, 2102153 drawn) took 61.6s total (16.3s GrOps, 42.3s Int) [S2].
*   **Memory Overhead:** For the bluntfin dataset with a tree depth of 5, the memory overhead was 2.6 MB and tree building time was 1.4 minutes [S2].

## Background
*   **Origin:** The method was proposed in 1997 by Westermann and Ertl [S2].
*   **History:** It builds on the sweep-plane approach introduced by Upson et al. (V-Buffer) [S2]. It differs from Giertsen, Silva, Wilhelms, and Yagel, who use cutting planes in object space to reduce the 3D problem to a 2D problem within each plane [S2].
*   **Usage:** Direct volume rendering of convex, voluminous polyhedra on arbitrary grid topologies [S2].

## Sources
[S1] A Hardware-Assisted Visibility-Ordering Algorithm With Applications To Volume Rendering, https://doi.org/10.2312/vissym/vissym01/235-242, fetched 2026-10-24
[S2] The VSBUFFER: Visibility Ordering of Unstructured Volume ..., https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/1997/vis97.pdf, fetched 2026-10-29
