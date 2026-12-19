# Per-Pixel Sorting (General Variant)

Also called: Wilhelms et al. Per-Pixel Sort, Wilhelms et al. Sorting

## Overview
Per-Pixel Sorting (General Variant) is an image-space visibility ordering method that sorts all cell faces projecting onto a specific pixel at render time, just prior to compositing [S2, unofficial]. Unlike its parent [Topological Sort for Cell Projection](999-topological-sort-for-cell-projection.md), which attempts to establish a global or local object-space ordering, this method handles visibility cycles gracefully by ensuring a valid sort exists for each pixel center even if no global sort exists for the cells [S2, unofficial]. It differs from [Exact Visibility Ordering for Cell Projection Volume Rendering (SXMPVO)](944-exact-visibility-ordering-for-cell-projection-volume-renderi.md) by sorting *all* faces (including interior ones) rather than just exterior faces, and from [Mammen's Technique](1279-mammen-s-technique.md) by utilizing scan-line-like bucket structures rather than simple linked lists [S2, unofficial][S3, unofficial].

## How it works
The method adapts techniques from scan-line visible surface algorithms to the per-pixel domain [S1][S3, unofficial]. It processes the image plane by iterating through pixels (typically in scan-line order) and maintains data structures to track the depth ordering of all cell faces intersecting the current pixel's view ray [S3, unofficial].

### Inputs and Outputs
*   **Input:** A set of convex polyhedral cells defining the volume [S2, unofficial].
*   **Output:** For each pixel, a sorted list of cell faces in back-to-front order, ready for volume compositing [S3, unofficial].

### Data Structures
The algorithm uses four primary data structures to manage the spatial and depth relationships of faces [S1][S3, unofficial]:

1.  **Y-Buckets:** A list of lists indexed by scan line (y-coordinate) [S1][S3, unofficial]. Each bucket contains the faces that first cross that specific scan line [S1][S3, unofficial].
2.  **Active List:** A collection of faces that overlap the current scan line [S1][S3, unofficial]. Faces are added to this list when they enter the current scan line (via Y-Buckets) and removed when they exit [S1][S3, unofficial].
3.  **X-Buckets:** A list of lists indexed by pixel column (x-coordinate) within the current scan line [S1][S3, unofficial]. Each bucket contains the faces from the Active List that cover the first pixel of that column [S1][S3, unofficial].
4.  **Z-Sorted List:** A list of faces at the current pixel, sorted by their depth ($z$) value [S1][S3, unofficial]. This list is updated incrementally as the pixel moves or as new faces enter the pixel's coverage [S1][S3, unofficial].

### Steps
1.  **Initialization:** Initialize empty Y-Buckets, Active List, X-Buckets, and Z-Sorted List [G].
2.  **Scan Line Loop:** Iterate through each scan line $y$ from top to bottom [G].
    *   **Update Active List:**
        *   For each face in the Y-Bucket for the current $y$, add the face to the Active List [S1][S3, unofficial].
        *   Remove faces from the Active List that no longer overlap the current scan line $y$ [S1][S3, unofficial].
    *   **Pixel Loop:** Iterate through each pixel $x$ in the current scan line [G].
        *   **Update X-Buckets:**
            *   For each face in the Active List, determine if it covers the current pixel $x$ [S1][S3, unofficial].
            *   If a face covers the first pixel of column $x$ (or enters the column), add it to the X-Bucket for $x$ [S1][S3, unofficial].
            *   Remove faces from the X-Bucket for $x$ that no longer cover the current pixel $x$ [S1][S3, unofficial].
        *   **Update Z-Sorted List:**
            *   Retrieve the faces from the X-Bucket for $x$ [S1][S3, unofficial].
            *   Calculate the depth $z$ of each face at the center of the current pixel $(x, y)$ [G].
            *   Insert these faces into the Z-Sorted List, maintaining a back-to-front order [S1][S3, unofficial].
            *   Because multiple overlapping meshes are handled, $z$-values must be updated and resorted (or the sort correctness rechecked) at each new pixel [S1][S3, unofficial]. The algorithm takes partial advantage of coherence in $x$ (by updating the sort incrementally from the previous pixel) but not in $y$ [S1][S3, unofficial].
        *   **Compositing:**
            *   Iterate through the Z-Sorted List from front to back [G].
            *   Composite the volume data associated with each face [S2, unofficial].
            *   Discard or reject faces that are fully occluded by front faces (if applicable) [S3, unofficial].

### Formulas
*   **Depth Calculation:** For a face $F$ and pixel $(x, y)$, the depth $z$ is calculated by intersecting the view ray with the plane of the face [G]. If the face is defined by vertices $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$, the plane equation is $\mathbf{n} \cdot (\mathbf{p} - \mathbf{v}_1) = 0$, where $\mathbf{n}$ is the normal. The intersection $z$ is derived from the ray equation $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].
*   **Sorting Criterion:** Faces are sorted such that $z_i < z_j$ implies face $i$ is in front of face $j$ [G].

### Parameters
*   **Scan Line Order:** Typically top-to-bottom [G].
*   **Pixel Order:** Typically left-to-right [G].
*   **Tie-Breaking:** Not specified in sources [G]. In practice, a consistent tie-breaking rule (e.g., face ID) is required to ensure deterministic sorting [G].

### Edge Cases and Pitfalls
*   **Visibility Cycles:** The method handles visibility cycles gracefully because a sort always exists for each pixel center, even if no global sort exists [S2, unofficial].
*   **Performance:** The algorithm spends significant effort on per-pixel sorting because it processes all faces, not just exterior ones. In most meshes, exterior faces are a small fraction of the total [S2, unofficial].
*   **Coherence:** The method takes partial advantage of coherence in $x$ (incremental update) but not in $y$ [S1][S3, unofficial].
*   **Memory:** Requires substantial memory proportional to the projected area of *all* faces in the mesh, not just the boundary [S3, unofficial].

## Subtopics

### [Mammen's Technique](1279-mammen-s-technique.md)
An image-space technique that rasterizes all objects into per-pixel linked lists of fragments, storing depth for each fragment to sort them after rasterization. It operates on pixel fragments instead of object fragments, allowing objects to be rasterized in any order. It differs from the General Variant by not using scan-line buckets and by sorting all visible fragments independently at each pixel.

### [Nearly-Sorted Object-Space Visibility Ordering](3983-nearly-sorted-object-space-visibility-ordering.md)
A relaxation of exact visibility sorting where primitives are ordered such that rasterized fragments are at most $k$ positions out of order. It differs from the General Variant by performing the initial ordering in object space rather than per-pixel.

### [Prioritized-Layered Projection (PLP)](9043-prioritized-layered-projection-plp.md)
An approximate, from-point, object-space visibility algorithm designed for large datasets with minimal preprocessing. It differs from the General Variant by using heuristics to estimate cell visibility likelihood rather than sorting all faces.

## Operating characteristics
*   **Time Complexity:** The algorithm performs a sort at each pixel. With $N$ faces and $P$ pixels, the complexity is roughly $O(P \cdot N)$ in the worst case, but can be optimized using the bucket structures [G]. The incremental update in $x$ reduces the cost per pixel compared to a full sort from scratch [S1][S3, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the projected area of all faces in pixels [S3, unofficial]. This is significantly higher than methods that only track exterior faces (like SXMPVO) [S2, unofficial].
*   **Strengths:** Handles visibility cycles gracefully; simple to implement using standard scan-line techniques; no preprocessing required [S2, unofficial][G].
*   **Limitations:** High memory usage; slow for large meshes due to sorting all faces; no coherence in $y$; software implementations do more work than hardware proposals (like R-Buffer) by repeating sorts from scratch or incrementally updating less efficiently [S3, unofficial].
*   **When to Use:** Suitable for scenes with visibility cycles where a global sort is impossible, and memory is not a constraint [S2, unofficial]. Not recommended for very large meshes or real-time applications with strict memory budgets [S3, unofficial].

## Background
The method was proposed by Wilhelms et al. [S1][S3, unofficial]. It is based on techniques similar to scan-line visible surface algorithms [S1][S3, unofficial]. The approach is distinct from hardware proposals like the R-Buffer by Wittenbrink, which aimed to implement a similar concept in hardware to avoid multiple passes [S3, unofficial]. The method is often compared to Mammen's Technique, which also sorts per-pixel but uses a different data structure (linked lists) [S3, unofficial].

## Sources
[S1] Image-space visibility ordering for cell projection volume rendering of unstructured data, https://doi.org/10.1109/tvcg.2004.45, fetched 2026-10-25
[S2] (PDF) Image-space visibility ordering for cell projection volume ..., https://www.researchgate.net/publication/8193687_Image-space_visibility_ordering_for_cell_projection_volume_rendering_of_unstructured_data, fetched 2026-10-29 (unofficial)
[S3] PDF 0078-0903-2 1..13, https://sci.utah.edu/~csilva/papers/tvcg2004cr.pdf, fetched 2026-10-28 (unofficial)
