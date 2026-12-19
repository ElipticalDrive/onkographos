# Largest Contour Segmentation


## Overview
Largest Contour Segmentation is a region-growing technique that extracts maximal contours containing exactly one local maximum, primarily used for detecting structures like cell organelles where peaks are more important than specific isovalues [S1]. It differs from general flexible isosurfaces by constraining each contour to a single local maximum, and from the original definition by Manders et al. by generating smaller surfaces if the isosurface splits before joining another surface [S1].

## How it works
**Inputs:** A scalar field $f$ defined on a discrete grid, and a pre-computed contour tree of the field [S1].
**Outputs:** A set of disjoint isosurfaces, each enclosing exactly one local maximum [S1].

**Data Structures:**
*   **Scalar Field:** A 3D grid of scalar values [S1].
*   **Contour Tree:** A graph structure representing the topological evolution of contours as the isovalue varies, composed of superarcs and supernodes [S1].
*   **Local Maxima:** Identified peaks in the scalar field [S1].
*   **Display Lists:** Each extracted contour is stored in a separate display list for efficient rendering [S1].

**Steps:**
1.  **Identify Local Maxima:** Locate all local maxima in the scalar field [S1]. These serve as the seeds for the segmentation [S1].
2.  **Initialize Surfaces:** Enclose each local maximum in a small initial surface [S1]. This forms the basis for the region growing process [S1].
3.  **Region Growing:** Grow the surface independently from each local maximum [S1]. The growth proceeds by propagating along the isosurface [S1].
    *   The propagation is modified to strictly follow one surface per cell, rather than propagating to all adjacent cubes [S1].
    *   Growth terminates when a saddle point is detected [S1].
4.  **Handle Splitting:** If the surface developing downwards from a local maximum splits into two surfaces before joining another surface, the resulting local isosurface is smaller than the "largest contour" defined by Manders et al. [S1]. Otherwise, the surfaces are identical to the largest contour segmentation [S1].
5.  **Layout (Optional):** To visualize the contour tree in a contour spectrum, assign x-coordinates by taking the sum of the vertex coordinates in three dimensions: $x = x_v + y_v + z_v$ [S1]. Allow user adjustment of horizontal positions for clarity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def largest_contour_segmentation(grid, contour_tree):
    """
    Extracts maximal contours containing exactly one local maximum.
    grid: 3D list of scalar values with integer dimensions (Dx, Dy, Dz).
    contour_tree: Pre-computed tree structure mapping critical points to contours.
    Returns: list of surfaces, each a set of integer coordinate tuples.
    """
    # Step 1: Identify local maxima from the contour tree
    local_maxima = contour_tree.get_maxima()
    surfaces = []

    for peak in local_maxima:
        # Step 2: Initialize surface around the peak
        current_surface = {peak}
        frontier = [peak]
        visited = {peak}

        # Step 3: Region growing
        # Grow the surface until a saddle point is detected
        # Propagate strictly along one surface per cell
        while frontier:
            node = frontier.pop(0)
            
            # Check if current node is a saddle point
            if contour_tree.get_node_type(node) == 'saddle':
                break

            # Propagate to adjacent nodes in the contour tree
            for neighbor in contour_tree.get_adjacent(node):
                if neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append(neighbor)
                    current_surface.add(neighbor)

        # Step 4: Finalize surface
        # If the surface split, it remains smaller than Manders' largest contour
        # Otherwise, it matches the largest contour
        surfaces.append(current_surface)

    return surfaces
```

**Parameters:**
*   **Connectivity:** 6-connectivity is used for neighbor checks [G].
*   **User Adjustment:** Horizontal position of vertices can be adjusted for clarity in visualization [S1].

**Edge Cases and Pitfalls:**
*   **Splitting Surfaces:** If a surface splits before joining another, the resulting surface is smaller than the "largest contour" definition by Manders et al. [S1].
*   **Performance:** Frame rates depend on the number of contours and the complexity of the contour tree. Noisy sampled images have larger contour trees and longer path lengths, reducing performance [S1].
*   **Indexing:** Grid access must use integer indices to avoid type errors when coordinates are represented as floats [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:**
    *   Hardware: Dual 1 GHz Macintosh, 1 GB RAM, 64 MB GeForce video card, Mac OS X 10.1.5 [S1].
    *   3dhead (7,143,424 samples): Initial frame rate ~0.5 Hz, peak ~1.5 Hz after deleting surfaces [S1].
    *   3dknee (8,323,072 samples): Frame rate range 0.5 - 1.64 Hz [S1].
*   **Strengths:**
    *   Effective for detecting structures where peaks are more important than specific isovalues (e.g., cell organelles) [S1].
    *   Allows interactive manipulation of contours using display lists [S1].
*   **Limitations:**
    *   Performance can be low on large, noisy datasets with complex contour trees [S1].
    *   The method generates smaller surfaces than Manders' largest contour segmentation if splitting occurs [S1].
*   **When to Use:** When the goal is to isolate individual peaks and their immediate surrounding structures, and when the topological relationship of contours is important [S1].
*   **When Not to Use:** When specific isovalues are more important than peaks, or when the "largest possible" contour around a peak is required regardless of splitting [S1].

## Background
*   **Origin:** The technique is based on the work of Manders et al., who used largest contour segmentation to detect organelles in individual cells [S1].
*   **Development:** It is presented as a special case of flexible isosurfaces in the context of exploratory visualization using topology [S1].
*   **Applications:** Cell biology (detecting organelles), and other fields where peaks are significant features [S1].

## Sources
[S1] Path Seeds and Flexible Isosurfaces Using Topology for Exploratory Visualization, https://doi.org/10.2312/vissym/vissym03/049-058, fetched 2026-10-30
