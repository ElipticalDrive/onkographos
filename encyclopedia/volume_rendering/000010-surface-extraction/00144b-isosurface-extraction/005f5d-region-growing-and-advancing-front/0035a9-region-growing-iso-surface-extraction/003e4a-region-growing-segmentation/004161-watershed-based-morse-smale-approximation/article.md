# Watershed-based Morse-Smale Approximation

Also called: MS complex segmentation, Morse-Smale Complex Segmentation, Morse-Smale complex approximation, Morse-Smale complex approximation via watershed segmentation, Watershed segmentation for Morse-Smale complex, flow-based analysis for protein surface segmentation

## Overview
This method approximates the discrete Morse-Smale complex of a scalar field by intersecting watershed segmentations of the field and its complement, thereby avoiding the computationally expensive explicit extraction of critical points [S1, unofficial]. It partitions a surface into monotonic regions based on a scalar function (e.g., atomic density), enabling the segmentation of features like protrusions and cavities in protein surfaces [S2, unofficial]. Unlike sibling methods that rely on explicit critical point detection or graph cuts, this approach leverages the topological duality between a function and its inverse to define the complex structure implicitly through flow-based segmentation [S1, unofficial].

## How it works
**Inputs:**
1. Normalized discrete scalar field $f$ defined on a domain (e.g., a tessellated boundary mesh) [S1, unofficial].
2. Domain surface geometry [S2, unofficial].

**Outputs:**
1. Approximation of the discrete Morse-Smale complex as a partition into monotonic regions [S1, unofficial].
2. Boundaries of peaks and valleys (protrusions and cavities) [S2, unofficial].

**Data Structures:**
*   **Scalar Field $f$:** Maps vertices or cells to scalar values (e.g., atomic density) [S2, unofficial].
*   **Watershed Segmentation:** Partitions the domain into basins of attraction for local minima or maxima [S1, unofficial].
*   **MS Complex Cell:** Contains points that flow towards a fixed minimum/maximum pair via steepest descent/ascent paths [S2, unofficial].

**Steps:**
1.  **Pre-processing:** Ensure $f$ satisfies the conditions of a Morse function, as the approximation is valid only if $f$ is a Morse function, which does not generally hold for discrete scalar fields [S1, unofficial]. Suitable pre-processing techniques enforce this condition [S1, unofficial]. [G] In practice, this involves adding small random noise to break ties and ensure distinct critical points.
2.  **Watershed on $f$:** Perform watershed segmentation on the normalized discrete scalar field $f$ [S1, unofficial].
3.  **Watershed on $1-f$:** Construct the inverted field $g = 1 - f$ and perform watershed segmentation on it [S1, unofficial].
4.  **Intersection:** Compute the intersection of the two resulting watershed segmentations to approximate the discrete Morse-Smale complex [S1, unofficial]. Each cell in the resulting complex consists of points that flow towards a fixed minimum/maximum pair via paths of steepest descent/ascent [S2, unofficial].
5.  **Boundary Extraction:** Compute paths connecting saddles within each cell of the MS complex [S2, unofficial].
6.  **Segmentation:** Use the collective paths connecting saddles to form boundaries of peaks and valleys, resulting in the segmentation [S2, unofficial].

**Formulas:**
*   **Descending Manifold:** The descending manifold of a maximum $m$ consists of all points $p$ such that the steepest-ascent path beginning at $p$ terminates at $m$ [S2, unofficial].
*   **Ascending Manifold:** Steepest-descent paths beginning at all points associated with a minimum terminate at the minimum [S2, unofficial].
*   **MS Cell:** A cell in the MS complex partition consists of points that flow towards a fixed minimum/maximum pair via paths of steepest descent/ascent [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq

def watershed_ms_approximation(surface_mesh, scalar_field):
    """
    Approximates the Morse-Smale complex using watershed segmentation.
    Args:
        surface_mesh: Dict mapping vertex to list of neighbors.
        scalar_field: Dict mapping vertex to scalar value f(v).
    Returns:
        ms_complex: Dict mapping vertex to (min_basin_id, max_basin_id).
        boundaries: List of vertex sequences forming boundaries.
    """
    # Step 1: Pre-processing [G] Add small random perturbation to break degeneracies
    perturbed_field = {v: scalar_field[v] + (hash(v) % 1000) * 1e-6 for v in surface_mesh}
    
    # Step 2: Watershed on f
    basins_min = priority_flood_watershed(perturbed_field, surface_mesh)
    
    # Step 3: Watershed on 1-f
    inverted_field = {v: 1.0 - perturbed_field[v] for v in surface_mesh}
    basins_max = priority_flood_watershed(inverted_field, surface_mesh)
    
    # Step 4: Intersection
    ms_complex = {v: (basins_min[v], basins_max[v]) for v in surface_mesh}
    
    # Step 5 & 6: Boundary Extraction & Segmentation [G] Sources do not specify exact saddle path tracing algorithm.
    # Standard approach: identify saddle vertices (neighbors with higher and lower values),
    # trace gradient flow to connect them, and collect paths.
    boundaries = []
    for v in surface_mesh:
        neighbors = surface_mesh[v]
        if any(perturbed_field[n] > perturbed_field[v] for n in neighbors) and \
           any(perturbed_field[n] < perturbed_field[v] for n in neighbors):
            path = trace_gradient_path(v, perturbed_field, surface_mesh)
            boundaries.append(path)
            
    return ms_complex, boundaries

def priority_flood_watershed(field, mesh):
    """
    Standard priority-flood watershed segmentation [G].
    Returns map from vertex to basin ID (local minimum index).
    """
    basins = {}
    pq = []
    for v in mesh:
        heapq.heappush(pq, (field[v], v))
    while pq:
        val, v = heapq.heappop(pq)
        if v in basins:
            continue
        lowest_neighbor_basin = None
        for n in mesh[v]:
            if n in basins:
                if lowest_neighbor_basin is None or basins[n] < lowest_neighbor_basin:
                    lowest_neighbor_basin = basins[n]
        basins[v] = lowest_neighbor_basin if lowest_neighbor_basin is not None else v
    return basins

def trace_gradient_path(start_v, field, mesh):
    """
    Traces steepest descent path from a saddle vertex [G].
    """
    path = [start_v]
    current = start_v
    while True:
        neighbors = mesh[current]
        steepest = None
        min_val = float('inf')
        for n in neighbors:
            if field[n] < min_val:
                min_val = field[n]
                steepest = n
        if steepest is None or steepest == current:
            break
        path.append(steepest)
        current = steepest
    return path
```

**Parameters:**
*   **Noise Scale ($\epsilon$):** Small value for pre-processing perturbation. Not given in the sources.
*   **Field Normalization:** The field $f$ should be normalized, typically to $[0, 1]$ or similar, before inversion $1-f$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-Morse Functions:** The approximation is invalid if $f$ is not a Morse function; discrete scalar fields often have degenerate critical points [S1, unofficial].
*   **Closed Trajectories:** Detection and extraction of closed trajectories in flow fields is a major challenge [S1, unofficial].
*   **Boundary Approximation:** Separation and attachment lines are commonly extracted on cell-wise projections of the field on the tessellated boundary mesh, approximated by segments created from intersections of these lines with edges of boundary mesh elements [S1, unofficial].

## Subtopics

### Valley Cell Construction
Focuses on constructing specific cells (valleys) within the MS complex. It differs by targeting specific topological features rather than the full complex intersection. [Valley Cell Construction](9747-valley-cell-construction.md)

### Graph-based Isosurface Segmentation (Min-Cut)
Uses graph cuts to segment isosurfaces. It differs by optimizing a global energy function rather than relying on flow-based watershed intersection. [Graph-based Isosurface Segmentation (Min-Cut)](9748-graph-based-isosurface-segmentation-min-cut.md)

### Restricted Region Growing
Grows regions under strict constraints. It differs by not using the dual watershed approach for topological approximation. [Restricted Region Growing](9750-restricted-region-growing.md)

### Global/Local Segmentation
Combines global and local segmentation strategies. It differs by potentially using explicit critical point extraction or hybrid methods. [Global/Local Segmentation](10490-global-local-segmentation.md)

### Watershed Segmentation
The base algorithm used in this method. It differs by not intersecting with the inverted field to form the MS complex. [Watershed Segmentation](13875-watershed-segmentation.md)

### Adaptive Region Growing Cost Functions
Uses adaptive costs for region growing. It differs by not relying on the topological duality of the MS complex. [Adaptive Region Growing Cost Functions](14344-adaptive-region-growing-cost-functions.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Avoids explicit critical point extraction, which is computationally expensive [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Avoids explicit critical point extraction; provides natural segmentation of protrusions/cavities; generates multi-level detail representations by canceling critical point pairs [S2, unofficial].
*   **Limitations:** Requires pre-processing for Morse property; detection of closed trajectories is challenging [S1, unofficial].
*   **When to Use:** Segmenting protein surfaces where topological features correspond to meaningful structures and explicit critical point extraction is too expensive [S2, unofficial].
*   **When Not to Use:** When $f$ is not a good Morse function approximation and pre-processing is insufficient; when closed trajectories must be accurately captured [S1, unofficial].

## Background
The method is based on the construction of the Morse-Smale complex (MS complex), a topological data structure that partitions a surface into monotonic regions [S2, unofficial]. The MS complex is derived from the critical points (maxima, minima, saddles) of a scalar function and their associated ascending and descending manifolds [S2, unofficial]. The watershed-based approximation was proposed to avoid the challenges of explicit critical point extraction, particularly in scattered or discrete data sets [S1, unofficial]. The technique has been applied to the visualization and analysis of protein surfaces, where atomic density functions are used to identify functional features like cavities and protrusions [S2, unofficial]. Efficient algorithms for computing the MS complex and generating multi-level detail representations by canceling critical point pairs have also been developed [S2, unofficial].

## Sources
[S1] Multi-Field Visualization, https://kluedo.ub.rptu.de/files/2291/_diss.pdf, fetched 2026-10-27 (unofficial)
[S2] Interactive Processing and Visualization of Image Data forBiomedical and Life Science Applications, https://www.osti.gov/biblio/910338, fetched 2026-11-01 (unofficial)
