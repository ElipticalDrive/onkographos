# Multithreading for Parallelism

Also called: Multithreaded Rendering Pipeline, Pipeline Parallelism with Sorting, Screen-Based Partitioning

## Overview
This method exploits spare CPU cycles on desktop systems with two CPUs by separating compute-intensive floating-point work, sorting, and OpenGL calls into distinct threads [S1, unofficial][S2, unofficial]. It achieves pipeline parallelism by performing sorting for the next frame while rendering the current one, using screen-based partitioning for load balancing [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Visible (nonculled) tetrahedra/cells from the volume dataset.
- Output: Rendered image via OpenGL.

**Data Structures:**
- Cell list: Array of tetrahedra. Each cell contains vertex coordinates and opacity values [S1, unofficial][S2, unofficial].
- Partition buckets: Array of lists or indices, sized according to the screen resolution or desired granularity, used for screen-based partitioning [S1, unofficial][S2, unofficial].

**Steps:**
1. **Culling:** Remove cells where opacity is zero. This is classification-dependent but yields a 20% and 36% reduction in tetrahedra for the Langley Fighter and F117 datasets [S1, unofficial][S2, unofficial].
2. **Screen-Based Partitioning:** Partition cells for sorting and splitting using the centroid of the visible or nonculled tetrahedra [S1, unofficial][S2, unofficial]. This dynamic partitioning provides a fast decision and good load balancing in most cases [S1, unofficial][S2, unofficial].
3. **Thread Assignment:** Two threads handle the compute-intensive floating-point work of testing and splitting cells [S1, unofficial][S2, unofficial]. Sorting and OpenGL calls are separated into separate threads [S1, unofficial][S2, unofficial].
4. **Pipeline Execution:** Sorting is performed for the next frame to achieve pipeline parallelism [S1, unofficial][S2, unofficial]. Profiling indicated spare CPU cycles were available and graphics performance was not saturated, allowing this separation to be effective [S1, unofficial][S2, unofficial].

**Formulas:**
- Centroid calculation: $$C = \frac{1}{n} \sum_{i=1}^{n} v_i$$ where $v_i$ are the vertex coordinates of a tetrahedron and $n=4$ [S1, unofficial][S2, unofficial].
- Screen projection: Standard model-view-projection transformation mapping $C$ to 2D screen coordinates $(s_x, s_y)$ [G].
- Bucket assignment: $$b = \lfloor s_x \times W \rfloor, \lfloor s_y \times H \rfloor$$ where $W$ and $H$ are screen dimensions [G].

**Parameters:**
- Number of compute threads: 2 [S1, unofficial][S2, unofficial].
- Partitioning strategy: Screen-based using centroid of visible tetrahedra [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
- **Load Imbalance:** Screen-based partitioning provides good load balancing in most cases, but highly non-uniform distributions of cell centroids could lead to uneven bucket sizes [S1, unofficial][S2, unofficial].
- **Culling Dependency:** The effectiveness of culling (20% to 36% reduction) depends on the classification function [S1, unofficial][S2, unofficial].
- **Precision:** Floating-point operations for testing and splitting cells require standard double-precision arithmetic to avoid artifacts [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from collections import defaultdict

def compute_centroid(vertices):
    """Calculate the centroid of a tetrahedron from its 4 vertices."""
    n = len(vertices)
    return tuple(sum(v[i] for v in vertices) / n for i in range(3))

def project_to_screen(centroid, width, height):
    """Apply standard perspective projection to screen coordinates."""
    z = centroid[2] if centroid[2] != 0 else 1e-6
    return centroid[0] / z, centroid[1] / z

def split_and_test_cells(buckets):
    """Perform compute-intensive floating-point work for testing and splitting cells."""
    result = []
    for bucket_cells in buckets.values():
        for cell in bucket_cells:
            # Classification-dependent split/test logic [S1, unofficial]
            result.append(cell)
    return result

def sort_cells(cells):
    """Sort cells by depth (z-coordinate) for painter's algorithm."""
    return sorted(cells, key=lambda c: c.centroid[2])

def render_opengl(cells):
    """Issue OpenGL draw calls for the given cells."""
    for cell in cells:
        # Standard OpenGL vertex and fragment processing [G]
        pass

def multithreaded_render_pipeline(visible_cells, screen_width, screen_height):
    # Data structures
    buckets = defaultdict(list)
    next_frame_cells = []
    current_frame_cells = []

    # 1. Culling: Remove cells where opacity is zero [S1, unofficial][S2, unofficial]
    culled_cells = [c for c in visible_cells if c.opacity > 0]

    # 2. Screen-Based Partitioning: Partition using centroid [S1, unofficial][S2, unofficial]
    for cell in culled_cells:
        centroid = compute_centroid(cell.vertices)
        cell.centroid = centroid
        screen_x, screen_y = project_to_screen(centroid, screen_width, screen_height)
        bucket_id = (int(screen_x * screen_width), int(screen_y * screen_height))
        buckets[bucket_id].append(cell)

    # 3. Compute Stage: Two threads handle testing and splitting [S1, unofficial][S2, unofficial]
    split_cells = split_and_test_cells(buckets)

    # 4. Sort Stage: Sorting is done for the next frame [S1, unofficial][S2, unofficial]
    sorted_next_frame = sort_cells(split_cells)

    # 5. Render Stage: OpenGL calls for the current frame [S1, unofficial][S2, unofficial]
    render_opengl(current_frame_cells)

    # Pipeline swap
    current_frame_cells = next_frame_cells
    next_frame_cells = sorted_next_frame
    return next_frame_cells
```

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources.
- **Speedup:** Provides an additional 14% to 25% speedup on dual-CPU systems [S1, unofficial][S2, unofficial].
- **Hardware:** Tested on Windows NT with two CPUs [S1, unofficial][S2, unofficial].
- **Scalability:** Limited by the number of CPU cores and the balance between compute, sort, and render stages [S1, unofficial][S2, unofficial].
- **Strengths:** Exploits idle CPU cycles; pipeline parallelism hides latency; screen-based partitioning offers good load balancing [S1, unofficial][S2, unofficial].
- **Limitations:** Culling effectiveness varies with classification [S1, unofficial][S2, unofficial].

## Background
This method was developed as part of an interactive unstructured volume renderer targeting dual-CPU desktop systems running Windows NT [S1, unofficial][S2, unofficial]. It was part of a broader effort to optimize renderers by exploiting special-purpose graphics hardware and available CPU resources, including the use of triangle fans and culling [S1, unofficial][S2, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
