# Sort-last Grid Construction
Also called: General Grid Building Algorithm, IWRP06 algorithm, Sort-last building algorithm

## Overview
Sort-last Grid Construction is a method for populating a uniform voxel grid with scene primitives by iterating over primitives and assigning them to the grid cells they intersect [S1][S2, unofficial]. It solves the problem of efficiently mapping geometric data into a spatial acceleration structure for ray tracing [S1]. It is distinguished from its sibling, Sort-first Grid Construction, by its iteration order: Sort-last processes primitives to find cells, whereas Sort-first processes cells to find primitives [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ geometric primitives $P = \{p_1, \dots, p_N\}$ describing the scene; a subdivision factor $m$ determining the grid resolution [S1].
*   **Output:** A uniform grid of size $m \times m \times m$ where each cell contains references to primitives that intersect it [S1].

**Data Structures:**
*   **Grid:** A 3D array of size $m^3$ where each cell stores references to primitives [S1].
*   **Primitive:** Each primitive $p$ has an associated Axis-Aligned Bounding Box (AABB) defined by minimum and maximum coordinates $(box.min, box.max)$ [S1].

**Parameters:**
*   $m$: The subdivision factor. The grid is split into $m^3$ cells [S1].
*   **Bounding Box Test:** An AABB test is used to determine cell intersection [S1]. This is preferred over exact intersection tests for speed in interactive real-time environments [S1].

**Algorithm Steps:**
1.  Determine the subdivision factor $m$ using a function `determinatem()` [S1].
2.  Initialize the grid by splitting the main voxel space into $m^3$ cells [S1].
3.  Iterate through every primitive $p$ in the scene:
    a.  Compute the AABB of $p$, denoted as $box$ [S1].
    b.  Calculate the range of grid cells that the $box$ overlaps by mapping $box.min$ and $box.max$ to grid indices [S1].
    c.  Insert $p$ into all grid cells within the calculated range [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sort_last_grid_construction(primitives, determinatem):
    # Step 1: Determine grid resolution
    m = determinatem(primitives)
    
    # Step 2: Initialize grid structure (m^3 cells as empty lists)
    grid = [[] for _ in range(m * m * m)]
    
    # Step 3: Process each primitive
    for p in primitives:
        # Get bounding box coordinates
        box_min = p.bounding_box.min
        box_max = p.bounding_box.max
        
        # Map world coordinates to grid cell indices [G]
        # Assumes main voxel spans [0,1]^3 or a known bounding box; clamps to [0, m-1]
        c_min = max(0, min(box_min.x, m - 1))
        c_min = max(0, min(box_min.y, m - 1))
        c_min = max(0, min(box_min.z, m - 1))
        c_max = max(0, min(box_max.x, m - 1))
        c_max = max(0, min(box_max.y, m - 1))
        c_max = max(0, min(box_max.z, m - 1))
        
        # Insert primitive into all overlapping cells
        for x in range(c_min, c_max + 1):
            for y in range(c_min, c_max + 1):
                for z in range(c_min, c_max + 1):
                    grid[x * m * m + y * m + z].append(p)
                    
    return grid
```

**Edge Cases and Pitfalls:**
*   **Ray-Primitive Tests:** The packet may traverse cells that some rays do not intersect, potentially increasing the number of ray-primitive intersection tests [S1]. However, ray coherence in practice usually compensates for this overhead [S1].
*   **Primitive Coverage:** The linear complexity assumption relies on each primitive covering a constant number of grid cells [S1].
*   **Boundary Precision:** Coordinate-to-index mapping must clamp values to $[0, m-1]$ to prevent out-of-bounds memory access when primitives touch or exceed the main voxel boundaries [G].

## Subtopics

### [GPU-Accelerated Uniform Grid Construction](24285-gpu-accelerated-uniform-grid-construction.md)
A data-parallel algorithm for rapidly rebuilding Uniform Grids on GPUs for dynamic scenes. It solves the problem of concurrent memory writes and buffer overlaps by computing buffer sizes beforehand, avoiding serialization. It trades off ray-traversal performance for faster structure rebuild times compared to hierarchical structures like BVH or kd-trees.

## Operating characteristics
*   **Time Complexity:** Linear time complexity $O(N)$, assuming that `determinatem` is $O(N)$ and each primitive covers a constant number of grid cells [S1].
*   **Scalability:** The algorithm is easy to parallelize [S1]. In terms of screen resolution, higher resolutions enable larger ray packets, leading to sublinear scaling in performance for the traversal phase (CGT) [S1].
*   **Strengths:** Simple to implement; efficient for interactive real-time environments due to the use of fast AABB tests [S1].
*   **Limitations:** Can result in higher ray-primitive intersection counts if ray coherence is low, as rays may traverse empty cells [S1].
*   **When to use:** Interactive real-time ray tracing where build time and simplicity are prioritized over optimal traversal efficiency [S1].
*   **When not to use:** Static scenes where hierarchical structures like kd-trees might offer better known performance [S1].

## Background
The algorithm is attributed to the IWRP06 paper, which introduced both sort-last and sort-first building algorithms [S1]. It is referred to as the "general grid building algorithm" in that context [S1]. Ize et al. later extended this algorithm to hierarchical grids, showing competitive performance with the Intel MLRT System based on kd-trees for static scenes and significant results in dynamic scenes [S1].

## Sources
[S1] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S2] Grids in Ray Tracing: A Comprehensive Survey, https://www.scribd.com/document/349616186/GG-400, fetched 2026-10-25 (unofficial)
