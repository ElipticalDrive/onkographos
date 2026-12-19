# Work Load Calculation and Assignment

Also called: Inside-Outside Test for Load Calculation

## Overview
This method calculates the rendering workload for spatial clusters in image-space parallel volume rendering to enable effective load balancing [S1, unofficial]. It solves the problem of inaccurate work estimation caused by coarse bounding-box approximations, which leads to uneven processor loads and excessive communication during remapping [S1, unofficial]. It is distinguished from simpler bounding-box approaches by using an exact inside-outside test on triangular faces, which provides the most accurate load distribution and establishes the correct hypergraph topology for neighbor-aware remapping [S1, unofficial].

## How it works
**Inputs:** A set of spatial clusters $C$, where each cluster contains a set of triangular faces $f$ [S1, unofficial]. The projection of these faces onto the screen grid (pixels or coarse-grain tiles) is required [G].
**Outputs:** A scalar workload value $Load(C)$ for each cluster, representing the number of screen pixels affected by the cluster [S1, unofficial].

**Data Structures:**
*   **Cluster:** A collection of triangular faces [S1, unofficial].
*   **Face:** Defined by three vertices in 3D space, projected to 2D screen coordinates [G].
*   **Screen Grid:** A discrete set of pixels or tiles covering the image plane [G].

**Steps:**
1.  For each cluster $C$, initialize $Load(C) = 0$ [S1, unofficial].
2.  For each triangular face $f$ in $C$, project its vertices to 2D screen coordinates [G].
3.  Perform an inside-outside test on each screen pixel (or coarse-grain tile) to locate pixels exactly inside the projected triangular face [S1, unofficial].
4.  Increment the workload count for each pixel found inside the face [S1, unofficial].
5.  Aggregate the results by summing the areas (pixel counts) of all faces in the cluster [S1, unofficial].

**Formula:**
$$ Load(C) = \sum_{f \in C} Area(f) $$
Where $Load(C)$ is the total work for cluster $C$ and $Area(f)$ is the area of the projected triangular face $f$ in screen pixels [S1, unofficial].

**Parameters:**
*   **Screen Resolution:** The granularity of the inside-outside test, which can be pixel-level or coarse-grain tile-level [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Faces:** Faces with zero area contribute zero to the load and should be skipped to avoid invalid geometry errors [G].
*   **Precision:** The inside-outside test must be robust to floating-point inaccuracies near pixel boundaries [G].
*   **Bounding Box Error:** Using bounding boxes instead of this test leads to overestimation of load for non-convex or sparse clusters, increasing error and communication overhead [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_workload(cluster_triangles, screen_width, screen_height):
    """
    Calculates the workload for a cluster using the Inside-Outside Test.
    Args:
        cluster_triangles: List of 2D triangles. Each triangle is a list of 3 tuples (x, y).
        screen_width: Width of the screen grid in pixels.
        screen_height: Height of the screen grid in pixels.
    Returns:
        int: Total number of pixels covered by the cluster's faces.
    """
    total_pixels = 0
    for tri in cluster_triangles:
        xs = [v[0] for v in tri]
        ys = [v[1] for v in tri]
        min_x, max_x = int(min(xs)), int(max(xs))
        min_y, max_y = int(min(ys)), int(max(ys))
        min_x = max(0, min_x)
        max_x = min(max_x, screen_width - 1)
        min_y = max(0, min_y)
        max_y = min(max_y, screen_height - 1)
        for x in range(min_x, max_x + 1):
            for y in range(min_y, max_y + 1):
                if is_point_in_triangle((x, y), tri):
                    total_pixels += 1
    return total_pixels

def is_point_in_triangle(point, tri):
    """Checks if a 2D point is inside the triangle using barycentric coordinates."""
    x, y = point
    x1, y1 = tri[0]
    x2, y2 = tri[1]
    x3, y3 = tri[2]
    denom = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if denom == 0:
        return False
    la = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / denom
    lb = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / denom
    lc = 1.0 - la - lb
    return 0 <= la <= 1 and 0 <= lb <= 1 and 0 <= lc <= 1
```

## Subtopics

### [Neighbor Cluster Assignment (NCA)](23491-neighbor-cluster-assignment-nca.md)
Neighbor Cluster Assignment (NCA) is a static data distribution scheme for parallel volume rendering where processors are assigned sets of spatially adjacent clusters.

## Operating characteristics
*   **Accuracy:** Provides the most accurate load distribution among tested schemes (Cluster Bounding Box, Inside-Outside Test) [S1, unofficial].
*   **Communication Overhead:** Enables establishment of a correct hypergraph topology for remapping, reducing partitioning overhead and preventing unnecessary communication during cluster migration [S1, unofficial].
*   **Computational Cost:** Requires testing every pixel against every face, making it more expensive than bounding box calculations [S1, unofficial].
*   **Scalability:** Accuracy scales with screen resolution; coarse-grain grids (tiles) can be used to distribute work over screen cells [S1, unofficial].
*   **When to Use:** Use when accurate load distribution is required to establish correct hypergraph topology for remapping [S1, unofficial].

## Background
This method originates from research on image-space parallel volume rendering, specifically in the context of hypergraph-partitioning based remapping models [S1, unofficial]. It was developed to address the limitations of simpler bounding-box-based load assignment methods, which often resulted in poor load balance and excessive communication due to inaccurate work estimation [S1, unofficial]. The Inside-Outside Test was identified as the superior approach for distributing load over screen pixels and establishing the correct topology for neighbor-aware remapping [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
