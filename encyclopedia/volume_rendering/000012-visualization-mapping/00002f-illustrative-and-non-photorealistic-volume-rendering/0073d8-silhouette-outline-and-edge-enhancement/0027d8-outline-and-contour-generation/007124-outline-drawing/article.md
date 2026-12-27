# Outline Drawing
Also called: Wireframe Block Edges

## Overview
Outline Drawing renders a dataset by displaying only its geometric boundaries, typically as a wireframe or bounding box, rather than the volumetric data itself [S2]. Unlike [Object Contour NPR](787-object-contour-npr.md) or [Image Space Outline Generation](788-image-space-outline-generation.md), which compute edges from scalar gradients or image-space discontinuities, Outline Drawing relies on simple geometric primitives or axis-aligned bounding boxes [S1, unofficial][S2].

## How it works
The method operates in two distinct modes depending on the implementation context: general point-loop rendering for arbitrary closed loops [S1, unofficial], and bounding box rendering for volumetric datasets [S2].

### Inputs and Outputs
*   **Inputs:** A sequence of 3D points defining a closed loop [S1, unofficial]. A volumetric dataset extent for bounding box mode [S2]. Rendering parameters: Solid Color and Opacity [S2].
*   **Outputs:** Line primitives forming a closed loop [S1, unofficial]. A wireframe bounding box [S2].

### Data Structures
*   **Points Array:** An array of 3D vectors `points[N]`, where each element represents a vertex in 3D space [S1, unofficial].
*   **Bounding Box:** Implicitly defined by the minimum and maximum coordinates of the dataset's extent [S2].

### Algorithm Steps
1.  For the point-loop mode, iterate over the points array from index $i = 0$ to $N-1$, where $N$ is the number of points [S1, unofficial].
2.  For each point $i$, compute the next point using modular arithmetic: $p_{next} = points[(i + 1) \pmod N]$ [S1, unofficial].
3.  Draw a line segment from `points[i]` to $p_{next}$ [S1, unofficial].
4.  For the bounding box mode, compute the eight vertices of the axis-aligned bounding box (AABB) from the dataset extent [S2].
5.  Define the twelve edges connecting adjacent vertices of the AABB [G].
6.  Draw a line segment for each edge, applying the specified Solid Color and Opacity [S2].

### Parameters
*   **Solid Color:** The RGB color used for the outline lines, selected via a UI combo-box [S2].
*   **Opacity:** A float value controlling transparency. $0.0$ is total transparency (invisible), $1.0$ is total opacity [S2].

### Edge Cases and Pitfalls
*   **Scalar Coloring Ignored:** In bounding box mode, scalar coloring options (selecting a data array for coloring) have no effect; the outline uses only the specified solid color [S2].
*   **Performance:** Rendering translucent data (opacity $< 1.0$) adds computational cost; for large datasets, it is recommended to keep opacity at $1.0$ during exploration and switch to translucent values only for final image generation [S2].
*   **Degenerate Input:** If the points array has fewer than 2 points, no line can be drawn [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def draw_outline_loop(points):
    """Draws a closed loop outline from a list of 3D points."""
    n = len(points)
    for i in range(n):
        p1 = points[i]
        p2 = points[(i + 1) % n]
        draw_line(p1, p2)

def draw_bounding_box_outline(min_corner, max_corner, color, opacity):
    """Draws the wireframe outline of a dataset's bounding box."""
    x_min, y_min, z_min = min_corner
    x_max, y_max, z_max = max_corner
    vertices = [
        (x_min, y_min, z_min), (x_max, y_min, z_min),
        (x_max, y_max, z_min), (x_min, y_max, z_min),
        (x_min, y_min, z_max), (x_max, y_min, z_max),
        (x_max, y_max, z_max), (x_min, y_max, z_max)
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    for v1_idx, v2_idx in edges:
        p1 = vertices[v1_idx]
        p2 = vertices[v2_idx]
        draw_line(p1, p2, color, opacity)

def draw_line(p1, p2, color=None, opacity=1.0):
    """Standard graphics API stub for drawing a line segment."""
    pass
```

## Subtopics

### Bounding Box Outline
Rendering an outline for the dataset by rendering only the bounding box [S2]. It is the fastest way of rendering the dataset [S2]. Parameters include Solid Color, selected via a combo-box, and Opacity, which controls transparency from $0.0$ (invisible) to $1.0$ (fully opaque) [S2]. A key pitfall is that scalar coloring options (selecting a data array) have no effect on this representation type; it uses only the specified solid color [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S2]
*   **Memory Complexity:** Not given in the sources. [S2]
*   **Measured Performance:** Described as "arguably the fastest way of rendering the dataset" [S2].
*   **Strengths:** Extremely low computational cost.
*   **Limitations:** Scalar coloring options have no effect on this representation type [S2].
*   **When to use:** Not given in the sources. [S2]
*   **When not to use:** Not given in the sources. [S2]

## Background
The Outline representation is implemented in visualization toolkits such as ParaView [S2]. The point-loop variant appears in voxel-based visualization contexts like the Voxel Party project [S1, unofficial].

## Sources
[S1] aaasen/voxel-party, https://github.com/aaasen/voxel-party, fetched 2026-10-27 (unofficial)
[S2] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
