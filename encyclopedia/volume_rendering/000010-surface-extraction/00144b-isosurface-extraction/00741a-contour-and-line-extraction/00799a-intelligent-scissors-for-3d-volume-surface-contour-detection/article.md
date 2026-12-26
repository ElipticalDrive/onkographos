# Intelligent Scissors for 3D Volume Surface Contour Detection

Also called: 3D Intelligent Scissors, Iso-contour detection on volume surface

## Overview
An interactive tool for detecting global optimal boundaries (contours) on the surface of volumetric data, allowing users to intuitively select regions of interest by marking a start point and moving a 3D stylus along the surface [S1, unofficial]. It differs from screen-buffer-based 2D intelligent scissors by operating directly on a graph of surface voxels, ensuring view-independence and preventing seed point loss during viewpoint changes [S1, unofficial]. It restricts the search domain to the discretized surface voxel graph rather than the full volume or screen buffer [S1, unofficial].

## How it works
**Inputs:**
- Volumetric scalar field data [S1, unofficial].
- Isosurface threshold $\tau$ (defining the surface) [G].
- User-defined start point (seed) $s$ on the surface [S1, unofficial].
- Current 3D stylus position $t$ on the surface [S1, unofficial].
- Weighting factors $w_g$ and $w_n$ [S1, unofficial].

**Outputs:**
- A globally optimal contour path (sequence of vertices) from $s$ to $t$ [S1, unofficial].

**Data Structures:**
The surface is modeled as a graph where vertices are surface voxels and edges connect adjacent surface points [S1, unofficial].
- $P(u)$: Boolean flag, TRUE if node $u$ is made permanent (visited) [S1, unofficial].
- $T(u)$: Total cost from $u$ to seed $s$ [S1, unofficial].
- $B(u)$: Back pointer from $u$ indicating the neighbor on the potential optimal path to $s$ [S1, unofficial].
- $L$: Set of active (non-permanent) nodes [S1, unofficial].
- $adj$: Adjacency list mapping each vertex to its neighboring surface vertices [G].
- $p$, $N$, $G$: Arrays storing position vectors, normal vectors, and gradient magnitudes for each vertex [S1, unofficial].

**Preprocessing:**
1. Identify surface voxels where the scalar value crosses $\tau$ [G].
2. For each vertex $u$, compute position $p_u$ and normal $N_u$ [G].
3. Compute gradient magnitude $G(u)$ at each vertex using trilinear interpolation of gradients from nearby volume voxels [S1, unofficial].
4. Determine $\max(G)$, the maximum gradient magnitude in the dataset [S1, unofficial].

**Algorithm (Pseudocode):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialize Dijkstra structures
P = {u: False for u in nodes}
T = {u: float('inf') for u in nodes}
T[s] = 0
B = {u: None for u in nodes}
L = set(nodes)

while L:
    q = min(L, key=lambda u: T[u])
    L.remove(q)
    P[q] = True

    if q == t:
        break

    for v in adj[q]:
        if not P[v]:
            dist = math.sqrt(sum((p[q][i] - p[v][i])**2 for i in range(3)))
            fg = 1.0 - (G[q] + G[v]) / (2.0 * max_G)
            fn = (1.0 - sum(N[q][i] * N[v][i] for i in range(3))) / 2.0
            c = dist * (w_g * fg + w_n * fn)
            if T[v] > T[q] + c:
                T[v] = T[q] + c
                B[v] = q
```

**Cost Function:**
The local cost between vertices $u$ and $v$ is defined as [S1, unofficial]:
$$ \text{cost}(u, v) = \|p_u - p_v\| (w_g \cdot f_g(u, v) + w_n \cdot f_n(u, v)) $$

Where:
- $\|p_u - p_v\|$ is the Euclidean distance between positions [S1, unofficial].
- $w_g$ and $w_n$ are weighting factors controlling the influence of the gradient and normal terms [S1, unofficial].
- Gradient influence term:
  $$ f_g(u, v) = 1 - \frac{G(u) + G(v)}{2 \max(G)} $$
- Normal influence term:
  $$ f_n(u, v) = \frac{1 - N_u \cdot N_v}{2} $$

**Parameters:**
- $w_g$: Weight for gradient term. Not given in the sources.
- $w_n$: Weight for normal term. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Viewpoint Change:** Unlike screen-buffer methods, this method uses volume surface voxels, so the starting point is not lost if the viewpoint changes [S1, unofficial].
- **Seed Change:** If the seed point is changed, the search must restart [S1, unofficial]. However, sub-path optimality allows skipping recalculation for points on the route from the old seed $u$ to the new seed $v$ [S1, unofficial].
- **Performance:** The search does not need to finish a full pass; it can stop when the search reaches the position selected by the 3D stylus, saving time [S1, unofficial].

## Subtopics

### [Volume Cutting via Dynamic Programming Surface Generation](24267-volume-cutting-via-dynamic-programming-surface-generation.md)
Generates a cutting surface to detach a 3D ROI by spanning a user-defined closed contour on the volume surface. It minimizes a cost function using one-pass dynamic programming to produce a smooth, flat surface adhering to internal iso-surfaces. Unlike Intelligent Scissors, which detects boundaries on the existing surface, this method creates a new internal surface to separate volume regions.

## Operating characteristics
- **Time Complexity:** The search does not need to finish a full pass; it stops when the stylus position is reached, improving interactive performance [S1, unofficial].
- **Memory Complexity:** Requires storage for the graph structure, cost arrays $T$, back pointers $B$, and flags $P$ for all surface vertices [S1, unofficial].
- **Strengths:** View-independent; interactive; finds global optimal paths; avoids seed point loss during viewpoint changes [S1, unofficial].
- **Limitations:** Computational time is larger than 2D methods; requires surface voxel graph construction [S1, unofficial].
- **When to use:** Interactive selection of iso-contours on 3D volume surfaces where view independence is critical [S1, unofficial].

## Background
Originated in 2D image segmentation, the "Intelligent Scissors" technique was adapted for 3D volume visualization to allow intuitive region selection [S1, unofficial]. It was implemented in the Virtual WorkBench, a virtual environment with 3D display and input [S1, unofficial]. The method addresses the disadvantages of screen-buffer-based approaches (view dependence, seed loss) and full-volume graph approaches (extreme computational time) by restricting the search to the isosurface graph [S1, unofficial].

## Sources
[S1] Interactive Volume Cutting - Graphics Interface, https://graphicsinterface.org/wp-content/uploads/gi1998-13.pdf, fetched 2026-10-29 (unofficial)
