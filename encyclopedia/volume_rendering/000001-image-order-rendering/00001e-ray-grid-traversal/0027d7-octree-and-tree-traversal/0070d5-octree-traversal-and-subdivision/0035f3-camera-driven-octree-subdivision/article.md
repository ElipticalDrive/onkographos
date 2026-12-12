# Camera-Driven Octree Subdivision

Also called: Adaptive Subdivision, Frustum-Based Octree Subdivision, Leaf Node Construction, Octree Space Subdivision

## Overview
Camera-Driven Octree Subdivision constructs a hierarchical spatial partitioning of the scene volume by recursively splitting nodes based on the proximity and visibility of input cameras [S1][S2, unofficial]. It solves the problem of efficiently organizing scene data for multi-view rendering or neural radiance field training by ensuring that regions near camera centers or visible to multiple cameras are represented with higher resolution [S1][S2, unofficial]. It sets itself apart from sibling methods by deriving subdivision criteria directly from camera geometry (distance and frustum intersection) rather than scene content density or fixed depth levels [S1][S2, unofficial].

## How it works
**Inputs:**
- A set of $N$ cameras, each defined by a center position $\mathbf{c}_i$ and a view frustum [S1][S2, unofficial].
- A subdivision threshold parameter $\lambda$ (default 3) [S1][S2, unofficial].
- A camera selection count parameter $n_c$ (default 4) [S1][S2, unofficial].

**Outputs:**
- An octree where leaf nodes define spatial regions $S_i$ [S1][S2, unofficial].
- For each leaf node, a subset of selected cameras used for subsequent warping or sampling [S1][S2, unofficial].

**Data Structures:**
- **Octree Node:** Contains a bounding box defined by center $\mathbf{c}$ and side length $s$ [G]. It has 8 child pointers (or null if leaf) [G].
- **Leaf Node:** A node marked as a leaf, storing the region $S$ and a list of selected cameras [S1][S2, unofficial].

**Algorithm:**

1.  **Initialization:**
    Compute the bounding box $B_{cam}$ enclosing all camera centers [S1][S2, unofficial].
    Create the root node with side length $s_{root} = 512 \times \text{size}(B_{cam})$ [S1][S2, unofficial].
    The root center $\mathbf{c}_{root}$ is the center of $B_{cam}$ [G].

2.  **Recursive Subdivision:**
    Define a function `Subdivide(node)` that takes a node with center $\mathbf{c}$ and side length $s$:
    
    a. **Frustum Intersection Check:**
       Retrieve the set of visible cameras $\mathcal{C}_{vis}$ whose view frustums intersect the node's bounding box [S1][S2, unofficial].
       
    b. **Distance Check:**
       For each camera $i \in \mathcal{C}_{vis}$, calculate the distance $d_i$ from the camera center $\mathbf{c}_i$ to the node center $\mathbf{c}$:
       $$
       d_i = \| \mathbf{c}_i - \mathbf{c} \|
       $$
       Determine if any camera satisfies the proximity condition:
       $$
       \exists i \in \mathcal{C}_{vis} : d_i \le \lambda \cdot s
       $$
       where $\lambda = 3$ [S1][S2, unofficial].

    c. **Split or Leaf:**
       - If the condition is true:
         Subdivide the node into 8 children. Each child $j \in \{0, \dots, 7\}$ has side length $s/2$ [G].
         The center of child $j$ is calculated based on the offset from $\mathbf{c}$:
         $$
         \mathbf{c}_{child_j} = \mathbf{c} + \frac{s}{2} \cdot \left( (-1)^{b_2}, (-1)^{b_1}, (-1)^{b_0} \right)
         $$
         where $b_2, b_1, b_0$ are the bits of index $j$ (i.e., $j = 4b_2 + 2b_1 + 1b_0$) [G].
         Recursively call `Subdivide(child_j)` for all 8 children [G].
       - If the condition is false:
         Mark the current node as a leaf node. Stop subdividing this branch [S1][S2, unofficial].

3.  **Camera Selection for Leaves:**
    After the tree is fully constructed, iterate over all leaf nodes $S_k$:
    a. Identify the set of visible cameras $\mathcal{C}_{leaf}$ that view the leaf node $S_k$ (frustum intersection) [S1][S2, unofficial].
    b. If $|\mathcal{C}_{leaf}| > n_c$ (where $n_c = 4$):
       Select a subset of $n_c$ cameras from $\mathcal{C}_{leaf}$ such that the minimal pairwise distance between the selected camera centers is maximized [S1][S2, unofficial].
       This is an optimization problem:
       $$
       \text{Select } \mathcal{C}_{sel} \subset \mathcal{C}_{leaf}, |\mathcal{C}_{sel}| = n_c \text{ maximizing } \min_{i,j \in \mathcal{C}_{sel}, i \neq j} \| \mathbf{c}_i - \mathbf{c}_j \|
       $$
       [S1][S2, unofficial].

**Parameters:**
- $\lambda = 3$: Threshold factor for subdivision distance check [S1][S2, unofficial].
- $n_c = 4$: Number of cameras selected for warping function construction in leaf nodes [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
- **Root Size:** The root bounding box must be sufficiently large ($512 \times$ camera bounding box) to contain far-away objects like sky [S1][S2, unofficial].
- **Camera Selection Complexity:** Maximizing minimal pairwise distance is computationally expensive for large sets of visible cameras. A greedy approximation or heuristic may be required in practice [G].
- **Empty Leaves:** Nodes that are not visible to any camera may still be created if they are children of nodes that were subdivided due to proximity. These can be pruned if not needed for rendering [G].

## Subtopics

### [Octree Texture Subdivision](13613-octree-texture-subdivision.md)
Subdivides texture space rather than world space to enable hardware interpolation. Choose when texture resolution is the primary bottleneck.

### [Distance-Based Octree LOD Management](20878-distance-based-octree-lod-management.md)
Dynamically merges/splits chunks based on camera distance. Choose when dynamic level-of-detail is required for streaming or memory constraints.

## Operating characteristics
Not given in the sources.

## Background
Originated in F2-NeRF (Fast Neural Radiance Field Training with Free Camera Trajectories) by Wang et al. (CVPR 2023) [S1][S2, unofficial]. The method was developed to enable efficient training of NeRFs with arbitrary camera trajectories by creating a warp space that maps leaf nodes to origins, facilitating faster convergence [S1][S2, unofficial].

## Sources
[S1] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://doi.org/10.1109/cvpr52729.2023.00404, fetched 2026-10-26
[S2] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://openaccess.thecvf.com/content/CVPR2023/html/Wang_F2-NeRF_Fast_Neural_Radiance_Field_Training_With_Free_Camera_Trajectories_CVPR_2023_paper.html, fetched 2026-10-27 (unofficial)
