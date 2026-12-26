# Laplacian Smooth Loss

Also called: Mesh smoothing loss

## Overview
Laplacian Smooth Loss is a regularization term used during mesh optimization to reduce geometric distortion, such as intersecting triangles and disordered topology, by penalizing the deviation of each vertex from the centroid of its immediate neighbors [S1]. Unlike methods that strictly enforce distance to a scalar field isosurface, this loss operates purely on the mesh connectivity to encourage local smoothness and prevent artifacts common in unconstrained vertex optimization [S1]. It is distinct from sibling methods like [QEF Vertex Optimization](3831-marching-cubes-with-qef-vertex-optimization.md), which minimizes algebraic distance to surface constraints, by focusing on relative positional consistency rather than absolute surface proximity [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A mesh $M$ defined by a set of vertices $V$, a set of triangles $T$, and the adjacency graph derived from the mesh connectivity [G].
*   **Output:** A scalar loss value $L_{lap}$ representing the total smoothing energy [S1].

**Data Structures:**
*   $V$: List of vertex positions $\mathbf{v}_i \in \mathbb{R}^3$ [G].
*   $N(i)$: The set of indices of vertices directly connected to vertex $i$ via an edge in the mesh, derived from the triangle list $T$ [G].

**Formula:**
The loss is defined as the mean of the Euclidean distances between each vertex and the average position of its neighbors [S1]:

$$
L_{lap} = \frac{1}{|V|} \sum_{i \in V} \left\| \mathbf{v}_i - \frac{1}{|N(i)|} \sum_{j \in N(i)} \mathbf{v}_j \right\|
$$

Where:
*   $|V|$ is the total number of vertices [S1].
*   $\mathbf{v}_i$ is the position of vertex $i$ [S1].
*   $N(i)$ is the set of neighbor vertex indices for vertex $i$ [S1].
*   $|N(i)|$ is the number of neighbors (degree of the vertex) [S1].

**Parameters:**
*   $\lambda_{lap}$: The weight of the Laplacian smooth loss in the total training objective [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_laplacian_smooth_loss(vertices, adjacency_map):
    total_loss = 0.0
    num_vertices = len(vertices)
    for i in range(num_vertices):
        v_i = vertices[i]
        neighbors = adjacency_map[i]
        if len(neighbors) == 0:
            continue
        neighbor_sum = [0.0, 0.0, 0.0]
        for j in neighbors:
            neighbor_sum = [neighbor_sum[k] + vertices[j][k] for k in range(3)]
        centroid = [neighbor_sum[k] / len(neighbors) for k in range(3)]
        diff = [v_i[k] - centroid[k] for k in range(3)]
        dist = (diff[0]**2 + diff[1]**2 + diff[2]**2)**0.5
        total_loss += dist
    if num_vertices > 0:
        return total_loss / num_vertices
    return 0.0
```

**Edge Cases and Pitfalls:**
*   **Isolated Vertices:** If a vertex has no neighbors ($|N(i)| = 0$), the term is undefined. In practice, such vertices are excluded from the sum via a guard clause [G].
*   **Topology Errors:** The loss assumes a valid connectivity graph; straightforward vertex optimization without this loss often yields disordered mesh topology during training [S1].

## Subtopics

### [Equilateral Edge Length Regularization](22804-equilateral-edge-length-regularization.md)
A related technique that penalizes variance in edge lengths to encourage equilateral triangles, often used in conjunction with Laplacian smoothing in flexible representations like FlexiCubes.

## Operating characteristics
Not given in the sources.

## Background
The Laplacian smooth loss originates from conventional mesh optimization techniques [S1]. It has been adapted for use in modern joint optimization frameworks, such as OMeGa, which combines explicit meshes with Gaussian Splats for scene-level surface reconstruction [S1]. The method draws inspiration from previous works on mesh optimization cited in the OMeGa paper [S1].

## Sources
[S1] OMeGa: Joint Optimization of Explicit Meshes and Gaussian Splats for Robust Scene-Level Surface Reconstruction, https://doi.org/10.1109/WACV61042.2026.00427, fetched 2026-10-30
