# Laplacian Smooth Loss

Also called: Mesh smoothing loss

## Overview
Laplacian Smooth Loss is a regularization term used during mesh optimization to reduce geometric distortion, such as intersecting triangles, by penalizing the deviation of each vertex from the average location of its neighbors [S1]. It is applied alongside normal consistency loss to maintain surface coherence during joint optimization with other representations [S1].

## How it works
**Inputs and Outputs**
- **Input**: A mesh defined by a set of vertices $V$ and a connectivity graph where $N(i)$ is the set of neighbor vertices for vertex $v_i$ [S1].
- **Output**: A scalar loss value $L_{lap}$ representing the mean Euclidean distance of vertices from their local neighborhood mean [S1].

**Data Structures**
- $V$: List of vertex positions, where $v_i \in \mathbb{R}^3$ [S1].
- $N(i)$: List of indices or pointers to vertices adjacent to $v_i$ in the mesh graph [S1].
- $|V|$: Total number of vertices [S1].
- $|N(i)|$: Number of neighbors for vertex $i$ [S1].

**Formula**
The loss is defined as the mean Euclidean distance between each vertex and the average position of its neighbors [S1]:

$$
L_{lap} = \frac{1}{|V|} \sum_{i \in V} \left\| v_i - \frac{1}{|N(i)|} \sum_{j \in N(i)} v_j \right\|
$$

Where:
- $v_i$ is the position of vertex $i$ [S1].
- $N(i)$ is the set of neighbor vertices of $v_i$ [S1].
- $\| \cdot \|$ denotes the Euclidean norm [G].

**Parameters**
- $\lambda_{lap}$: The weight of the Laplacian smooth loss in the total training objective [S1]. It controls the strength of the smoothing constraint relative to other losses [S1].

**Steps**
1. For each vertex $v_i$ in the mesh, identify the set of neighbor vertices $N(i)$ [S1].
2. Compute the centroid of the neighbors: $c_i = \frac{1}{|N(i)|} \sum_{j \in N(i)} v_j$ [S1].
3. Compute the Euclidean distance: $d_i = \| v_i - c_i \|$ [S1].
4. Sum all distances $d_i$ for all $i \in V$ [S1].
5. Divide the sum by the total number of vertices $|V|$ to obtain $L_{lap}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def laplacian_smooth_loss(vertices, neighbors):
    total_loss = 0.0
    num_vertices = len(vertices)
    for i in range(num_vertices):
        v_i = vertices[i]
        neighbor_indices = neighbors[i]
        if len(neighbor_indices) == 0:
            continue
        centroid = [0.0, 0.0, 0.0]
        for j in neighbor_indices:
            centroid[0] += vertices[j][0]
            centroid[1] += vertices[j][1]
            centroid[2] += vertices[j][2]
        centroid[0] /= len(neighbor_indices)
        centroid[1] /= len(neighbor_indices)
        centroid[2] /= len(neighbor_indices)
        diff_x = v_i[0] - centroid[0]
        diff_y = v_i[1] - centroid[1]
        diff_z = v_i[2] - centroid[2]
        dist = (diff_x**2 + diff_y**2 + diff_z**2)**0.5
        total_loss += dist
    return total_loss / num_vertices
```

**Edge Cases and Pitfalls**
- **Boundary Vertices**: Vertices on the boundary of a mesh may have fewer neighbors, potentially leading to less smoothing or numerical instability if $|N(i)| = 0$ [G]. The pseudocode includes a guard for this [G].
- **Disordered Topology**: Straightforward vertex optimization without this loss often yields disordered mesh topology, making subsequent refinement difficult [S1].

## Subtopics

### [Equilateral Edge Length Regularization](22804-equilateral-edge-length-regularization.md)
A technique that penalizes variance in edge lengths to encourage equilateral triangles. Unlike Laplacian Smooth Loss which focuses on vertex position relative to neighbors, this focuses on edge length uniformity. It is particularly effective in flexible representations like FlexiCubes but can degrade rigid methods like Marching Cubes.

## Operating characteristics
- **Time Complexity**: $O(|V|)$, as it requires iterating over each vertex and its neighbors once [G].
- **Memory Complexity**: $O(|V|)$ to store the neighbor lists and intermediate calculations [G].
- **Strengths**: Effective at reducing local mesh distortion and noise during optimization [S1]. Simple to implement and compute [G].
- **Limitations**: Does not enforce global shape fidelity; primarily a local smoothness prior [G].
- **When to Use**: During joint optimization of explicit meshes with other representations (e.g., Gaussian Splatting) to prevent topological errors and intersecting triangles [S1].
- **When Not to Use**: When preserving sharp features is critical and over-smoothing is undesirable, or when the mesh topology is already coherent and stable [G].

## Background
The Laplacian Smooth Loss originates from conventional mesh optimization techniques [S1]. It was adapted for use in joint optimization frameworks, such as OMeGa, which combines explicit meshes with Gaussian Splats for scene-level surface reconstruction [S1]. The method draws inspiration from previous works on mesh optimization [S1].

## Sources
[S1] OMeGa: Joint Optimization of Explicit Meshes and Gaussian Splats for Robust Scene-Level Surface Reconstruction, https://doi.org/10.1109/WACV61042.2026.00427, fetched 2026-10-30
