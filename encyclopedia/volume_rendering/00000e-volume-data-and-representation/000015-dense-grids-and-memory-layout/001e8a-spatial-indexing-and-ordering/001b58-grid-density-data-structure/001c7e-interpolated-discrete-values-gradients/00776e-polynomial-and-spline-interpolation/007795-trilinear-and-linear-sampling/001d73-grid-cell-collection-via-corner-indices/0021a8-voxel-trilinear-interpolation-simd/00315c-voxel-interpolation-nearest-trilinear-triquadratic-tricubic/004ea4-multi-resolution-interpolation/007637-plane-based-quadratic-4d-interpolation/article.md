# Plane-based Quadratic 4D Interpolation

Also called: Local plane interpolation, SVO 4D interpolation

## Overview
A method to interpolate multi-resolution volumetric fields (opacity and radiance) stored in a Sparse Voxel Octree (SVO) using local plane samples (function value and spatial gradient) to achieve quadratic accuracy in 3D space and linear accuracy in Level-of-Detail (LoD) space [S1, unofficial]. It sets itself apart from standard trilinear interpolation by allowing field extrema to be positioned continuously in 3D space rather than being fixed to discrete node centers, which is critical for fine geometry reconstruction from coarse initial SVOs [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{q} = [\mathbf{x}, d(\mathbf{q})] \in \mathbb{R}^4$, where $\mathbf{x}$ is the 3D spatial position and $d(\mathbf{q})$ is the depth (LoD) level [S1, unofficial]. An SVO where each node $n_j$ stores a local plane defined by a function value $f_0(\mathbf{x}_j, d_j)$ and a spatial gradient $\nabla f(\mathbf{x}_j, d_j)$ at its center $\mathbf{x}_j$ and depth $d_j$ [S1, unofficial].
*   **Output:** The interpolated field value $f(\mathbf{q})$ [S1, unofficial].

**Data Structures:**
Each SVO node stores:
1.  Center position $\mathbf{x}_j \in \mathbb{R}^3$ [S1, unofficial].
2.  Tree depth $d_j \in \mathbb{Z}$ [S1, unofficial].
3.  Function value $f_0 \in \mathbb{R}$ (or $\mathbb{R}^3$ for radiance) [S1, unofficial].
4.  Spatial gradient $\nabla f \in \mathbb{R}^3$ [S1, unofficial].

**Steps:**
1.  **Identify Neighbors:** Determine the 16 neighboring nodes $\mathcal{N}_{16}(\mathbf{q})$ surrounding the query point $\mathbf{q}$ in 4D space [S1, unofficial]. These consist of the 8 spatial neighbors at the current LoD level and the 8 spatial neighbors at the adjacent lower LoD level [S1, unofficial].
2.  **Determine LoD Levels:** Identify the two surrounding LoD levels $l$ and $l-1$ based on the query depth $d(\mathbf{q})$ [S1, unofficial]. The levels are chosen according to the Nyquist sampling theorem to avoid aliasing: $\sigma_n \leq \sigma(t) < 0.5 \cdot \sigma_n$, where $\sigma_n$ is the node size and $\sigma(t)$ is the scene sampling distance [S1, unofficial]. If the tree is not deep enough for the required depth, a lower depth is used, resulting in a "blurry" result [S1, unofficial].
3.  **Compute 3D Weights:** For each of the two LoD levels ($l$ and $l-1$), compute trilinear interpolation weights $w_{3\mathbf{D}}$ based on the Euclidean distance of the query $\mathbf{x}$ to the 8 surrounding node centers $\mathbf{x}_j$ at that specific tree level [S1, unofficial].
4.  **Compute LoD Weights:** Compute linear blending weights $w_{\text{LoD}}$ based on the distance of the query depth $d(\mathbf{q})$ to the depths of the two surrounding 8-neighborhoods (levels $l$ and $l-1$) [S1, unofficial].
5.  **Calculate 4D Weights:** Combine the weights: $w_{4\mathbf{D}}(\mathbf{q}, \mathbf{n}_j) = w_{\text{LoD}}(d(\mathbf{q}), d_j) \cdot w_{3\mathbf{D}}(\mathbf{x}, \mathbf{x}_j)$ [S1, unofficial].
6.  **Interpolate Field Value:** Sum the contributions of all 16 neighbors using the local plane approximation:
    $$f(\mathbf{q}) = \sum_{j \in \mathcal{N}_{16}(\mathbf{q})} w_{4\mathbf{D}}(\mathbf{q}, \mathbf{n}_j) \cdot (f_0(\mathbf{x}_j, d_j) + \Delta \mathbf{x} \cdot \nabla f(\mathbf{x}_j, d_j))$$
    where $\Delta \mathbf{x} = \mathbf{x} - \mathbf{x}_j$ is the distance vector from the node center to the query position [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def plane_based_quadratic_4d_interpolation(query_x, query_depth, nodes_l, nodes_l_minus_1):
    """
    Interpolate field value at query point using plane-based 4D interpolation.
    Args:
        query_x: 3D vector (x, y, z) of the query point.
        query_depth: Float depth (LoD) of the query point.
        nodes_l: List of 8 SVO nodes at level l.
        nodes_l_minus_1: List of 8 SVO nodes at level l-1.
    Returns:
        Interpolated field value f(q).
    """
    result = 0.0

    # Determine levels l and l-1 based on Nyquist criterion [S1, unofficial].
    # Not given in the sources.

    # Compute 3D trilinear weights for level l [G]
    weights_l = compute_trilinear_weights(query_x, nodes_l)
    # Compute 3D trilinear weights for level l-1 [G]
    weights_l_minus_1 = compute_trilinear_weights(query_x, nodes_l_minus_1)

    # Compute LoD linear weight for level l [G]
    w_lod_high = (query_depth - nodes_l_minus_1[0].depth) / (nodes_l[0].depth - nodes_l_minus_1[0].depth)
    w_lod_low = 1.0 - w_lod_high

    # Process nodes at level l
    for i, node in enumerate(nodes_l):
        w_4d = w_lod_high * weights_l[i]
        dx = query_x - node.center
        local_val = node.f0 + dot(dx, node.grad)
        result += w_4d * local_val

    # Process nodes at level l-1
    for i, node in enumerate(nodes_l_minus_1):
        w_4d = w_lod_low * weights_l_minus_1[i]
        dx = query_x - node.center
        local_val = node.f0 + dot(dx, node.grad)
        result += w_4d * local_val

    return result

def compute_trilinear_weights(query_x, nodes):
    """
    Compute trilinear interpolation weights for 8 surrounding nodes [G].
    Assumes nodes are ordered corresponding to corner indices 0..7.
    """
    min_x = min(n.center[0] for n in nodes)
    max_x = max(n.center[0] for n in nodes)
    min_y = min(n.center[1] for n in nodes)
    max_y = max(n.center[1] for n in nodes)
    min_z = min(n.center[2] for n in nodes)
    max_z = max(n.center[2] for n in nodes)

    dx = max_x - min_x
    dy = max_y - min_y
    dz = max_z - min_z

    fx = 0.5 if dx == 0 else (query_x[0] - min_x) / dx
    fy = 0.5 if dy == 0 else (query_x[1] - min_y) / dy
    fz = 0.5 if dz == 0 else (query_x[2] - min_z) / dz

    fx = max(0.0, min(1.0, fx))
    fy = max(0.0, min(1.0, fy))
    fz = max(0.0, min(1.0, fz))

    sfx = 1.0 - fx
    sfy = 1.0 - fy
    sfz = 1.0 - fz

    weights = [0.0] * 8
    for i, node in enumerate(nodes):
        ix = 1 if node.center[0] >= (min_x + max_x) / 2 else 0
        iy = 1 if node.center[1] >= (min_y + max_y) / 2 else 0
        iz = 1 if node.center[2] >= (min_z + max_z) / 2 else 0
        corner_idx = ix + 2 * iy + 4 * iz

        w = 1.0
        if ix == 0: w *= sfx
        else: w *= fx
        if iy == 0: w *= sfy
        else: w *= fy
        if iz == 0: w *= sfz
        else: w *= fz
        weights[corner_idx] = w
    return weights
```

**Parameters:**
*   **Nyquist Criterion:** The selection of LoD levels is governed by $\sigma_n \leq \sigma(t) < 0.5 \cdot \sigma_n$ [S1, unofficial].
*   **Border Plane:** For sparse regions where SVO nodes are missing, a globally constant "border" plane representing free space substitutes the data of all missing neighbors [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Insufficient Tree Depth:** If the SVO is not deep enough to support the required LoD levels for the query, a lower depth is used, resulting in a "blurry" query result [S1, unofficial].
*   **Sparse Regions:** Missing nodes are replaced by a constant border plane [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Requires searching for 16 neighbors and performing 16 local plane evaluations with trilinear and linear weight calculations [S1, unofficial]. The complexity is constant with respect to the total number of nodes, but depends on the local density of the SVO [G].
*   **Memory Complexity:** Each node stores an additional gradient vector $\nabla f$ compared to simple value storage [S1, unofficial].
*   **Strengths:** Allows field extrema to be positioned continuously in 3D space, improving geometry reconstruction from coarse SVOs compared to methods that only optimize direct function samples [S1, unofficial].
*   **Limitations:** Requires storing gradients. Performance may degrade in sparse regions if not handled efficiently with the border plane [S1, unofficial].
*   **When to use:** When high-quality interpolation of multi-resolution volumetric fields is needed, especially when the initial SVO is coarse and fine geometry reconstruction is critical [S1, unofficial].
*   **When not to use:** If memory is extremely constrained and gradients cannot be stored, or if the SVO is very dense and simple trilinear interpolation is sufficient [G].

## Background
Developed for interpolating multi-resolution volumetric fields in Sparse Voxel Octrees [S1, unofficial]. It builds on the concept of Sparse Voxel Octrees and extends them with gradient information to enable higher-order interpolation [S1, unofficial]. The method is analogous to sampling mipmap textures but in 4D (3D space + LoD) [S1, unofficial].

## Sources
[S1] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
