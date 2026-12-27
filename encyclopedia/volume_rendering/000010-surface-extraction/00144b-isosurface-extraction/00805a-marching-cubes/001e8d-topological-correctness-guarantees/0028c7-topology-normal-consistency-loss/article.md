# Topology/Normal Consistency Loss

Also called: Topology Consistency Loss

## Overview
Topology/Normal Consistency Loss is a differentiable regularization term used in learned Marching Cubes networks to enforce topological correctness and surface normal consistency [S1, unofficial]. It addresses triangle connectivity ambiguity by penalizing configurations where predicted triangle probabilities and their associated normals are inconsistent with valid manifold connections [S1, unofficial].

## How it works
The method computes a loss based on predicted topology logits, expanded triangle probabilities, a connectivity mask, and geometric normals derived from vertex offsets [S1, unofficial]. It operates on a per-voxel basis, aggregating penalties for invalid topological connections [S1, unofficial].

**Inputs:**
*   `topology`: Tensor of shape $(N_{topo}, \dots)$ containing raw logits or scores for valid topology configurations [S1, unofficial].
*   `offset`: Tensor of shape $(N_{verts}, 3)$ containing predicted vertex offsets for the current grid cell, used to compute triangle normals [S1, unofficial].
*   `connected_inner`: Binary or weight matrix indicating valid connections between triangles [S1, unofficial].
*   `topology_to_triangle`: Integer mapping array expanding topology indices to triangle indices [S1, unofficial].

**Outputs:**
*   `loss`: Scalar loss value for the current voxel [S1, unofficial].

**Data Structures:**
*   `connected_inner`: A matrix $W_{conn}$ where $W_{conn}[i, j] = 1$ if triangle $i$ and triangle $j$ can be connected in a valid manifold, and $0$ otherwise [S1, unofficial].
*   `topology_to_triangle`: A lookup table mapping each valid topology configuration index to the set of triangle indices involved [S1, unofficial].

**Steps:**
1.  **Compute Topology Probabilities:** Apply softmax along the topology dimension to obtain probabilities $p_{topo}$ [S1, unofficial].
    $$ p_{topo} = \text{softmax}(topology, \text{dim}=0) $$
2.  **Expand to Triangle Probabilities:** Map topology probabilities to individual triangle probabilities $p_1$ using the `topology_to_triangle` mapping [S1, unofficial].
    $$ p_1 = p_{topo}[topology\_to\_triangle] $$
3.  **Compute Probability Outer Product:** Calculate the outer product of triangle probabilities to form a joint probability matrix [S1, unofficial].
    $$ p_{outer} = p_1 \otimes p_1 $$
4.  **Apply Connectivity Mask:** Multiply the outer product by the connectivity mask to form the weighted connectivity matrix $W$ [S1, unofficial].
    $$ W = p_{outer} \odot connected\_inner $$
5.  **Compute Triangle Normals:** Extract normal vectors for the triangles in the current grid cell using the predicted vertex offsets [S1, unofficial]. Let $N$ be the matrix of these normals, where each row is a normalized normal vector [S1, unofficial].
    $$ n_i = \text{normalize}(\text{offset\_to\_normal}(offset, x, y, z, \text{triangle\_idx})) $$
    $$ N = \begin{bmatrix} n_1^T \\ \vdots \\ n_m^T \end{bmatrix} $$
6.  **Compute Normal Consistency Term:** Calculate the trace of the matrix product involving the weighted connectivity matrix and the normals [S1, unofficial].
    $$ T = \text{tr}(N^T W N) $$
7.  **Compute Loss:** Combine the sum of weights and the trace term to compute the final loss [S1, unofficial].
    $$ L_{\text{topo}} = 2 \sum W - 2 T $$

**Formula:**
$$ L_{\text{topo}} = 2\sum_{i,j} W_{ij} - 2\text{tr}(N^T W N) $$
where $W$ is the probability-weighted connectivity matrix and $N$ contains normalized triangle normals [S1, unofficial].

**Parameters:**
*   `topology_to_triangle`: Integer mapping array that expands topology indices to triangle indices [S1, unofficial].
*   `connected_inner`: Binary or weight matrix indicating valid connections between triangles [S1, unofficial].
*   `offset`: Predicted vertex offsets for the grid cell, used to compute triangle normals [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def topology_normal_consistency_loss(topology_logits, vertex_offsets, connected_inner, topology_to_triangle):
    """
    Compute the Topology/Normal Consistency Loss.
    
    Args:
        topology_logits: List of floats containing topology logits.
        vertex_offsets: List of 3D vectors containing vertex offsets for the grid cell.
        connected_inner: 2D list of floats indicating valid connections between triangles.
        topology_to_triangle: List of integers mapping topology indices to triangle indices.
        
    Returns:
        loss: Scalar loss value.
    """
    # 1. Compute topology probabilities via softmax
    max_val = max(topology_logits)
    exp_logits = [math.exp(t - max_val) for t in topology_logits]
    sum_exp = sum(exp_logits)
    p_topo = [e / sum_exp for e in exp_logits]

    # 2. Expand to triangle probabilities
    p1 = [p_topo[idx] for idx in topology_to_triangle]
    n_tri = len(p1)

    # 3. Compute outer product
    p_outer = [[p1[i] * p1[j] for j in range(n_tri)] for i in range(n_tri)]

    # 4. Apply connectivity mask
    W = [[p_outer[i][j] * connected_inner[i][j] for j in range(n_tri)] for i in range(n_tri)]

    # 5. Compute and normalize normals from vertex offsets
    # offset_to_normal extracts normals for the up to 6 triangles in a voxel from vertex offsets [S1, unofficial]
    norm1 = []
    for i in range(n_tri):
        v0 = vertex_offsets[3*i:3*i+3]
        v1 = vertex_offsets[3*i+3:3*i+6]
        v2 = vertex_offsets[3*i+6:3*i+9]
        e1 = [v1[k] - v0[k] for k in range(3)]
        e2 = [v2[k] - v0[k] for k in range(3)]
        n = [e1[1]*e2[2] - e1[2]*e2[1],
             e1[2]*e2[0] - e1[0]*e2[2],
             e1[0]*e2[1] - e1[1]*e2[0]]
        norm = math.sqrt(sum(x*x for x in n))
        if norm == 0:
            norm1.append([0.0, 0.0, 0.0])
        else:
            norm1.append([x / norm for x in n])

    # 6. Compute trace(N^T W N) = sum_{i,j} W_{ij} (n_i . n_j)
    trace_val = 0.0
    for i in range(n_tri):
        for j in range(n_tri):
            dot_prod = sum(norm1[i][k] * norm1[j][k] for k in range(3))
            trace_val += W[i][j] * dot_prod

    # 7. Compute loss
    sum_W = sum(W[i][j] for i in range(n_tri) for j in range(n_tri))
    loss = 2.0 * sum_W - 2.0 * trace_val
    return loss
```

**Edge Cases and Pitfalls:**
*   **Precision:** The softmax operation can lead to numerical instability if logits are very large or small [G]. Subtracting the maximum logit before exponentiation stabilizes the computation [G].
*   **Boundaries:** Handling of boundary voxels for this specific loss is not given in the sources [S1, unofficial].
*   **Degenerate Input:** If `connected_inner` is all zeros, the loss will be zero, providing no gradient signal [G]. Ensure `connected_inner` correctly represents valid manifold connections [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Provides a differentiable signal for topological correctness, enabling end-to-end training of neural networks for surface extraction [G].
*   **Limitations:** Computationally expensive for high-resolution grids due to the quadratic complexity of the outer product and matrix multiplication [G]. Relies on the accuracy of the predicted offsets and topology logits [G].
*   **When to Use:** When training learned Marching Cubes networks and topological correctness is critical [G].
*   **When Not to Use:** When computational resources are limited or when deterministic topological guarantees are required without training [G].

## Background
The Topology/Normal Consistency Loss was introduced in the context of deep learning for surface extraction, specifically in the `deep_marching_cubes` repository [S1, unofficial]. It aims to address the limitations of standard Marching Cubes by incorporating topological constraints into the learning process [S1, unofficial]. The method builds on the principles of topological correctness guarantees, extending them to a differentiable loss function [S1, unofficial].

## Sources
[S1] yiyiliao/deep_marching_cubes, https://github.com/yiyiliao/deep_marching_cubes, fetched 2026-10-26 (unofficial)
