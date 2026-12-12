# Topology/Normal Consistency Loss

Also called: Topology Consistency Loss

## Overview
This method computes a differentiable loss to enforce consistency between predicted triangle probabilities, connectivity, and surface normals in learned Marching Cubes networks [S1, unofficial]. It addresses triangulation ambiguity by penalizing configurations where probability-weighted connectivity misaligns with geometric normals derived from vertex offsets [S1, unofficial].

## How it works
**Inputs:**
- `offset`: Predicted vertex offsets for the grid cell, used to compute triangle normals [S1, unofficial].
- `topology`: Raw topology probabilities or logits for the grid cell [S1, unofficial].
- `connected_inner`: Binary or weight matrix indicating valid connections between triangles [S1, unofficial].
- `topology_to_triangle`: Integer mapping array that expands topology indices to triangle indices [S1, unofficial].

**Outputs:**
- `loss`: The computed topology/normal consistency loss value [S1, unofficial].

**Data Structures:**
- `topology`: Tensor of shape $(N_{topo},)$ containing raw probabilities or logits for topology states [S1, unofficial].
- `p1`: Tensor of shape $(N_{topo},)$ containing softmax-normalized topology probabilities [S1, unofficial].
- `p1_expanded`: Tensor of shape $(N_{tri},)$ containing triangle probabilities, derived by expanding `p1` using `topology_to_triangle` [S1, unofficial].
- `W`: Matrix of shape $(N_{tri}, N_{tri})$ representing probability-weighted connectivity [S1, unofficial].
- `N`: Matrix of shape $(N_{tri}, 3)$ containing normalized triangle normal vectors [S1, unofficial].

**Steps:**
1. Compute topology probabilities by applying softmax along the first dimension:
   $$ p1 = \text{softmax}(topology, \text{dim}=0) $$
2. Expand topology probabilities to triangle probabilities using the mapping array:
   $$ p1_{expanded}[i] = p1[topology\_to\_triangle[i]] $$
3. Compute the outer product of triangle probabilities to form a joint probability matrix:
   $$ p_{outer} = p1_{expanded} \otimes p1_{expanded} $$
4. Apply the connectivity mask to form the weight matrix $W$:
   $$ W = p_{outer} \odot connected\_inner $$
   where $\odot$ denotes element-wise multiplication [S1, unofficial].
5. Extract normal vectors for the current grid cell using the predicted offsets [S1, unofficial].
6. Normalize the normal vectors along the last dimension (the 3D vector dimension):
   $$ N = \frac{norm1}{\|norm1\|_2} $$
7. Compute the matrix product involving the normals and the weight matrix:
   $$ tmp3 = N^T W N $$
8. Compute the loss term for the cell:
   $$ loss1 = 2 \sum W - 2 \text{tr}(tmp3) $$
   where $\sum W$ is the sum of all elements in $W$, and $\text{tr}(\cdot)$ is the trace operator [S1, unofficial].
9. Accumulate the loss:
   $$ loss = loss + loss1 $$

**Formula:**
The total loss is defined as:
$$ L_{\text{topo}} = 2\sum W - 2\text{tr}(N^T W N) $$
where $W$ is the probability-weighted connectivity matrix and $N$ contains normalized triangle normals [S1, unofficial].

**Parameters:**
- `topology_to_triangle`: Integer mapping array that expands topology indices to triangle indices [S1, unofficial].
- `connected_inner`: Binary or weight matrix indicating valid connections between triangles [S1, unofficial].
- `offset`: Predicted vertex offsets for the grid cell, used to compute triangle normals [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def topology_normal_consistency_loss(offset, topology, connected_inner, topology_to_triangle):
    # Step 1: Compute topology probabilities via softmax along dimension 0
    exp_topo = np.exp(topology - np.max(topology, axis=0, keepdims=True))
    p1 = exp_topo / np.sum(exp_topo, axis=0, keepdims=True)

    # Step 2: Expand topology probabilities to triangle probabilities
    p1_expanded = p1[topology_to_triangle]

    # Step 3: Compute outer product of triangle probabilities
    p_outer = np.outer(p1_expanded, p1_expanded)

    # Step 4: Apply connectivity mask to form weight matrix
    W = np.multiply(p_outer, connected_inner)

    # Step 5: Extract normal vectors for the current grid cell using offsets
    # Sources do not specify the exact offset_to_normal mapping [G]
    norm1 = compute_normals_from_offsets(offset, topology_to_triangle)

    # Step 6: Normalize normal vectors along the last dimension
    norms = np.linalg.norm(norm1, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)  # Guard against division by zero [G]
    N = norm1 / norms

    # Step 7: Compute matrix product
    tmp3 = np.dot(np.dot(N.T, W), N)

    # Step 8: Compute loss term
    sum_W = np.sum(W)
    trace_tmp3 = np.trace(tmp3)
    loss1 = 2.0 * sum_W - 2.0 * trace_tmp3

    return loss1

def compute_normals_from_offsets(offset, topology_to_triangle):
    # Computes normals from vertex positions defined by offsets for each triangle [G]
    v0 = offset[topology_to_triangle[:, 0]]
    v1 = offset[topology_to_triangle[:, 1]]
    v2 = offset[topology_to_triangle[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    return np.cross(e1, e2)
```

**Edge Cases and Pitfalls:**
- Precision issues may arise when normalizing vectors with very small magnitudes. A small epsilon should be added to the denominator in normalization [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
The Topology/Normal Consistency Loss was introduced in the context of deep learning for surface extraction, specifically in the "Deep Marching Cubes" framework [S1, unofficial]. It aims to bridge the gap between differentiable neural network predictions and the topological constraints of Marching Cubes [S1, unofficial]. The method was developed to address the issue of ambiguous faces in learned Marching Cubes by incorporating topological and normal consistency into the loss function [S1, unofficial].

## Sources
[S1] yiyiliao/deep_marching_cubes, https://github.com/yiyiliao/deep_marching_cubes, fetched 2026-10-26 (unofficial)
