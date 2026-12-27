# PointOps2 CUDA Kernels

Also called: Point Subtraction, PointOps2, Shape Encoder

## Overview
PointOps2 CUDA Kernels provide GPU-accelerated operations for point cloud processing, exposing PyTorch C++ extensions for neighbor-based computations [S2, unofficial]. This article details the **Point Subtraction** operation, which computes the difference between features of neighboring points and a reference point [S2, unofficial]. It serves as a fundamental building block for point cloud encoders, such as the Shape Encoder in generative texture models [S1]. Unlike sibling methods like [Efficient Local kNN](10975-efficient-local-knn.md) and [K-Nearest Neighbors Query](13918-k-nearest-neighbors-query.md) which focus on spatial search, PointOps2 assumes pre-computed indices and focuses on efficient feature transformation on the GPU [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   `input1`: Tensor of shape $(n, c)$, containing features for $n$ reference points [S2, unofficial].
*   `input2`: Tensor of shape $(n, c)$, containing features for the neighbors [S2, unofficial].
*   `idx`: Tensor of shape $(n, nsample)$, containing the indices of the $nsample$ nearest neighbors for each of the $n$ points [S2, unofficial].
*   **Output**: Tensor of shape $(n, nsample, c)$, where each element is $input1[i] - input2[idx[i, j]]$ [S2, unofficial].

**Data Structures:**
*   The implementation uses contiguous PyTorch tensors [S2, unofficial]. Not given in the sources.

**Algorithm (Forward Pass):**
1. For each point $i$ from $0$ to $n-1$:
2. For each neighbor index $j$ from $0$ to $nsample-1$:
3. Let $k = idx[i, j]$.
4. Compute the difference vector $d_{i,j} = input1[i] - input2[k]$ [S2, unofficial].
5. Store $d_{i,j}$ in $output[i, j]$.

**Algorithm (Backward Pass):**
1. Initialize gradients `grad_input1` and `grad_input2` to zeros with shapes matching `input1` and `input2` [S2, unofficial].
2. For each point $i$ from $0$ to $n-1$:
3. For each neighbor index $j$ from $0$ to $nsample-1$:
4. Let $k = idx[i, j]$.
5. Let $g_{i,j} = grad\_output[i, j]$.
6. Add $g_{i,j}$ to `grad_input1[i]`.
7. Subtract $g_{i,j}$ from `grad_input2[k]` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def subtraction_forward(input1, input2, idx):
    """
    Computes input1[i] - input2[idx[i, j]] for all i, j.
    input1: list of lists (n, c)
    input2: list of lists (n, c)
    idx: list of lists (n, nsample)
    Returns: list of lists (n * nsample, c)
    """
    n = len(input1)
    c = len(input1[0])
    nsample = len(idx[0])
    output = [[0.0] * c for _ in range(n * nsample)]
    for i in range(n):
        for j in range(nsample):
            k = idx[i][j]
            for d in range(c):
                output[i * nsample + j][d] = input1[i][d] - input2[k][d]
    return output

def subtraction_backward(grad_output, idx):
    """
    Computes gradients for input1 and input2.
    grad_output: list of lists (n * nsample, c)
    idx: list of lists (n, nsample)
    Returns: grad_input1 (n, c), grad_input2 (n, c)
    """
    n = len(idx)
    c = len(grad_output[0])
    nsample = len(idx[0])
    grad_input1 = [[0.0] * c for _ in range(n)]
    grad_input2 = [[0.0] * c for _ in range(n)]
    for i in range(n):
        for j in range(nsample):
            k = idx[i][j]
            for d in range(c):
                g = grad_output[i * nsample + j][d]
                grad_input1[i][d] += g
                grad_input2[k][d] -= g
    return grad_input1, grad_input2
```

**Parameters:**
*   `nsample`: The number of neighbors to consider. Not given in the sources.
*   `c`: The feature dimension. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Duplicate Indices**: If `idx` contains duplicate indices for a single point, the backward pass for `input2` will accumulate gradients for that neighbor multiple times [G].
*   **Out-of-Bounds Indices**: The implementation assumes `idx` contains valid indices within the range $[0, n-1]$; out-of-bounds access causes CUDA errors or undefined behavior [G].
*   **Precision**: Using float16 may lead to precision loss in the subtraction if the features have large magnitudes [G].

## Subtopics

### [PointOps2 Aggregation Kernels](13922-pointops2-aggregation-kernels.md)
PointOps2 Aggregation Kernels perform weighted feature aggregation over point cloud neighborhoods, incorporating relative position offsets into the feature update. It solves the problem of efficiently computing $\sum w_i (f_i + \Delta p_i)$ for each point and its neighbors on GPU. The method consists of two CUDA kernels: a forward pass that computes the aggregated features and a backward pass that computes gradients for the input features, relative positions, and aggregation weights.

### [Point Grouping](13932-point-grouping.md)
Point Grouping is a method to gather features for neighboring points based on pre-computed indices, implemented via the CUDA kernel `grouping_forward_cuda`.

## Operating characteristics
Not given in the sources.

## Background
The PointOps2 library provides a collection of CUDA kernels for point cloud operations including KNN query, furthest point sampling, grouping, interpolation, subtraction, aggregation, attention mechanisms, and relative position encoding, exposed via a PyTorch C++ extension [S2, unofficial]. The specific "Shape Encoder" component, which utilizes a PointNet architecture from [21], was described in the context of learning texture representations in function space [S1]. It takes a point cloud sampled from an input 3D shape (typically a triangular mesh) and produces a fixed-dimensional shape embedding [S1].

## Sources
[S1] Texture Fields: Learning Texture Representations in Function Space, https://doi.org/10.1109/iccv.2019.00463, fetched 2026-10-26
[S2] LogosIntelligenceLab/4d-gaussian-splatting, https://github.com/LogosIntelligenceLab/4d-gaussian-splatting, fetched 2026-10-27 (unofficial)
