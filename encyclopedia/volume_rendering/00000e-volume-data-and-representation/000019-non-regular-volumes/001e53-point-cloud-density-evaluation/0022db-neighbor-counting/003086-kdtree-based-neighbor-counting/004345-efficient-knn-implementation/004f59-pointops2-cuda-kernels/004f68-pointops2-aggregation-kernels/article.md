# PointOps2 Aggregation Kernels


## Overview
PointOps2 Aggregation Kernels perform weighted feature aggregation over point cloud neighborhoods, incorporating relative position offsets into the feature update [S1, unofficial]. It solves the problem of efficiently computing $\sum w_i (f_i + \Delta p_i)$ for each point and its neighbors on GPU [S1, unofficial]. The method consists of two CUDA kernels: a forward pass that computes the aggregated features and a backward pass that computes gradients for the input features, relative positions, and aggregation weights [S1, unofficial].

## How it works
### Inputs and Outputs
**Forward Pass:**
* `input`: Tensor of shape $(n, c)$, containing features for $n$ points with feature dimension $c$ [S1, unofficial].
* `position`: Tensor of shape $(n, nsample, c)$, containing relative position offsets for each neighbor [S1, unofficial].
* `weight`: Tensor of shape $(n, nsample, w_c)$, containing learnable or computed weights. $w_c$ is the weight feature dimension [S1, unofficial].
* `idx`: Tensor of shape $(n, nsample)$, containing integer indices into the `input` tensor for each neighbor [S1, unofficial].
* **Output:** `output` tensor of shape $(n, c)$ [S1, unofficial].

**Backward Pass:**
* **Inputs:** Gradients of the output $\frac{\partial L}{\partial output}$, and the forward pass tensors (`input`, `position`, `weight`, `idx`) [S1, unofficial].
* **Outputs:**
    * `grad_input`: Tensor of shape $(n, c)$ [S1, unofficial].
    * `grad_position`: Tensor of shape $(n, nsample, c)$ [S1, unofficial].
    * `grad_weight`: Tensor of shape $(n, nsample, w_c)$ [S1, unofficial].

### Parameters
* $n$: Number of points.
* $nsample$: Number of neighbors per point.
* $c$: Feature dimension of input.
* $w_c$: Feature dimension of weight. Often $w_c = c$ or $w_c = 1$ [S1, unofficial].

### Data Structures and Layout
The tensors are stored in row-major (C-style) contiguous memory layouts typical for PyTorch tensors on CUDA [G].
* `input[i, j]` is at index $i \cdot c + j$ [G].
* `position[i, k, j]` is at index $i \cdot nsample \cdot c + k \cdot c + j$ [G].
* `weight[i, k, j]` is at index $i \cdot nsample \cdot w_c + k \cdot w_c + j$ [G].
* `idx[i, k]` is at index $i \cdot nsample + k$ [G].

### Algorithm Steps

#### Forward Pass
For each output element indexed by a global thread ID `index`:
1. Calculate the feature channel index: $c\_idx = index \pmod c$ [S1, unofficial].
2. Calculate the point index: $n\_idx = \lfloor index / c \rfloor$ [S1, unofficial].
3. Initialize `output[index]` to $0.0$ [S1, unofficial].
4. Loop over neighbors $nsample\_idx$ from $0$ to $nsample - 1$:
    a. Retrieve the neighbor index: $neighbor\_idx = idx[n\_idx, nsample\_idx]$ [S1, unofficial].
    b. Calculate the index into the `input` tensor for the neighbor's feature: $input\_idx = neighbor\_idx \cdot c + c\_idx$ [S1, unofficial].
    c. Calculate the index into the `position` tensor for the neighbor's relative position: $position\_idx = (n\_idx, nsample\_idx, c\_idx)$ [S1, unofficial].
    d. Calculate the index into the `weight` tensor: $weight\_idx = (n\_idx, nsample\_idx, c\_idx \pmod {w_c})$ [S1, unofficial].
    e. Update the output:
        $$ output[index] \leftarrow output[index] + (input[input\_idx] + position[position\_idx]) \cdot weight[weight\_idx] $$

#### Backward Pass
For each output element indexed by `index`:
1. Calculate $c\_idx$, $n\_idx$ as in the forward pass [S1, unofficial].
2. Loop over neighbors $nsample\_idx$ from $0$ to $nsample - 1$:
    a. Retrieve $neighbor\_idx$, $input\_idx$, $position\_idx$, $weight\_idx$ as in the forward pass [S1, unofficial].
    b. Compute the gradient value propagated to the sum: $grad\_val = grad\_output[index] \cdot weight[weight\_idx]$ [S1, unofficial].
    c. Compute the gradient contribution for the input feature [S1, unofficial]. Since multiple points may share the same neighbor index in `idx`, use atomic addition:
        $$ grad\_input[input\_idx] \leftarrow grad\_input[input\_idx] + grad\_val $$
    d. Set the gradient contribution for the position:
        $$ grad\_position[position\_idx] \leftarrow grad\_val $$
    e. Compute the gradient contribution for the weight using atomic addition:
        $$ grad\_weight[weight\_idx] \leftarrow grad\_weight[weight\_idx] + grad\_val \cdot (input[input\_idx] + position[position\_idx]) $$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def aggregation_forward_cuda(input, position, weight, idx, n, nsample, c, w_c):
    output = torch.zeros((n, c), device=input.device, dtype=input.dtype)
    for index in range(n * c):
        c_idx = index % c
        n_idx = index // c
        output[index] = 0.0
        for nsample_idx in range(nsample):
            neighbor_idx = idx[n_idx, nsample_idx]
            input_idx = neighbor_idx * c + c_idx
            position_idx = (n_idx, nsample_idx, c_idx)
            weight_idx = (n_idx, nsample_idx, c_idx % w_c)
            output[index] += (input[input_idx] + position[position_idx]) * weight[weight_idx]
    return output

def aggregation_backward_cuda(grad_output, input, position, weight, idx, n, nsample, c, w_c):
    grad_input = torch.zeros_like(input)
    grad_position = torch.zeros_like(position)
    grad_weight = torch.zeros_like(weight)
    for index in range(n * c):
        c_idx = index % c
        n_idx = index // c
        for nsample_idx in range(nsample):
            neighbor_idx = idx[n_idx, nsample_idx]
            input_idx = neighbor_idx * c + c_idx
            position_idx = (n_idx, nsample_idx, c_idx)
            weight_idx = (n_idx, nsample_idx, c_idx % w_c)
            grad_val = grad_output[index] * weight[weight_idx]
            grad_input[input_idx] += grad_val  # atomicAdd in CUDA
            grad_position[position_idx] = grad_val
            grad_weight[weight_idx] += grad_val * (input[input_idx] + position[position_idx])  # atomicAdd in CUDA
    return grad_input, grad_position, grad_weight
```

### Edge Cases and Pitfalls
* **Zero Initialization:** The forward pass output tensor must be zero-initialized before accumulation [S1, unofficial]. The backward pass gradient tensors must also be zero-initialized before accumulation [G].
* **Weight Dimension Mismatch:** The implementation handles cases where $w_c \neq c$ by using modulo indexing ($c\_idx \pmod {w_c}$) [S1, unofficial]. This indexing scheme must be consistent between forward and backward passes [G].
* **Atomic Race Conditions:** In the CUDA implementation, `grad_input` and `grad_weight` are updated using atomic operations to handle concurrent writes from multiple threads [S1, unofficial].

## Subtopics

### Gaussian Splatting Feature Aggregation
Aggregates features from nearby 3D Gaussians for query points using multivariate Gaussian probability density weights [S2, unofficial]. It differs from the standard PointOps2 aggregation by using geometric covariance-based weights rather than learned linear weights [S2, unofficial]. It is chosen when rendering or querying features from a 3D Gaussian Splatting representation [S2, unofficial]. The weights are computed as $w_i = (2\pi)^{-3/2} |\Sigma_i|^{-1/2} \exp\left(-\frac{1}{2} (p - \mu_i)^T \Sigma_i^{-1} (p - \mu_i)\right)$, where $\Sigma_i$ is the covariance of the $i$-th neighbor, $|\Sigma_i|$ is its determinant, and $p$ is the query point [S2, unofficial]. Inputs include precomputed determinants and inverse covariances to avoid per-query matrix inversion [S2, unofficial]. A pitfall is ensuring the determinant is positive to prevent division by zero or NaN in the weight calculation [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The PointOps2 library provides efficient CUDA kernels for point cloud operations, including aggregation, KNN query, and furthest point sampling, exposed via a PyTorch C++ extension [S1, unofficial].

## Sources
[S1] LogosIntelligenceLab/4d-gaussian-splatting, https://github.com/LogosIntelligenceLab/4d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] xmed-lab/DIF-Gaussian, https://github.com/xmed-lab/DIF-Gaussian, fetched 2026-10-27 (unofficial)
