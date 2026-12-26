# Point Grouping


## Overview
Point Grouping is a method to gather features for neighboring points based on pre-computed indices, implemented via the CUDA kernel `grouping_forward_cuda` [S1, unofficial].

## How it works
**Inputs:**
1. `input`: Tensor of shape $(n, c)$ containing features for $n$ points [S1, unofficial].
2. `idx`: Tensor of shape $(m, \text{nsample})$ containing indices into `input` [S1, unofficial].

**Outputs:**
1. `output`: Tensor of shape $(m, \text{nsample}, c)$ containing the gathered features [S1, unofficial].

**Data Structures:**
- `input` stores features in row-major order [G].
- `idx` stores integer indices mapping to rows in `input` [G].
- `output` is allocated with dimensions $m \times \text{nsample} \times c$ [G].

**Steps:**
1. **Forward Pass:** Call the CUDA kernel `pointops_cuda.grouping_forward_cuda` to gather features [S1, unofficial].
2. **Backward Pass:** Call the CUDA kernel `pointops_cuda.grouping_backward_cuda` to scatter gradients [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def point_grouping_forward(input_features, idx):
    # input_features: (n, c), idx: (m, nsample)
    # output: (m, nsample, c)
    m, nsample, c = len(idx), len(idx[0]), len(input_features[0])
    output = [[None] * nsample for _ in range(m)]
    for i in range(m):
        for j in range(nsample):
            p = idx[i][j]
            if p < 0 or p >= len(input_features):
                raise IndexError("Index out of bounds") [G]
            output[i][j] = input_features[p]
    return output

def point_grouping_backward(grad_output, idx, n, c):
    # grad_output: (m, nsample, c), idx: (m, nsample)
    # grad_input: (n, c)
    grad_input = [[0.0] * c for _ in range(n)]
    m, nsample = len(idx), len(idx[0])
    for i in range(m):
        for j in range(nsample):
            p = idx[i][j]
            for k in range(c):
                grad_input[p][k] += grad_output[i][j][k]
    return grad_input
```

**Parameters:**
- `nsample`: Number of neighbors per query point. Not given in the sources.
- `c`: Feature dimension. Not given in the sources.

**Edge Cases and Pitfalls:**
- Not given in the sources.

## Subtopics

### [Query and Group](13948-query-and-group.md)
Combines neighbor querying and feature grouping into a single operation, computing relative coordinates optionally. It serves as the foundational data gathering primitive for Point Grouping, enabling local feature aggregation by assembling neighborhood tensors from sparse source data. Use it when local feature aggregation from pre-computed indices is required without radius constraints.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] LogosIntelligenceLab/4d-gaussian-splatting, https://github.com/LogosIntelligenceLab/4d-gaussian-splatting, fetched 2026-10-27 (unofficial)
