# Group-wise Projection Release

Also called: Compact gradients with group-wise release

## Overview
Group-wise projection release is a memory optimization for 3D Gaussian Splatting training that reduces peak memory usage by processing projections in fixed 3×3 groups and releasing them immediately [S1, unofficial]. It builds on Williams Distributed Projection by introducing fine-grained buffer release to manage the working set under a strict 128 MiB Leaf budget [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Gaussian parameters, projection data, and a Leaf memory budget [S1, unofficial].
*   **Output:** Accumulated parameter gradients, which remain in memory until the view update [S1, unofficial].

**Data Structures:**
*   **Leaf Budget:** A fixed memory limit of 128 MiB [S1, unofficial].
*   **Projection Groups:** Data partitioned into 3×3 groups of pixels or tiles [S1, unofficial].
*   **Parameter Gradients:** A dense buffer that accumulates gradients across groups [S1, unofficial].

**Steps:**
1.  Partition the projection task into 3×3 groups [S1, unofficial].
2.  Compute projection data and gradients for the current group [S1, unofficial].
3.  Accumulate the computed gradients into the dense parameter gradient buffer [S1, unofficial].
4.  Release the memory associated with the current projection group [S1, unofficial].
5.  Iterate through all groups until processing is complete [S1, unofficial].
6.  Apply the accumulated gradients during the view update [S1, unofficial].

**Formulas:** Not given in the sources.

**Parameters:**
*   **Group Size:** 3×3 [S1, unofficial].
*   **Leaf Budget:** 128 MiB [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Accumulated Gradients:** Parameter gradients remain in memory until the view update, forming the base memory footprint and potentially becoming the dominant consumer [S1, unofficial].
*   **Precision:** Not given in the sources.
*   **Boundaries:** The 128 MiB budget must be respected during processing [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def group_wise_projection_release(gaussian_params, projection_data, leaf_budget=128 * 1024 * 1024):
    # Initialize dense parameter gradient buffer [G]
    param_gradients = [0.0] * len(gaussian_params)
    # Partition projection into 3x3 groups [G]
    groups = [projection_data[i:i+9] for i in range(0, len(projection_data), 9)]
    for group in groups:
        # Compute projection data and gradients for the current group [G]
        group_proj, group_grads = compute_group_projection(group)
        # Accumulate gradients into the dense buffer [S1, unofficial]
        for i in range(len(param_gradients)):
            param_gradients[i] += group_grads[i]
        # Release current group's projection data [S1, unofficial]
        del group_proj
        # Enforce Leaf budget constraint [S1, unofficial]
        # Memory tracking is implementation-specific [G]
    # Apply accumulated gradients during the view update [S1, unofficial]
    # Exact update logic is not specified in the sources [G]
    return param_gradients

def compute_group_projection(group):
    # Standard projection and gradient computation for the group [G]
    return group, [0.0] * len(group)
```

## Subtopics

### Candidate-indexed Projection
Candidate-indexed projection is a variant that uses candidate indexing to reduce memory footprint during the backward pass [S1, unofficial]. It applies candidate indexing to lower the working set after Auto Leaf, reducing it to 3.27 GiB and making dense parameter gradients the main memory occupant [S1, unofficial].

## Operating characteristics
*   **Measured Time:** Raises warm-pass time to 12.69 seconds [S1, unofficial].
*   **Measured Memory:** Reduces the working set to 1.31 GiB [S1, unofficial].
*   **Scaling:** Cuts the working set by 83.3% and time by 14.2% relative to the Original baseline on a Bicycle 30K SH3 model with ~6M Gaussians [S1, unofficial].
*   **Strengths:** Significant reduction in peak memory usage, enabling higher resolution training [S1, unofficial].
*   **Limitations:** Increased warm-pass time; parameter gradients become the main memory occupant [S1, unofficial].
*   **When to Use:** When memory is the primary constraint and higher resolution training is required [S1, unofficial].
*   **When Not to Use:** When training speed is more critical than memory usage [S1, unofficial].

## Background
Originating from BoundedGS: Memory-Efficient High-Resolution Training for 3D Gaussian Splatting [S1, unofficial], this method addresses memory bottlenecks in high-resolution training by coordinating buffer lifetimes for rasterization, projection, and gradients [S1, unofficial].

## Sources
[S1] BoundedGS: Memory-Efficient High-Resolution Training for 3D Gaussian Splatting, https://arxiv.org/abs/2610.34233v1, fetched 2026-10-26 (unofficial)
