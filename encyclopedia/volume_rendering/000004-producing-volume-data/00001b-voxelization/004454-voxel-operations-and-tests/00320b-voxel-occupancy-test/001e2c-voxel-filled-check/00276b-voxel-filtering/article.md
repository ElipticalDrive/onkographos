# Voxel Filtering
Also called: Voxel Predicate Filter
## Overview
Voxel Filtering iterates over a voxel grid and returns a list of linear indices for voxels that satisfy a user-defined predicate function [S1, unofficial]. It solves the problem of isolating specific subsets of voxels based on arbitrary conditions, serving as a general-purpose selection mechanism [G].
## How it works
**Inputs:**
- `grid`: A 1D or 3D array of voxel data (type `CellType`) [G].
- `predicate`: A callable function `func(cell: CellType) -> bool` that evaluates whether a voxel satisfies the selection condition [S1, unofficial].

**Outputs:**
- `indices`: A list of linear indices corresponding to voxels where `predicate` returns `true` [S1, unofficial].

**Data Structures:**
- The output is a dynamic array of integers. The size is not known a priori and depends on the selectivity of the predicate [G].

**Steps:**
1. Initialize an empty output vector `result` [G].
2. Determine the total number of voxels $N$ in the grid [G].
3. Loop over all elements in the data array from index $i = 0$ to $N-1$:
   a. Retrieve the voxel value $v = \text{grid}[i]$ [G].
   b. Evaluate the predicate: $b = \text{predicate}(v)$ [S1, unofficial].
   c. If $b$ is `true`, append $i$ to `result` [S1, unofficial].
4. Return `result` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_filtering(grid, predicate):
    """
    Filters voxels based on a predicate function.
    
    Args:
        grid: List or array of voxel values (CellType).
        predicate: Function taking a voxel value and returning a boolean.
        
    Returns:
        List of linear indices where predicate is True.
    """
    result = []
    n = len(grid)
    for i in range(n):
        if predicate(grid[i]):
            result.append(i)
    return result
```

**Parameters:**
- `predicate`: A callable that takes a single voxel (`CellType`) as input and returns a boolean indicating whether the voxel satisfies the condition [S1, unofficial].

**Edge Cases and Pitfalls:**
- If the predicate is always false, the output is an empty list [G].
- If the predicate is always true, the output contains all indices $0 \dots N-1$ [G].
## Subtopics

### [Sample Uniform and Occupied Cells](4651-sample-uniform-and-occupied-cells.md)
This method generates a mixed set of voxel indices for volume rendering by combining uniformly random samples with samples drawn from occupied (non-empty) cells. It addresses the need to balance exploration of the entire volume space with focused sampling on visible geometry, filtering out cells with invalid density values (specifically -1). It differs from [Volume Subset Extraction](5602-volume-subset-extraction.md) by returning a fixed-size random subset rather than all valid cells, and from [Empty-Brick Threshold Calculation](8812-empty-brick-threshold-calculation.md) by operating on individual cells rather than hierarchical bricks.

### [Volume Subset Extraction](5602-volume-subset-extraction.md)
Volume Subset Extraction reduces a dense 3D voxel grid to a sparse set of voxels that satisfy a user-defined predicate, typically based on a transfer function evaluating density and gradient. It solves the problem of rendering or processing large volumes by discarding empty or irrelevant voxels, storing the result as a 2D array of splat rows to enable efficient front-to-back or back-to-front traversal. It differs from [Voxel Filtering](4035-voxel-filtering.md) by specifically structuring the output for splat-based rendering pipelines rather than returning a flat list of indices, and from [Sample Uniform and Occupied Cells](4651-sample-uniform-and-occupied-cells.md) by using a continuous transfer function threshold rather than simple occupancy checks.

### [Empty-Brick Threshold Calculation](8812-empty-brick-threshold-calculation.md)
Computes the voxel intensity threshold below which a volume brick is considered empty and can be skipped during streaming.

### [Connected Component Labeling for Voxel Filtering](14971-connected-component-labeling-for-voxel-filtering.md)
Connected Component Labeling for Voxel Filtering identifies spatially connected subsets of voxels in a 3D grid and removes components smaller than a specified threshold, effectively despeckling segmentation noise or isolating the largest object of interest. Unlike simple bit-packing for ID generation which assigns arbitrary identifiers, this method explicitly links adjacent voxels to form maximal connected clusters, allowing for size-based retention or rejection. It serves as a post-processing step on boolean voxel grids to clean up artifacts before downstream operations like meshing or ray casting.

### Grid Homogenization
Sets all non-empty voxels to `VOXEL_FREE`, effectively removing fragment IDs and marking all occupied space as free [S2, unofficial]. It iterates over all voxels and, if a voxel is not `VOXEL_EMPTY`, sets its value to `VOXEL_FREE` [S2, unofficial].

### Voxel Filtering by Value Range
Selects grid cells based on two disjoint value ranges for a physical property [S3]. For example, in hurricane timestep visualization, it selects cells where pressure satisfies: $(-200 \le \text{pressure} \le 20) \lor (500 \le \text{pressure} \le 1000)$, where pressure is measured in Pascal units [S3].

## Operating characteristics
Not given in the sources.
## Background
Voxel Filtering is a fundamental operation in voxel-based data processing, often used in the context of 3D Gaussian Splatting optimization pipelines for pruning and densification [S1, unofficial]. It is also applied in scientific visualization for query-driven selection of data points in adaptive mesh refinement (AMR) grids [S3]. The concept of filtering based on predicates is general and appears in various forms across graphics and scientific computing [G].
## Sources
[S1] 3DGS-FLoD/flod, https://github.com/3DGS-FLoD/flod, fetched 2026-10-27 (unofficial)
[S2] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S3] Query-Driven Visualization of Time-Varying Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc897115/?q=amr volume rendering, fetched 2026-10-28
