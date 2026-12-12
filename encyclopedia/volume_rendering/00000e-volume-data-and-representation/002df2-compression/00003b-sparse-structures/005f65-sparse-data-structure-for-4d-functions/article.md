# Sparse Data Structure for 4D Functions

Also called: Cloud of points representation, Dedicated sparse data structure

## Overview
This method provides a memory-efficient data structure for storing and accessing compressed 4D function values by treating the function as a cloud of points with implicit spatial relations [S1, unofficial]. It solves the problem of high memory consumption in point-connectivity representations for large multidimensional scalar fields by organizing data into a two-level hierarchy: a coarse regular grid and fine cells [S1, unofficial]. It sets itself apart from its siblings by using a hybrid dense/sparse cell strategy based on a filling ratio threshold, optimizing memory consumption to load the entire compressed function into core memory while ensuring interactive reconstruction performance [S1, unofficial].

## How it works
**Inputs:** A 4D function $f_c$ defined on a structured mesh or discretization domain [S1, unofficial].
**Outputs:** A memory layout consisting of a coarse level array $C$, a fine level reference array $F$, and allocated cells (dense or sparse) [S1, unofficial].

**Data Structures:**
1. **Coarse Level ($C$):** A regular 4D array storing points at resolution levels $0 \le j \le l$ [S1, unofficial]. It stores undersampled function values [S1, unofficial].
2. **Fine Level Reference ($F$):** An array of references to allocated cells [S1, unofficial]. Each reference corresponds to a spatial brick between coarse points [S1, unofficial].
3. **Fine Cells:** Allocated only if the cell is non-empty [S1, unofficial]. Two types exist:
    * **Dense Cell:** Stores $f_c$ values in a regular 4D array [S1, unofficial]. Supports $O(1)$ random access [S1, unofficial]. Used when filling ratio $> 50\%$ [S1, unofficial].
    * **Sparse Cell:** Stores a lexicographically sorted array of points [S1, unofficial]. Each point consists of 4 integer indices (coordinates) and one 4-byte float value ($f_c$) [S1, unofficial]. Supports $O(\log M)$ random access, where $M$ is the number of points in the cell [S1, unofficial]. Used when filling ratio $< 50\%$ [S1, unofficial].

**Algorithm:**
1. **Partitioning:** Divide the 4D domain into bricks defined by the coarse grid points [S1, unofficial].
2. **Classification:** For each brick, determine the number of points $M$ belonging to the fine level (points not in the coarse grid) [S1, unofficial].
3. **Cell Type Selection:** Calculate the filling ratio as $M$ divided by the maximum capacity of the brick [S1, unofficial]. If the filling ratio is below $50\%$, allocate a **Sparse Cell** [S1, unofficial]. Otherwise, allocate a **Dense Cell** [S1, unofficial]. The $50\%$ threshold is derived from the cost of storing 4-byte integer indices versus 4-byte float values in a dense array [S1, unofficial].
4. **Storage:**
    * If **Dense**: Store all $f_c$ values in the regular 4D array layout [S1, unofficial].
    * If **Sparse**: Store the $M$ points as a list of tuples `(idx1, idx2, idx3, idx4, value)` and sort this list lexicographically by indices [S1, unofficial].
5. **Reference:** Store a reference to the allocated cell in the fine level array $F$ at the corresponding brick index [S1, unofficial]. Empty cells consume no memory and leave their entry in $F$ unset [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_sparse_4d_structure(domain_points, coarse_stride, brick_size):
    """
    Builds the coarse level C and fine level reference array F.
    domain_points: list of (i, j, k, l, value) tuples
    coarse_stride: spacing between coarse grid points
    brick_size: number of fine steps per brick dimension
    """
    # Determine grid bounds
    max_idx = max(p[0] for p in domain_points)
    coarse_dim = (max_idx // coarse_stride) + 1
    coarse_size = coarse_dim ** 4
    brick_dim = (max_idx // brick_size) + 1
    brick_grid_size = brick_dim ** 4

    # 1. Initialize Coarse Level C and Fine Level Reference F
    C = [0.0] * coarse_size
    F = [None] * brick_grid_size

    # 2. Separate coarse and fine points
    fine_points_by_brick = {}

    for (i, j, k, l, val) in domain_points:
        # Check if point lies on coarse grid
        if i % coarse_stride == 0 and j % coarse_stride == 0 and k % coarse_stride == 0 and l % coarse_stride == 0:
            idx = (i // coarse_stride) + (j // coarse_stride) * coarse_dim + (k // coarse_stride) * (coarse_dim ** 2) + (l // coarse_stride) * (coarse_dim ** 3)
            C[idx] = val
        else:
            # Map to brick index using trivial shifting/masking as per source
            brick_i, brick_j, brick_k, brick_l = i // brick_size, j // brick_size, k // brick_size, l // brick_size
            brick_idx = brick_i + brick_j * brick_dim + brick_k * (brick_dim ** 2) + brick_l * (brick_dim ** 3)
            
            if brick_idx not in fine_points_by_brick:
                fine_points_by_brick[brick_idx] = []
            fine_points_by_brick[brick_idx].append((i, j, k, l, val))

    # 3. Allocate cells and populate F
    for brick_idx, points in fine_points_by_brick.items():
        M = len(points)
        max_points = brick_size ** 4
        filling_ratio = M / max_points

        if filling_ratio < 0.5:
            # Sparse cell: lexicographically sorted array of points
            sorted_points = sorted(points, key=lambda p: (p[0], p[1], p[2], p[3]))
            F[brick_idx] = sorted_points
        else:
            # Dense cell: regular 4D array (flat list)
            dense_grid = [0.0] * max_points
            for (pi, pj, pk, pl, val) in points:
                local_idx = (pi % brick_size) + (pj % brick_size) * brick_size + (pk % brick_size) * (brick_size ** 2) + (pl % brick_size) * (brick_size ** 3)
                dense_grid[local_idx] = val
            F[brick_idx] = dense_grid

    return C, F
```

**Parameters:**
* **Filling Ratio Threshold:** $50\%$. Below this, use sparse cells; above, use dense cells [S1, unofficial].
* **Data Types:** 4-byte integer indices, 4-byte float values [S1, unofficial].

**Edge Cases:**
* **Empty Cells:** Consume no memory [S1, unofficial].
* **Precision:** The method relies on integer indices for coordinates. Ensure indices fit within the chosen integer type [G].

## Subtopics

### [Hierarchical Finite Element Compression Scheme](17906-hierarchical-finite-element-compression-scheme.md)
A uniform 4D compression method that replaces traditional quantization with this sparse structure, using non-overlapping basis functions for efficient hyperslice reconstruction.

### [Interval Set Algorithm](18372-interval-set-algorithm.md)
Reduces memory by storing only "interesting" values in a sorted list, filtering out background data.

## Operating characteristics
* **Time Complexity:** Random access in dense cells is $O(1)$ [S1, unofficial]. Random access in sparse cells is $O(\log M)$, where $M$ is the number of points in the cell [S1, unofficial].
* **Memory Complexity:** Memory usage is proportional to the number of non-empty cells and the number of points stored [S1, unofficial]. Empty cells consume zero memory [S1, unofficial].
* **Strengths:** Enables loading the entire compressed function into core memory while maintaining interactive reconstruction performance [S1, unofficial].
* **Limitations:** The $O(\log M)$ access in sparse cells is slower than dense cells [S1, unofficial]. The structure is optimized for 4D functions specifically [S1, unofficial].

## Background
This structure was designed to address the memory consumption of point-connectivity representations in 4D structured meshes, where 1 point requires 4 indices and 1 element requires 81 points [S1, unofficial]. It treats the function $f_c$ as a cloud of points with implicit relations, organizing them into coarse and fine levels to achieve efficient random access for reconstruction algorithms [S1, unofficial].

## Sources
[S1] A dedicated Compression Scheme for Large Multidimensional Functions Visualization, https://inria.hal.science/inria-00591076v1, fetched 2026-10-26 (unofficial)
