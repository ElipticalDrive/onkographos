# Sparse Data Structure for 4D Functions

Also called: Cloud of points representation, Dedicated sparse data structure

## Overview
This method provides a memory-efficient storage scheme for compressed 4D function values by treating the data as a "cloud of points" with implicit spatial relations [S1, unofficial]. It solves the problem of high memory consumption in structured 4D meshes by organizing points into a two-level hierarchy: a coarse regular grid and a fine level of adaptive cells [S1, unofficial]. It sets itself apart from sibling structures like [Hash Grids](936-hash-grids.md) by using a deterministic spatial partitioning (bricks between coarse points) rather than a hash function, and from [Octree](18524-octree.md) by maintaining a fixed coarse resolution with adaptive fine-grained storage [S1, unofficial].

## How it works
**Inputs:** A 4D function $f_c$ defined on a discrete domain [S1, unofficial].
**Outputs:** A data structure consisting of a coarse array $C$, a reference array $F$, and a collection of cells (dense or sparse) [S1, unofficial].

**Data Structures:**
1. **Coarse Level ($C$):** A regular 4D array storing function values at resolution levels $0 \le j \le l < n$ [S1, unofficial]. This represents an undersampling of the initial discretization [S1, unofficial].
2. **Fine Level Reference ($F$):** A regular array (same dimensions as $C$) storing references to allocated fine cells [S1, unofficial]. Each reference corresponds to the spatial "brick" (hyper-rectangular volume) between coarse points [S1, unofficial].
3. **Fine Cells:** Allocated only if the cell is non-empty [S1, unofficial]. Two types exist:
    * **Dense Cell:** Stores $f_c$ values in a regular 4D array [S1, unofficial]. Provides $O(1)$ random access [S1, unofficial].
    * **Sparse Cell:** Stores a lexicographically sorted array of points [S1, unofficial]. Each point consists of 4 integer indices (coordinates) and one 4-byte float value ($f_c$) [S1, unofficial]. Provides $O(\log M)$ random access, where $M$ is the number of points in the cell [S1, unofficial].

**Algorithm:**
1. **Determine Resolution:** Define the coarse resolution level $l$ [S1, unofficial]. Populate $C$ with $f_c$ values at these coarse grid points [S1, unofficial].
2. **Identify Fine Points:** All points in the domain not present in $C$ are considered fine-level points [S1, unofficial].
3. **Assign to Bricks:** For each fine point, determine which brick (cell) it belongs to based on its coordinates relative to the coarse grid [S1, unofficial]. The brick is defined by the coarse points surrounding the fine point [S1, unofficial].
4. **Count and Classify:** For each brick, count the number of fine points $M$ [S1, unofficial]. Calculate the filling ratio using the following formulas:
    * Let $V_{\text{sparse}}$ be the size of a sparse cell with $M$ points: $V_{\text{sparse}} = M \times (4 \times \text{sizeof(int)} + \text{sizeof(float)})$ [S1, unofficial].
    * Let $V_{\text{dense}}$ be the size of a dense cell: $V_{\text{dense}} = C_{\text{slots}} \times \text{sizeof(float)}$, where $C_{\text{slots}}$ is the total number of slots in the brick's regular 4D array [S1, unofficial].
    * The source specifies a threshold of 50% for 4-byte integers and 4-byte floats [S1, unofficial].
5. **Allocate Cells:**
    * If the cell is empty, allocate no memory [S1, unofficial].
    * If the filling ratio is below the threshold (e.g., 50%), allocate a **Sparse Cell** [S1, unofficial]. Store the $M$ points as $(idx_x, idx_y, idx_z, idx_t, f_c)$ tuples, sorted lexicographically by indices [S1, unofficial].
    * If the filling ratio is above the threshold, allocate a **Dense Cell** [S1, unofficial]. Store the values in a regular 4D array [S1, unofficial].
6. **Update References:** Store the pointer/reference to the allocated cell in the corresponding slot of array $F$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants from source
SIZE_INT = 4  # bytes
SIZE_FLOAT = 4  # bytes
THRESHOLD_RATIO = 0.5

def allocate_cell(points, dense_capacity):
    """
    Determines cell type and allocates memory based on filling ratio.
    points: list of tuples (x, y, z, t, value)
    dense_capacity: total number of slots in the dense cell grid
    """
    m = len(points)
    sparse_size = m * (4 * SIZE_INT + SIZE_FLOAT)
    dense_size = dense_capacity * SIZE_FLOAT

    if sparse_size < dense_size * THRESHOLD_RATIO:
        # Sparse Cell: lexicographically sorted array of points
        points.sort(key=lambda p: (p[0], p[1], p[2], p[3]))
        return {"type": "sparse", "data": points}
    else:
        # Dense Cell: regular 4D array
        dense_array = [None] * dense_capacity
        for (x, y, z, t, val) in points:
            # Standard row-major 4D indexing [G]
            idx = x + y * (dense_capacity // (coarse_x * coarse_y * coarse_z)) + \
                  z * (dense_capacity // (coarse_x * coarse_y)) + t
            dense_array[idx] = val
        return {"type": "dense", "data": dense_array}

def build_structure(domain_points, coarse_resolution):
    """
    domain_points: dict mapping (x,y,z,t) -> value
    coarse_resolution: tuple (cx, cy, cz, ct) defining the coarse grid step
    """
    coarse_x, coarse_y, coarse_z, coarse_t = coarse_resolution
    
    # 1. Populate Coarse Level C
    C = {}
    for (x, y, z, t), val in domain_points.items():
        if x % coarse_x == 0 and y % coarse_y == 0 and \
           z % coarse_z == 0 and t % coarse_t == 0:
            C[(x, y, z, t)] = val
            
    # 2. Initialize Fine Level Reference F
    F = {} 
    
    # 3. Group fine points by brick
    bricks = {}
    
    for (x, y, z, t), val in domain_points.items():
        if (x, y, z, t) in C:
            continue  # Already in coarse level
            
        # Determine brick coordinates
        bx = (x // coarse_x) * coarse_x
        by = (y // coarse_y) * coarse_y
        bz = (z // coarse_z) * coarse_z
        bt = (t // coarse_t) * coarse_t
        
        brick_key = (bx, by, bz, bt)
        if brick_key not in bricks:
            bricks[brick_key] = []
        bricks[brick_key].append((x, y, z, t, val))
        
    # 4. Allocate cells and populate F
    dense_capacity = coarse_x * coarse_y * coarse_z * coarse_t
    
    for brick_key, points in bricks.items():
        cell = allocate_cell(points, dense_capacity)
        F[brick_key] = cell
        
    return C, F
```

**Parameters:**
* **Filling Ratio Threshold:** 50% [S1, unofficial]. This value is derived from the cost comparison of storing 4-byte integer indices versus 4-byte float values [S1, unofficial].
* **Coarse Resolution:** Determines the granularity of the coarse grid $C$ [S1, unofficial]. Not given in the sources.

**Edge Cases and Pitfalls:**
* **Empty Cells:** Consume no memory [S1, unofficial].
* **Precision:** The method relies on integer indices for sparse cells [S1, unofficial]. Ensure indices fit within the chosen integer type [G].
* **Boundary Conditions:** The mapping of fine points to bricks must handle domain boundaries correctly [G].

## Subtopics

### [Hierarchical Finite Element Compression Scheme](17906-hierarchical-finite-element-compression-scheme.md)
A uniform 4D compression method that uses this structure as its foundation, replacing traditional quantization with non-overlapping basis functions to reduce reconstruction cost. Choose it when hyperslice reconstruction of large multidimensional scalar fields is required.

### [Interval Set Algorithm](18372-interval-set-algorithm.md)
A method that reduces memory by storing only "interesting" values in a sorted list, differing by filtering based on value thresholds rather than spatial sparsity. Choose it when visualizing large-scale scientific data on hardware with limited memory.

## Operating characteristics
* **Time Complexity:** Random access in dense cells is $O(1)$ [S1, unofficial]. Random access in sparse cells is $O(\log M)$, where $M$ is the number of points in the cell, due to lexicographical sorting [S1, unofficial].
* **Memory Complexity:** Memory usage is proportional to the number of non-empty cells and points [S1, unofficial]. Empty cells consume zero memory [S1, unofficial]. The structure optimizes memory by switching between dense and sparse representations based on filling ratio [S1, unofficial].
* **Performance:** Enables loading the entire compressed function into core memory, ensuring interactive performance for reconstruction algorithms [S1, unofficial].
* **Strengths:** Efficient memory usage for sparse 4D data; fast random access; simple implementation (deterministic hashing via spatial partitioning) [S1, unofficial].
* **When to use:** Ideal for large multidimensional functions where interactive reconstruction and memory efficiency are prioritized over uniform storage [S1, unofficial].
* **When not to use:** Unsuitable when the data density consistently exceeds the 50% threshold across all bricks, as dense cells will waste memory compared to a pure sparse layout [G].

## Background
The structure was proposed in the context of visualizing large multidimensional functions, specifically for structured meshes where point-connectivity representations are memory-intensive [S1, unofficial]. It treats the function as a cloud of points with implicit relations, aiming to balance memory efficiency with random access speed for interactive reconstruction [S1, unofficial].

## Sources
[S1] A dedicated Compression Scheme for Large Multidimensional Functions Visualization, https://inria.hal.science/inria-00591076v1, fetched 2026-10-26 (unofficial)
