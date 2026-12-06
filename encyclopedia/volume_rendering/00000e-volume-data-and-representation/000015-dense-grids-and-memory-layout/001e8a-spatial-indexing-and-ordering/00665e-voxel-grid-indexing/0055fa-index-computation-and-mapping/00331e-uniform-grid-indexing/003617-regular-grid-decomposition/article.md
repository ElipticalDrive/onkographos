# Regular Grid Decomposition

Also called: Grid Decomposition

## Overview
Regular Grid Decomposition is a spatial indexing and data organization strategy that partitions a 3D domain into a uniform lattice of regions or cells to facilitate efficient querying, storage, or rendering [S2]. It serves as the foundational mapping mechanism for methods like Domain Decomposition Inference, where global coordinates are mapped to specific local models or data buckets [S2]. It is distinguished from hierarchical methods by its fixed, non-adaptive structure, and from sparse methods by its dense, array-based layout [S5, unofficial].

## How it works
**Inputs:** A 3D spatial domain (typically normalized to $[-1, 1]^3$), grid dimensions $(I, J, K)$, and a query point $p = (p_x, p_y, p_z)$ [S2].
**Outputs:** A linear index into a 1D array of models, cells, or data structures, and optionally the local coordinate within that cell [S2].

**Data Structures:**
*   **Grid Array:** A 1D array of size $I \times J \times K$ storing references to neural networks, voxel data, or empty markers [S2].
*   **Coordinate:** A 3D vector representing the query location [S2].

**Steps:**
1.  **Load Models/Data:** Store all regional models or data blocks in a contiguous 1D array in C-order (row-major), corresponding to x-, y-, z-dimension nesting [S2].
2.  **Calculate Grid Indices:** For a global coordinate $p$ in domain $[-1, 1]^3$, compute the integer grid indices $(i, j, k)$ using floor operations [S2]:
    $$ i = \left\lfloor \frac{p_x + 1}{2} I \right\rfloor $$
    $$ j = \left\lfloor \frac{p_y + 1}{2} J \right\rfloor $$
    $$ k = \left\lfloor \frac{p_z + 1}{2} K \right\rfloor $$
    Where $\lfloor \cdot \rfloor$ is the integer floor function, and $I, J, K$ are the number of divisions along each axis [S2].
3.  **Clamp Indices:** Ensure indices are within bounds [S2]. If any coordinate component is exactly $1.0$, the resulting index equals the dimension size (e.g., $i=I$), which is out of bounds [S2]. Clamp such that $i < I, j < J, k < K$ [S2].
4.  **Flatten Index:** Convert the 3D index $(i, j, k)$ to a 1D linear index using C-order layout [S2]:
    $$ \text{index} = i + I \cdot j + I \cdot J \cdot k $$
5.  **Access/Scale:** Retrieve the model or data block at `index` [S2]. If performing inference, scale the global coordinate $p$ to the local domain of the selected model [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def regular_grid_decompose(p_x, p_y, p_z, I, J, K):
    """
    Maps a global 3D coordinate to a linear index in a regular grid decomposition.
    
    Args:
        p_x, p_y, p_z: Global coordinates in range [-1, 1].
        I, J, K: Grid dimensions along x, y, z axes.
        
    Returns:
        linear_index: Integer index into the 1D array of models/cells.
    """
    # Step 2: Calculate grid indices
    i = math.floor((p_x + 1) / 2 * I)
    j = math.floor((p_y + 1) / 2 * J)
    k = math.floor((p_z + 1) / 2 * K)
    
    # Step 3: Clamp indices to avoid out-of-bounds access
    if i >= I: i = I - 1
    if j >= J: j = J - 1
    if k >= K: k = K - 1
    
    # Step 4: Flatten to 1D index (C-order)
    linear_index = i + I * j + I * J * k
    
    return linear_index
```

**Parameters:**
*   $I, J, K$: Grid resolution. Typical values depend on scene complexity and memory constraints [S2].
*   Domain: Typically $[-1, 1]^3$ for neural field decompositions [S2].

**Edge Cases and Pitfalls:**
*   **Boundary Precision:** Coordinates exactly at $1.0$ result in indices equal to the grid dimension, causing out-of-bounds errors [S2].
*   **Memory Incoherence:** Using a regular grid for non-homogeneous scenes requires significantly more regions than adaptive methods to achieve the same accuracy, leading to memory access incoherence for network weights and lower computational performance [S1].

## Subtopics

### Domain Decomposition Inference with Spatial Hashing
A specific application of regular grid decomposition used to map global 3D query coordinates to the correct neural network model in a domain decomposition setup [S2]. It uses the spatial hashing function described in the main method to avoid looping over all networks [S2]. Models are loaded into an array in x-, y-, z-dimension order [S2]. The global coordinate is scaled to the selected network's local domain for inference [S2]. A pitfall is that the paper's implementation loops over all networks for evaluation, which is slower than custom CUDA code for parallelized network evaluation [S2].

### Hash Table Grid Storage
A storage method for regular grids with many empty cells, representing the grid by a hash table using a hash function $h(i,j,k)$ [S3, unofficial]. This contrasts with the dense array approach of the base method, optimizing for sparsity [S3, unofficial].

### Value-Organized Rendering
An algorithm for efficient volume rendering of regular grids that organizes data according to its values rather than coordinates, targeted at medical data with few key material classifications [S4]. The entire dataset is represented three times (once for each major axis) [S4]. Each axis is subdivided into slice planes [S4]. Within each slice plane, data values and locations are ordered into discrete buckets according to data values [S4]. For each view, the appropriate set of slices is traversed in front-to-back or back-to-front order, and all data values within a specified range are splatted [S4].

### Fixed Grid Method
The basic non-hierarchical bucket method that splits a region into buckets (grid cells) and can store multiple entries per cell [S5, unofficial]. It suffers from underflow (many empty cells) and overflow (cells with large numbers of values) issues [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Index computation is $O(1)$ arithmetic operations [S2]. However, the cited implementation loops over all networks for evaluation, making the overall inference $O(N)$ where $N$ is the number of networks [S2].
*   **Memory Complexity:** $O(I \times J \times K)$ for the array of references [S2].
*   **Strengths:** Simple implementation and predictable memory layout [S2].
*   **Limitations:** Inefficient for non-homogeneous scenes due to the curse of dimensionality; requires many more regions than adaptive methods to achieve the same accuracy, leading to memory incoherence [S1]. Prone to underflow/overflow if used as a bucket method without sparse handling [S5, unofficial].
*   **When to use:** Used when a fixed spatial partition is required, though it requires significantly more regions than adaptive methods for non-homogeneous scenes [S1][S2].
*   **When not to use:** For highly sparse or non-homogeneous data where adaptive methods would be more efficient [S1][S5, unofficial].

## Background
Regular Grid Decomposition is a fundamental concept in spatial indexing, originating from basic bucket methods in computer graphics and spatial databases [S5, unofficial]. It is cited as the "most basic non-hierarchical bucket method" in the context of adaptive hybrid data structures [S5, unofficial]. It has been adapted for modern neural volume rendering, specifically in Decomposed Radiance Fields (DeRF) [S1] and Adaptively Placed Multi-Grid Scene Representation Networks (APMGSRN) [S2], where it serves as the underlying mapping mechanism for distributing neural network inference across spatial regions [S2].

## Sources
[S1] DeRF: Decomposed Radiance Fields, https://doi.org/10.1109/cvpr46437.2021.01393, fetched 2026-10-26
[S2] Adaptively Placed Multi-Grid Scene Representation Networks for Large-Scale Data Visualization, https://doi.org/10.1109/tvcg.2023.3327194, fetched 2026-10-26
[S3] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S4] Real-time slicing of data space, https://www.osti.gov/biblio/632502, fetched 2026-10-26
[S5] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
