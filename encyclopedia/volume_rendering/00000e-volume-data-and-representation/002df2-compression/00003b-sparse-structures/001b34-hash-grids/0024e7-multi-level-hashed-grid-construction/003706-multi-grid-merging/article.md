# Multi-Grid Merging

Also called: Merging Multiple Grids

## Overview
Multi-Grid Merging combines two or more sparse volume grids into a single output grid by taking the minimum value at each overlapping spatial coordinate [S1, unofficial]. It solves the problem of merging disjoint or overlapping sparse data structures while preserving the lowest intensity value at any given position [S1, unofficial]. It sets itself apart from [Max Compositing](8121-max-compositing.md) and [Sum Compositing](8123-sum-compositing.md) by selecting the dominant scalar value rather than accumulating density or probability mass [G].

## How it works
**Inputs and Outputs:**
- Input: Two sparse volume grids, `grid_a` and `grid_b`, containing active voxels with scalar values.
- Output: A new sparse volume grid, `data`, containing the merged result.

**Data Structures:**
The implementation assumes a sparse hash map or similar structure where active voxels are stored with their spatial coordinates (e.g., integer grid indices or Morton codes) and associated scalar values [G].

**Steps:**
1. Initialize an empty output grid `data`.
2. Copy all active voxels from `grid_a` to `data` [S1, unofficial].
3. Iterate active voxels from `grid_b` [S1, unofficial]. For each active voxel `v` at coordinate `c`:
   - If `c` exists in `data`, update `data[c] = min(data[c], v)` [S1, unofficial].
   - Else, set `data[c] = v` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_grid_merge(grid_a, grid_b):
    """
    Merges two sparse volume grids by taking the minimum value at overlapping coordinates.
    
    Args:
        grid_a: Sparse grid representation with method .active_voxels() returning 
                iterable of (coordinate, value) tuples.
        grid_b: Sparse grid representation with method .active_voxels() returning 
                iterable of (coordinate, value) tuples.
                
    Returns:
        data: A new sparse grid (dict-like) containing the merged voxels.
    """
    data = {}
    
    # Step 1: Copy all active voxels from grid_a to data
    for coord, value in grid_a.active_voxels():
        data[coord] = value
        
    # Step 2: Iterate active voxels from grid_b and merge
    for coord, value in grid_b.active_voxels():
        if coord in data:
            # If c exists in data, update data[c] = min(existing, v)
            data[coord] = min(data[coord], value)
        else:
            # Else, set data[c] = v
            data[coord] = value
            
    return data
```

**Parameters:**
- None specified in the sources.

**Edge Cases and Pitfalls:**
- **Undersampling:** To prevent undersampling due to arbitrary grid orientations, the merged grid is typically upsampled to double the resolution of the individual propagation grids [S2].

## Subtopics

### [Max Compositing](8121-max-compositing.md)
Max Compositing combines two or more sparse volume grids into a single output grid by taking the maximum value at each overlapping spatial coordinate. It solves the problem of merging disjoint or overlapping sparse data structures while preserving the highest intensity value at any given position. It sets itself apart from [Multiply Compositing](8122-multiply-compositing.md) and [Sum Compositing](8123-sum-compositing.md) by selecting the dominant scalar value rather than accumulating density or probability mass [G].

### [Multiply Compositing](8122-multiply-compositing.md)
Multiply Compositing returns a new grid whose active voxels are the union of two input grids, with overlapping values multiplied pointwise. It is primarily used to apply binary masks (values 0 or 1) to a map or to combine density fields multiplicatively. Unlike [Max Compositing](8121-max-compositing.md) which selects the highest value, or [Sum Compositing](8123-sum-compositing.md) which adds them, this method preserves the product relationship [G].

### [Sum Compositing](8123-sum-compositing.md)
Sum compositing (alias `comp_sum`) creates a new volume grid by summing the values of two or more input maps at corresponding grid points. It solves the problem of combining multiple scalar fields into a single unified representation. It is distinguished from [Max Compositing](8121-max-compositing.md) by preserving additive intensity rather than peak values, and from [Multiply Compositing](8122-multiply-compositing.md) by avoiding multiplicative attenuation [G]. It builds on [Multi-Grid Merging](7905-multi-grid-merging.md) by defining the specific arithmetic operation for the merge [G].

### [VDB Grid Combination (Pairwise)](22187-vdb-grid-combination-pairwise.md)
VDB Grid Combination (Pairwise) merges multiple OpenVDB grids into a single output grid by iteratively applying binary operations to pairs of grids. It solves the problem of combining sparse volumetric data from multiple sources into a unified representation. It builds on [Multi-Grid Merging](7905-multi-grid-merging.md) and sets itself apart by explicitly handling transform alignment, background value consistency, and topology-only operations within a single iterative loop.

### Grid Deformation with Entropy Coding
Compress the data differences between the registered adjacent data slices using entropy coding [S3, unofficial]. This variant focuses on compressing the merged data for storage or transmission, leveraging the redundancy between adjacent slices after registration [S3, unofficial].

### Multi-Level Grid Coarsening
After 10,000 epochs, randomly select sampling points within each grid, calculate opacity of each grid, and select the vertex of the grid with the highest opacity among the eight grids as the vertex of the merged grid [S4]. This generates grids of 64×64×64, 32×32×32, 16×16×16, and 8×8×8 sequentially [S4]. Each grid level is tailored for specific observation heights to minimize rendering cost [S4]. For the same block, different levels use the same network, but gradients in rough levels are only used to update mesh vertex coordinates, preventing coarse-scale meshes from providing undue supervision to shared networks [S4].

### Attribute-specific merge rules
Merge positions, rotations, and SH coefficients by weighted averaging [S5]. Merge log-scales in log-space with volume-preserving correction: $\log \mathbf{s}^{(s)} = \sum_i w_i \log \mathbf{s}_i + \frac{\log b_s}{3}$ [S5]. Expand coarser representation using the inverse binary split rule: $\log \mathbf{s}_{\mathrm{child}} = \log \mathbf{s}_{\mathrm{parent}} - \frac{\log 2}{3}$ [S5]. Merge opacity by defining $\alpha_i = \sigma(o_i)$ and $u_i = 1 - \alpha_i$, then computing $\log u_{\mathrm{parent}} = \sum_i w_i \log u_i$, which is equivalent to $\log(1 - \alpha_{\mathrm{parent}}) = \sum_i w_i \log(1 - \alpha_i)$ [S5]. During expansion, split parent opacity evenly: $\log u_{\mathrm{child}} = \frac{1}{2} \log u_{\mathrm{parent}}$ [S5].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
Not given in the sources.

**When to use it and when not:**
Not given in the sources.

## Background
**Origin:**
The basic definition of Multi-Grid Merging as taking the minimum value at overlapping coordinates is described in the unofficial source [S1, unofficial].

**History and Development:**
Not given in the sources.

**Where it is used:**
Applied in volume rendering and neural rendering pipelines that utilize sparse voxel grids or hash grids [S1, unofficial][S4][S5].

## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] Principal-Ordinates Propagation for Real-Time Rendering ..., https://cg.ivd.kit.edu/publications/2015/principal-ordinates/ElekCAG2014.pdf, fetched 2026-10-29
[S3] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)
[S4] UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene, https://doi.org/10.48550/arXiv.2310.13263, fetched 2026-10-29
[S5] GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens, https://doi.org/10.1007/978-3-032-37595-7_10, fetched 2026-10-29
