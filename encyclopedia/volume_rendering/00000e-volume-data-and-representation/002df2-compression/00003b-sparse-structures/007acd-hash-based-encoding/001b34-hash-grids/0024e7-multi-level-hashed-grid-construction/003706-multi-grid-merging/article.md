# Multi-Grid Merging

Also called: Merging Multiple Grids

## Overview
Multi-Grid Merging is a method for combining two or more sparse volume grids into a single output grid by taking the minimum value at overlapping spatial coordinates [S1, unofficial]. It solves the problem of merging disjoint or overlapping sparse data structures while preserving the lowest intensity value at any given position [S1, unofficial][S2]. It sets itself apart from [Max Compositing](8121-max-compositing.md) and [Sum Compositing](8123-sum-compositing.md) by selecting the dominant scalar value (minimum) rather than accumulating density or probability mass [G].

## How it works
**Inputs:** Two sparse volume grids, `grid_a` and `grid_b`, containing active voxels with associated scalar values [G].
**Outputs:** A new sparse volume grid, `data`, containing the merged result [G].
**Data Structures:** The output `data` is a sparse hash map or list of active voxels, where each entry consists of a spatial coordinate and a scalar value [G]. Exact layouts, fields, sizes, and bit packing are Not given in the sources.
**Steps:**
1. Initialize an empty sparse grid `data` [G].
2. Copy all active voxels from `grid_a` to `data` [S1, unofficial].
3. Iterate through all active voxels in `grid_b`. For each active voxel at coordinate $c$ with value $v$: if $c$ exists in `data`, update `data[c] = min(data[c], v)`; else, set `data[c] = v` [S1, unofficial].
4. Upsample the merged grid to double the resolution of the individual propagation grids to prevent undersampling due to arbitrary grid orientations [S2].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_grid_merge(grid_a, grid_b):
    data = {}
    for coord, value in grid_a.active_voxels():
        data[coord] = value
    for coord, value in grid_b.active_voxels():
        if coord in data:
            if value < data[coord]:
                data[coord] = value
        else:
            data[coord] = value
    # Upsample to 2x resolution for propagation grids to prevent undersampling [S2]
    return data
```
**Parameters:**
*   **Merge Operation:** Minimum (`min`), which is the defining characteristic of this variant [S1, unofficial].
*   **Upsampling Factor:** 2x, applied when the grid is used for propagation grids with arbitrary orientations [S2].
**Edge Cases and Pitfalls:**
*   **Precision:** When dealing with floating-point values, ensure the minimum operation handles NaNs or infinities correctly if present in the source grids [G].
*   **Boundaries:** The method assumes a consistent coordinate system between `grid_a` and `grid_b`; misalignment in spatial coordinates will result in incorrect merging or gaps [G].
*   **Degenerate Input:** If one grid is empty, the result is a copy of the other grid [G].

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
Compress the data differences between the registered adjacent data slices using entropy coding [S3, unofficial]. This variant focuses on the compression aspect of merging, where deformation is used to align data before applying entropy coding to the differences [S3, unofficial].

### Multi-Level Grid Coarsening
After 10,000 epochs, randomly select sampling points within each grid, calculate opacity of each grid, and select the vertex of the grid with the highest opacity among the eight grids as the vertex of the merged grid [S4]. This generates grids of 64×64×64, 32×32×32, 16×16×16, and 8×8×8 sequentially [S4]. Each grid level is tailored for specific observation heights to minimize rendering cost [S4]. For the same block, different levels use the same network, but gradients in rough levels are only used to update mesh vertex coordinates, preventing coarse-scale meshes from providing undue supervision to shared networks [S4].

### Attribute-specific merge rules
Merge positions, rotations, and SH coefficients by weighted averaging [S5]. Merge log-scales in log-space with volume-preserving correction: $\log \mathbf {s}^{(s)} = \sum _i w_i \log \mathbf {s}_i + \frac {\log b_s}{3}$ [S5]. Expand coarser representation using the inverse binary split rule: $\log \mathbf {s}_{\mathrm {child}} = \log \mathbf {s}_{\mathrm {parent}} - \frac {\log 2}{3}$ [S5]. Merge opacity by defining $\alpha_i = \sigma(o_i)$ and $u_i = 1 - \alpha_i$, then computing $\log u_{\mathrm {parent}} = \sum _i w_i \log u_i$ [S5]. Equivalently for opacity: $\log (1-\alpha _{\mathrm {parent}}) = \sum _i w_i \log (1-\alpha _i)$ [S5]. During expansion, split parent opacity evenly: $\log u_{\mathrm {child}} = \frac {1}{2}\log u_{\mathrm {parent}}$ [S5].

### VDB Merging
A technique to merge DensityVDB and ColorVDB into one VDB to reduce topology redundancy [S6, unofficial]. Count the number of all active voxels, denoted as $nVoxels$. Create a $(nVoxels + 1) \times (1 + 3n)$ buffer $M_{vdb}$, where $3n$ is the dimension of data in ColorVDB [S6, unofficial]. Transfer values from DensityVDB to the index and copy the value to $M_{vdb}$ [S6, unofficial]. Before merging, search DensityVDB and ColorVDB for $1 + n$ times to get information [S6, unofficial]. Prune inactive voxel values during merging. This may cause PSNR to slightly drop because trilinear interpolation may use values from inactive voxels [S6, unofficial]. Unlike Plenoxels which uses a dense grid to store the index, PlenVDB uses a sparse data structure [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of active voxels in the input grids, $O(N_a + N_b)$, where $N_a$ and $N_b$ are the number of active voxels in `grid_a` and `grid_b` respectively, assuming hash map operations are $O(1)$ on average [G].
*   **Memory Complexity:** Linear with respect to the number of active voxels in the output grid [G].
*   **Strengths:** Simple to implement; efficient for sparse data; preserves the "minimum" property which can be useful for certain physical simulations or masking operations where the lowest value represents the dominant constraint [G].
*   **Limitations:** The choice of "minimum" is specific and may not be suitable for all merging scenarios (e.g., density accumulation requires sum). Upsampling adds computational cost if required by the context [S2].
*   **When to use:** When merging grids where the minimum value represents the correct physical or logical state (e.g., distance fields, certain types of masks) [G].
*   **When not to use:** When density accumulation (sum) or intensity preservation (max) is required [G].

## Background
The concept of merging sparse grids is fundamental in volume rendering and scientific visualization [G]. The specific "minimum" merge operation is documented in the context of Julia-based volume rendering libraries [S1, unofficial]. Upsampling during merging to prevent undersampling is discussed in the context of Principal-Ordinates Propagation for real-time rendering [S2]. Variations involving entropy coding for compressed data slices are discussed in surveys of volume data compression techniques [S3, unofficial]. Multi-level coarsening and attribute-specific merging rules are detailed in recent research on neural radiance fields and 3D Gaussian splatting [S4][S5]. VDB-based merging techniques are explored in the context of memory-efficient radiance fields [S6, unofficial].

## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] Principal-Ordinates Propagation for Real-Time Rendering ..., https://cg.ivd.kit.edu/publications/2015/principal-ordinates/ElekCAG2014.pdf, fetched 2026-10-29
[S3] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)
[S4] UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene, https://doi.org/10.48550/arXiv.2310.13263, fetched 2026-10-29
[S5] GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens, https://doi.org/10.1007/978-3-032-37595-7_10, fetched 2026-10-29
[S6] PlenVDB: Memory Efficient VDB-Based Radiance Fields for Fast Training and Rendering, https://openaccess.thecvf.com/content/CVPR2023/html/Yan_PlenVDB_Memory_Efficient_VDB-Based_Radiance_Fields_for_Fast_Training_and_CVPR_2023_paper.html, fetched 2026-10-27 (unofficial)
