# Box-filtering Density Estimation
## Overview
Box-filtering density estimation transforms a binary slicemap into a continuous density representation by filtering and downsampling the grid [S1, unofficial]. Each voxel in the resulting density map stores the count of filled voxels from the original binary grid it represents [S1, unofficial]. It sets itself apart from sibling methods like Kernel Density Estimation [9516-kernel-density-estimation-for-volume-reconstruction.md] and Bardett Cone Filter Voxelization [23045-bardett-cone-filter-voxelization.md] by using a simple summation kernel for speed, avoiding the nonlinear density profiles or complex kernel evaluations of its alternatives [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A binary slicemap $v$, where $v(x,y,z) \in \{0, 1\}$ represents the occupancy of a voxel in the original grid [S1, unofficial].
- Output: A density map $d$, where $d(i,j,k)$ is an integer representing the sum of binary values in a local neighborhood [S1, unofficial].

**Data Structures:**
- The slicemap $v$ is stored as a binary grid [S1, unofficial].
- The density map $d$ is stored as a downsampled version of the volume [S1, unofficial].
- Exact layouts, fields, sizes, and bit packing are Not given in the sources.

**Steps:**
1. Iterate through the density map coordinates $(i, j, k)$ [S1, unofficial].
2. For each density voxel, compute the sum of the 8 adjacent binary voxels from the slicemap [S1, unofficial].
3. Store the sum in $d(i, j, k)$ [S1, unofficial].

**Formula:**
The density value is computed as:
$$d(i, j, k) := \sum_{l, m, n=0}^1 v(2i+l, 2j+m, 2k+n)$$
where $v$ is the binary value (0 or 1) of the slicemap in the considered voxel [S1, unofficial].

**Parameters:**
- Kernel size: $2 \times 2 \times 2$ [S1, unofficial].
- Downsampling factor: 2 [S1, unofficial].
- Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
- Boundary conditions: The formula assumes the slicemap dimensions are even; odd dimensions require padding or truncation [G].
- Precision: The output values are integers up to 8, fitting in standard integer types without overflow [G].
- Degenerate input: Empty slicemaps produce a zero-filled density map [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def box_filter_density_estimation(slicemap, nx, ny, nz):
    """
    Computes density map from binary slicemap using 2x2x2 box filtering.
    """
    # Guard: dimensions must be even for dyadic downsampling [G]
    if nx % 2 != 0 or ny % 2 != 0 or nz % 2 != 0:
        raise ValueError("Slicemap dimensions must be even for 2x2x2 box filtering.")
        
    dx, dy, dz = nx // 2, ny // 2, nz // 2
    # Initialize 3D density map with zeros [G]
    density_map = [[[0] * dz for _ in range(dy)] for _ in range(dx)]
    
    for i in range(dx):
        for j in range(dy):
            for k in range(dz):
                count = 0
                for l in range(2):
                    for m in range(2):
                        for n in range(2):
                            count += slicemap[2*i + l][2*j + m][2*k + n]
                density_map[i][j][k] = count
    return density_map
```

## Subtopics

### [Parallel Bitwise Density Computation](9127-parallel-bitwise-density-computation.md)
A GPU-based technique using parallel bitwise operations on integer textures to compute voxel density, avoiding expensive texture lookups for bit counting. It sets itself apart by operating directly on binary slicemaps via arithmetic bit manipulation rather than convolution. Choose it when maximum throughput on modern GPUs is required and memory bandwidth is a bottleneck.

### [Kernel Density Estimation for Volume Reconstruction](9516-kernel-density-estimation-for-volume-reconstruction.md)
Reconstructs a 3D volume from discrete samples by treating reconstruction as a density estimation problem, allowing samples to be splatted independently. It differs by allowing independent splatting and discarding of samples. Choose it when smooth, continuous density fields are needed from scattered point clouds or particle data.

### [Bardett Cone Filter Voxelization](23045-bardett-cone-filter-voxelization.md)
Uses a cone-shaped filter to approximate object details during voxelization. It yields better results for small details and sharper edges but introduces a nonlinear density profile, which can cause errors in surface normal estimation. Choose it for parametric surfaces where fine geometric detail preservation outweighs the cost of nonlinear filtering.

## Operating characteristics
- Time Complexity: $O(N_x N_y N_z)$ for the density map generation, as each output voxel requires a constant number of operations (8 additions) [G].
- Memory Complexity: $O(N_x N_y N_z)$ for the input slicemap and $O(N_x N_y N_z / 8)$ for the output density map [G].
- Performance: The method is chosen for speed, as box-filtering is computationally inexpensive compared to other filtering kernels [S1, unofficial].
- Strengths: Simple implementation, fast execution, suitable for GPU parallelization [S1, unofficial].
- Limitations: The resulting density map is a coarse approximation, losing fine details present in the original slicemap [S1, unofficial].
- When to use: When computational speed is a primary concern and a coarse density representation is sufficient for subsequent rendering steps [S1, unofficial].
- When not to use: Not given in the sources.

## Background
The method was presented in the context of single-pass GPU solid voxelization [S1, unofficial]. It addresses the need for a fast way to convert binary occupancy data into a density representation suitable for volume rendering, balancing speed and accuracy [S1, unofficial].

## Sources
[S1] Single-pass GPU Solid Voxelization and Applications, https://inria.hal.science/inria-00345291, fetched 2026-10-26 (unofficial)
