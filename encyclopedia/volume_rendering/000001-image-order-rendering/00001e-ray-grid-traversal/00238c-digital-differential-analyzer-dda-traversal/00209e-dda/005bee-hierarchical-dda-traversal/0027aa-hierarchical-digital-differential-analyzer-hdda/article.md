# Hierarchical Digital Differential Analyzer (HDDA)

Also called: Device-Accelerated Raytracing, HDDA (Hierarchical Digital Differential Analyzer), HDDA ray marching, Hierarchical DDA (HDDA), Multi-level DDA, hierarchy of Digital Differential Analyzers

## Overview

The Hierarchical Digital Differential Analyzer (HDDA) is a ray-traversal algorithm that exploits the multi-resolution structure of sparse voxel grids (specifically VDB) to skip large empty subspaces in a single operation [S2, unofficial][S3, unofficial][S4]. Unlike standard DDA which steps voxel-by-voxel, HDDA performs "multi-resolution leapfrogging" by maintaining a separate DDA state for each level of the tree hierarchy, allowing it to traverse coarse nodes when empty and refine to finer voxels only when occupied [S1, unofficial][S4]. This sets it apart from its siblings: [VolumeHDDA](2353-volumehdda.md) focuses on volume shading integration, [Multi-level DDA with Adaptive Mip Selection](4086-multi-level-dda-with-adaptive-mip-selection.md) selects mip levels based on screen coverage, and [Macro-Cell Optimization](22568-macro-cell-optimization.md) uses pre-computed macro-cells, whereas HDDA dynamically adapts step sizes based on the underlying tree topology [S3, unofficial].

## How it works

**Inputs and Outputs:**
*   **Input:** A ray defined by origin $O$, direction $D$, inverse direction $I = 1/D$, and time bounds $[t_{min}, t_{max}]$ [S5, unofficial]. A hierarchical grid (e.g., VDB) with fixed compile-time configuration (levels, fan-out, node sizes) [S1, unofficial][S11].
*   **Output:** A sequence of occupied voxels or nodes, or intersection intervals $(t_0, t_1)$ along the ray [S1, unofficial][S4].

**Data Structures:**
The core state is maintained in an `HDDA` class instance [S5, unofficial].
*   `mDim`: Integer dimension size of the current grid element ($2^k$). $k=0$ is a voxel; $k>0$ is a node [S5, unofficial].
*   `mT0`: Current ray parameter (time).
*   `mT1`: Maximum ray parameter.
*   `mVoxel`: Aligned integer coordinate of the current element origin [S5, unofficial].
*   `mStep`: Direction per axis ($1$ or $-1$).
*   `mDelta`: Time delta per step per axis ($|I|$) [S5, unofficial].
*   `mNext`: Time of next boundary crossing per axis [S5, unofficial].

For non-linear transforms (e.g., frustum-warped grids), an auxiliary binary VDB with a linear transform is constructed via concurrent resampling to act as a mask for active values [S1, unofficial][S4].

**Algorithm Steps:**

1.  **Initialization:**
    For a given dimension `dim` (starting with the coarsest level or leaf level depending on implementation strategy):
    1.  Set `mDim = dim`, `mT0 = t_min`, `mT1 = t_max` [S5, unofficial].
    2.  Compute position `pos = ray(mT0)`.
    3.  Align voxel index: `mVoxel = RoundDown(pos) & (~(dim - 1))` [S5, unofficial].
    4.  For each axis `a` in $\{0, 1, 2\}$:
        *   If `dir[a] == 0`: Set `mNext[a] = Infinity`, `mStep[a] = 0` [S5, unofficial].
        *   Else if `inv[a] > 0`:
            *   `mStep[a] = 1`
            *   `mDelta[a] = inv[a]`
            *   `mNext[a] = mT0 + (mVoxel[a] + dim - pos[a]) * inv[a]` [S5, unofficial].
        *   Else (`inv[a] < 0`):
            *   `mStep[a] = -1`
            *   `mDelta[a] = -inv[a]`
            *   `mNext[a] = mT0 + (mVoxel[a] - pos[a]) * inv[a]` [S5, unofficial].

2.  **Traversal Loop:**
    While `mT0 <= mT1`:
    1.  **Check Occupancy:** Query the grid at `mVoxel` [G].
        *   If **Empty**:
            *   Determine the next boundary crossing time: `t_hit = MinIndex(mNext)` [S5, unofficial].
            *   If `t_hit > mT1`, break.
            *   Advance state to `t_hit` (see Step 3) [S5, unofficial].
            *   *Hierarchical Update:* If the ray has exited the current `mDim` element, call `update(ray, new_dim)` to re-initialize DDA state for the finer level `new_dim` [S5, unofficial].
        *   If **Occupied**:
            *   Yield the intersection interval or sample the voxel [S3, unofficial].
            *   Advance state to the next boundary crossing of the *current* dimension (or refine if necessary) [S5, unofficial].

3.  **Step Function:**
    1.  Find `axis = MinIndex(mNext)` [S5, unofficial].
    2.  **Round-off Correction:** If `mNext[axis] <= mT0` (and `ENFORCE_FORWARD_STEPPING` is active):
        *   `mNext[axis] += mT0 - 0.999999f * mNext[axis] + 1.0e-6f` [S5, unofficial].
    3.  Update time: `mT0 = mNext[axis]`.
    4.  Update boundary: `mNext[axis] += mDim * mDelta[axis]` [S5, unofficial].
    5.  Update voxel: `mVoxel[axis] += mDim * mStep[axis]` [S5, unofficial].

4.  **Hierarchical Update (`update`):**
    When switching from `mDim` to `dim_new` (where `dim_new < mDim`):
    1.  Compute valid range for the new dimension within the old element:
        *   `voxelMax = (mVoxel + Coord(mDim - 1)) & (~(dim_new - 1))` [S5, unofficial].
        *   `voxelMin = mVoxel & (~(dim_new - 1))` [S5, unofficial].
    2.  Set `mDim = dim_new`.
    3.  Recompute `mVoxel = RoundDown(pos) & (~(dim_new - 1))` [S5, unofficial].
    4.  Clamp `mVoxel` to `[voxelMin, voxelMax]` to ensure continuity [S5, unofficial].
    5.  For each axis `a` where `mStep[a] != 0`:
        *   `mNext[a] = mT0 + (mVoxel[a] - pos[a]) * inv[a]` [S5, unofficial].
        *   If `mStep[a] > 0`, `mNext[a] += dim_new * inv[a]` [S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class HDDA:
    def __init__(self):
        self.mDim = 0
        self.mT0 = 0.0
        self.mT1 = 0.0
        self.mVoxel = [0, 0, 0]
        self.mStep = [0, 0, 0]
        self.mDelta = [0.0, 0.0, 0.0]
        self.mNext = [0.0, 0.0, 0.0]

    def init(self, ray, start_time, max_time, dim):
        self.mT0 = start_time
        self.mT1 = max_time
        self.mDim = dim
        
        pos = ray(start_time)
        inv = ray.inv_dir()
        
        # Align voxel to grid boundary
        self.mVoxel = [int(pos[i]) & ~(dim - 1) for i in range(3)]
        
        for i in range(3):
            if ray.dir[i] == 0.0:
                self.mNext[i] = float('inf')
                self.mStep[i] = 0
            elif inv[i] > 0:
                self.mStep[i] = 1
                self.mDelta[i] = inv[i]
                self.mNext[i] = self.mT0 + (self.mVoxel[i] + dim - pos[i]) * inv[i]
            else:
                self.mStep[i] = -1
                self.mDelta[i] = -inv[i]
                self.mNext[i] = self.mT0 + (self.mVoxel[i] - pos[i]) * inv[i]

    def step(self):
        if self.mT0 > self.mT1:
            return False
        
        # Find axis with minimum next hit
        axis = 0
        min_t = self.mNext[0]
        for i in range(1, 3):
            if self.mNext[i] < min_t:
                min_t = self.mNext[i]
                axis = i
        
        # Round-off correction
        if self.mNext[axis] <= self.mT0:
            self.mNext[axis] += self.mT0 - 0.999999 * self.mNext[axis] + 1.0e-6
        
        self.mT0 = self.mNext[axis]
        self.mNext[axis] += self.mDim * self.mDelta[axis]
        self.mVoxel[axis] += self.mDim * self.mStep[axis]
        
        return self.mT0 <= self.mT1

    def update(self, ray, new_dim):
        if self.mDim == new_dim:
            return False
        
        # Clamp voxel to valid range of previous element
        voxel_max = [(self.mVoxel[i] + (self.mDim - 1)) & ~(new_dim - 1) for i in range(3)]
        voxel_min = [self.mVoxel[i] & ~(new_dim - 1) for i in range(3)]
        
        self.mDim = new_dim
        pos = ray(self.mT0)
        inv = ray.inv_dir()
        
        self.mVoxel = [int(pos[i]) & ~(new_dim - 1) for i in range(3)]
        
        for i in range(3):
            self.mVoxel[i] = max(voxel_min[i], min(voxel_max[i], self.mVoxel[i]))
            
        for i in range(3):
            if self.mStep[i] == 0:
                continue
            self.mNext[i] = self.mT0 + (self.mVoxel[i] - pos[i]) * inv[i]
            if self.mStep[i] > 0:
                self.mNext[i] += new_dim * inv[i]
                
        return True
```

## Subtopics

### [OpenVDB DDA](2149-openvdb-dda.md)
The OpenVDB DDA is a fixed-step ray traversal algorithm designed to efficiently iterate through the hierarchical node and voxel structure of OpenVDB grids. It solves the problem of determining which grid elements (tiles, internal nodes, or voxels) intersect a given ray by adapting Bresenham’s line algorithm to 3D ray-space. Unlike its sibling Hierarchical Digital Differential Analyzer (HDDA), which uses variable step sizes to leapfrog across tree levels, OpenVDB DDA uses a fixed step size defined by the template parameter `Log2Dim` (or `Dim` in NanoVDB), making it suitable for uniform traversal of specific tree levels or leaf voxels. It is primarily used as the traversal kernel within the broader HDDA framework to handle leaf-level or specific internal-node-level intersections.

### NanoVolumeHDDA
NanoVolumeHDDA is an iterator that traverses a `NanoGrid` along a ray to yield merged active spans $(t_0, t_1)$ without heap allocations, using a callback interface [S1, unofficial]. It merges adjacent active leaves and tiles to eliminate seam artifacts at 8-voxel tile edges [S1, unofficial]. It builds on [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md) by operating specifically on the `NanoGrid` structure and optimizing for zero-allocation iteration [S1, unofficial].

### [RayMajorantIterator](5199-raymajorantiterator.md)
The `RayMajorantIterator` is an iterator that traverses a sparse volume grid using a Hybrid Digital Differential Analyzer (HDDA) to step through voxels or leaves, computing the maximum density (majorant) for each segment where the majorant remains constant. It solves the problem of efficiently determining integration segments for volume path tracing by avoiding per-voxel sampling in empty or uniform regions. It builds on [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md) by bundling consecutive steps with identical majorants into single segments, reducing overhead compared to standard voxel DDA which cannot skip inactive nodes or handle variable leaf sizes efficiently.

### [HDDA Hybrid](5201-hdda-hybrid.md)
HDDA Hybrid is a ray traversal algorithm for sparse voxel grids that combines hierarchical skipping with fine-grained traversal. It uses Hierarchical Digital Differential Analyzer (HDDA) to skip empty tiles at resolutions coarser than the leaf level, and switches to standard Digital Differential Analyzer (DDA) to traverse occupied tiles voxel-by-voxel. This approach avoids per-voxel checks in empty space while maintaining sampling accuracy in dense regions. It builds on [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md).

### HDDA Branch
A ray traversal algorithm using HDDA that samples every tile/voxel, branching based on occupancy [S12, unofficial]. It initializes the ray bounds and HDDA state, then iterates: if the current voxel is active, it records samples and advances; if not, it skips time intervals until the next DDA boundary [S12, unofficial].

### Teardown Hierarchical Traversal
A hierarchical traversal method that uses DDA within a level and switches levels by rescaling the grid so the new level becomes a level 0 grid, restarting the DDA algorithm [S13, unofficial]. It calculates ray position using $pos = \lfloor (O + t \cdot D) / 2^{level} \rfloor$ [S13, unofficial]. Pitfalls include floating-point issues causing outliers in depth/normal buffers and rays traversing corners causing normal issues [S13, unofficial].

### Distance LOD
Reduces traversal granularity for distant objects to save performance while maintaining surface color [S14, unofficial]. Beyond 400 voxels, the DDA terminates at brick granularity, and shading uses the brick's topmost solid material [S14, unofficial].

## Operating characteristics

**Time and Memory Complexity:**
HDDA reduces the number of operations for skipping voxels by leveraging hierarchical structure, resulting in 1.5x to 3x faster runtimes than standard DDA in dense bitfields [S11]. It has over 100x less memory footprint than comparable methods like NerfAcc at high resolutions (e.g., 8.85 MB vs 1028 MB for a 1024^3 Stanford bunny shell) [S11]. Performance on a 3-voxel-wide Stanford bunny shell is 3.77M rays/sec at 32^3 resolution vs 2.57M for NerfAcc, and 1.43M rays/sec at 1024^3 resolution vs 0.47M for NerfAcc [S11].

**Strengths and Limitations:**
*   **Strengths:** Extremely efficient for sparse volumes with large empty regions; minimizes interpolation overhead for level sets; supports real-time rendering (e.g., 6 ms for 1920x1080 clouds on RTX 3080) [S1, unofficial][S10, unofficial].
*   **Limitations:** Requires fixed compile-time tree configuration for optimal performance (via template meta-programming); struggles with non-linear transforms (requires auxiliary linear mask grid); less effective on datasets with high density/no empty space (e.g., Mip-NeRF 360) where standard DDA may be better [S1, unofficial][S3, unofficial].

**When to Use:**
Use for sparse VDB volumes, narrow-band level sets, and real-time rendering where empty space skipping is critical [S1, unofficial][S4]. Avoid for dense, non-sparse grids or when the tree topology is not known at compile time [S1, unofficial].

## Background

The Hierarchical Digital Differential Analyzer was introduced by Ken Museth in the context of the VDB (Volumetric Data Base) data structure [S1, unofficial][S4]. It was developed to address the inefficiency of standard DDA in sparse volumes, where stepping voxel-by-voxel through empty space is wasteful [S3, unofficial]. The algorithm takes full advantage of the B+tree structure of VDB, performing multi-resolution leapfrogging [S1, unofficial]. It is implemented in OpenVDB and NanoVDB, and used in applications like fVDB for differentiable ray tracing and Unity HDRP for cloud rendering [S1, unofficial][S10, unofficial][S11].

## Sources

[S1] Hierarchical Digital Differential Analyzer, https://museth.org/Ken/Publications_files/Museth_SIG14.pdf, fetched 2026-10-24 (unofficial)
[S2] NemoInfo/woxel, https://github.com/NemoInfo/woxel, fetched 2026-10-24 (unofficial)
[S3] Plug-and-Play Acceleration of Occupancy Grid-based NeRF Rendering using VDB Grid and Hierarchical Ray Traversal, https://doi.org/10.48550/arxiv.2404.10272, fetched 2026-10-24 (unofficial)
[S4] Hierarchical digital differential analyzer for efficient ray-marching in OpenVDB, https://doi.org/10.1145/2614106.2614136, fetched 2026-11-08
[S5] openvdb/nanovdb/nanovdb/math/HDDA.h at master, https://github.com/AcademySoftwareFoundation/openvdb/blob/master/nanovdb/nanovdb/math/HDDA.h, fetched 2026-10-25 (unofficial)
[S6] nanovdb/util/HDDA.h File Reference - OpenVDB, https://academysoftwarefoundation.github.io/openvdb/HDDA_8h.html, fetched 2026-10-25
[S7] Hierarchical digital differential analyzer for efficient ray-marching ..., https://www.semanticscholar.org/paper/7dbb75bb242819dc2ddae1a32c38849fb26742ad, fetched 2026-10-26
[S8] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S9] ZephirFXEC/HNanoSolver, https://github.com/ZephirFXEC/HNanoSolver, fetched 2026-10-27 (unofficial)
[S10] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
[S11] fVDB: A Deep-Learning Framework for Sparse, Large-Scale, and High-Performance Spatial Intelligence, https://research.nvidia.com/labs/prl/publication/williams2024fvdb/, fetched 2026-10-30
[S12] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
[S13] versal algorithm for ray tracing Hur man gör en hierarkisk ..., https://kth.diva-portal.org/smash/get/diva2:2069409/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
[S14] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
