# VoxelGrid Down Sample

Also called: Cascade Repacking, RepackAndUpscaleKernel, VoxelGrid Up Sample

## Overview
VoxelGrid Down Sample reduces the resolution of a volumetric grid by an integer factor, aggregating voxel values to produce a coarser representation [S2, unofficial]. It differs from its siblings by operating directly on the discrete voxel lattice to produce a coarser representation, whereas methods like [Mipmap Generation](2602-mipmap-generation.md) often rely on frequency-domain transforms or specific texture filtering hardware, and [Streaming MIP Implementation (Basic)](1803-streaming-mip-implementation-basic.md) focuses on memory-bandwidth optimization for streaming [G]. It serves as the foundational reduction step for multiresolution hierarchies, enabling efficient level-of-detail rendering or memory-constrained storage [G].

## How it works
The method implements downsampling through spatial aggregation [G]. Two primary implementations exist in the source literature: a GPU compute shader for cascaded texture repacking [S2, unofficial] and a point-cloud-to-grid reduction [S3, unofficial].

### Inputs and Outputs
*   **Input:** A voxel grid $V$ of resolution $R \times R \times R$ (or $D_x \times D_y \times D_z$), containing scalar or vector values [G].
*   **Output:** A voxel grid $V'$ of resolution $R' \times R' \times R'$ where $R' = R / s$, and $s$ is the downsampling factor (typically $s=2$) [G].

### Data Structures
1.  **ComputeBuffer / Texture (GPU):**
    *   `cb_gv`: A flat compute buffer storing the raw voxel data.
    *   `_tex3d_gv` (or `CVCT_tex3d`): A 3D texture storing the repacked/upscaled cascade levels [S2, unofficial].
    *   `GridResolution` ($R$): Integer resolution of the base level [S2, unofficial].
    *   `GridHalfResolution` ($R/2$): Used for coordinate mapping [S2, unofficial].
    *   `GridCascadeBase`: A `uint2` vector where `.x` is the current cascade index $\times R$ and `.y` is the previous cascade index $\times R$, used to offset the Y coordinate in the 3D texture [S2, unofficial].

### Algorithm: GPU Cascade Repacking [S2, unofficial]
This variant runs on a GPU compute shader to repack data from a flat buffer into a 3D texture cascade, effectively upsampling the *representation* while reducing the *grid resolution* per cascade level [S2, unofficial].

**Parameters:**
*   `GridResolution` ($R$): Base resolution.
*   `GridHalfResolution` ($R/2$).
*   `GridCascadeBase`: Vector $(C_x, C_y)$ where $C_x$ is the current cascade index $\times R$ and $C_y$ is the previous cascade index $\times R$ [S2, unofficial].

**Steps:**
1.  **Thread Mapping:** For each thread with ID `id` (uint3), calculate the source coordinate in the lower-resolution level:
    $$ \text{id1} = \text{id} \times 2 - \text{GridHalfResolution} $$
2.  **Boundary Check:** If `all(id1 < GridResolution)` is false, the thread is out of bounds for the source data [S2, unofficial].
    *   *Fallback:* Read directly from the flat buffer `CVCT_gv` using linear index:
        $$ \text{src\_index} = (\text{id}.z \times R + \text{id}.y) \times R + \text{id}.x $$
        $$ f = \text{CVCT\_gv}[\text{src\_index}] $$
    *   Skip the aggregation logic [S2, unofficial].
3.  **Cascade Offset:** Adjust the Y coordinate for the 3D texture layout:
    $$ \text{id1}.y \ += \ \text{GridCascadeBase}.y $$
4.  **Sample Neighbors:** Sample 8 neighboring voxels from the 3D texture `CVCT_tex3d` at `id1` and its neighbors [S2, unofficial]. The offsets are defined by the 3D neighborhood:
    $$
    \begin{aligned}
    ff.x &= \min(\text{CVCT\_tex3d}[\text{id1}], \text{CVCT\_tex3d}[\text{id1} + (0,0,1)]) \\
    ff.y &= \min(\text{CVCT\_tex3d}[\text{id1} + (1,0,0)], \text{CVCT\_tex3d}[\text{id1} + (1,0,1)]) \\
    ff.z &= \min(\text{CVCT\_tex3d}[\text{id1} + (0,1,0)], \text{CVCT\_tex3d}[\text{id1} + (0,1,1)]) \\
    ff.w &= \min(\text{CVCT\_tex3d}[\text{id1} + (1,1,0)], \text{CVCT\_tex3d}[\text{id1} + (1,1,1)])
    \end{aligned}
    $$
5.  **Invert and Average:**
    $$ ff = 1 - ff $$
    $$ f = \text{dot}(ff, (0.5, 0.5, 0.5, 0.5)) $$
    *   *Note:* The source code comments out the standard averaging weight $(0.25, 0.25, 0.25, 0.25)$ and uses $(0.5, 0.5, 0.5, 0.5)$ [S2, unofficial].
6.  **Write Output:** Adjust the destination Y coordinate and write the result:
    $$ \text{id}.y \ += \ \text{GridCascadeBase}.x $$
    $$ \text{CVCT\_tex3d}[\text{id}] = 1 - f $$

### Pseudocode (Python-like, combining logic)

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def repack_and_upscale_kernel(id, GridResolution, GridHalfResolution, GridCascadeBase, CVCT_tex3d, CVCT_gv):
    # 1. Thread Mapping
    id1 = (2 * id[0] - GridHalfResolution, 2 * id[1] - GridHalfResolution, 2 * id[2] - GridHalfResolution)
    
    # 2. Boundary Check
    if not all(coord < GridResolution for coord in id1):
        # Fallback: Read from flat buffer using original thread ID
        src_index = (id[2] * GridResolution + id[1]) * GridResolution + id[0]
        f = CVCT_gv[src_index]
    else:
        # 3. Cascade Offset
        id1_y = id1[1] + GridCascadeBase.y
        
        # 4. Sample Neighbors
        # Offsets relative to id1 (x, y, z)
        offsets = [
            (0, 0, 0), (0, 0, 1),
            (1, 0, 0), (1, 0, 1),
            (0, 1, 0), (0, 1, 1),
            (1, 1, 0), (1, 1, 1)
        ]
        
        # Apply min pairs as per source
        samples = [CVCT_tex3d[(id1[0]+dx, id1_y+dy, id1[2]+dz)] for dx, dy, dz in offsets]
        ff_x = min(samples[0], samples[1])
        ff_y = min(samples[2], samples[3])
        ff_z = min(samples[4], samples[5])
        ff_w = min(samples[6], samples[7])
        
        ff = [ff_x, ff_y, ff_z, ff_w]
        
        # 5. Invert and Average
        ff = [1 - v for v in ff]
        f = sum(ff) * 0.5  # Using 0.5 weight as per source code
        
    # 6. Write result
    dest_y = id[1] + GridCascadeBase.x
    result = 1 - f
    return result
```

### Parameters
*   **GridResolution:** Integer resolution of the source grid [S2, unofficial].
*   **GridCascadeBase:** Vector $(C_x, C_y)$ where $C_x$ is the current cascade index $\times R$ and $C_y$ is the previous cascade index $\times R$ [S2, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Conditions:** In the GPU kernel, if the calculated source coordinate `id1` exceeds `GridResolution`, the kernel falls back to reading from the flat buffer `CVCT_gv` to prevent out-of-bounds texture access [S2, unofficial].
*   **Weighting Discrepancy:** The source code uses a weight of 0.5 for averaging the inverted min-values, rather than the standard 0.25 [S2, unofficial].

## Subtopics

### [Volume Resampling and Overflow Guard](1772-volume-resampling-and-overflow-guard.md)
Prevents memory overflow by resampling volumetric data to a target shape that strictly enforces a maximum voxel count. It acts as a safety guard for the VoxelGrid Down Sample pipeline, ensuring candidate grids exceeding memory limits are reduced to a valid size before further processing.

### [Grid Deformation](5372-grid-deformation.md)
A preprocessing technique applied prior to data reduction. It transforms the input data grid according to user-defined regions to better preserve salient features during subsequent downsampling. It is orthogonal to hierarchical models and reports improved visual results compared to pure downsampling.

### [Optimization-based Downsampling](5825-optimization-based-downsampling.md)
Reduces the resolution of microflake volumes by iteratively optimizing scattering parameters so that the rendered appearance of the lower-resolution level matches a high-resolution reference. It distinguishes itself from naive averaging by explicitly accounting for shadowing effects through image-space error minimization.

### [Pre-processing for Half Resolution](6436-pre-processing-for-half-resolution.md)
Constructs a half-resolution representation by combining subsampling with a hole-filling heuristic. It inserts voxels at specific half-resolution coordinates and replaces transparent entries with median values from full-resolution neighbors to prevent information loss and occlusion artifacts.

### [3D Average Pooling for Coarsening](13934-3d-average-pooling-for-coarsening.md)
Reduces the resolution of a 3D voxel grid by averaging over local windows. It differs from the primary VoxelGrid Down Sample method (which often uses max-pooling) by computing means instead of maxima [G].

### [Sparse Downsampling and Graph Preservation](20135-sparse-downsampling-and-graph-preservation.md)
Reduces the resolution of a sparse voxel grid by aggregating fine-grained voxels into coarser cells. It explicitly handles sparse coordinate mapping and offers a graph-preserving variant to prevent false connections between distinct structures that are merely close in space.

### [Integer-Stride Preview Subsampling](21373-integer-stride-preview-subsampling.md)
Generates low-resolution volume previews by subsampling the source volume using integer strides along each axis. It preserves exact original physical voxel positions by adjusting spacing while keeping origin and direction unchanged. It uses nearest-neighbor subsampling, which is faster but not diagnostic-quality.

### Max-Pooling Layer
A layer that applies a max filter to non-overlapping sub-regions of the input to downsample the input and reduce parameters in subsequent encoder layers. It contains no trainable parameters. Typical filter size is 2x2 with stride 2, applied in layers with input channels 64, 32, and 8 [S4, unofficial].

### Uniform Grid Subsampling
A data reduction technique where a full-resolution dataset is resampled onto a uniform grid structure to create a reduced dataset for remote visualization. For problem sizes $N=128^3$ and $N=256^3$, it is significantly more cost-effective than multiresolution subsampling (12x and 22x better, respectively) in terms of computational cost for transmission, though it may have more error in regions with high original grid density [S5]. In 2D Rayleigh-Taylor, uniform subsampling with 15,616 points yields an average error of 0.0347, and with 34,798 points yields an average error of 3.18. In 3D Hairpin Vortices, uniform subsampling with 202,799 points yields an average error of 1.08 [S5].

### 3x3x3 Neighborhood Downsampling (Factor 2)
A parallel downsampling method where new dimensions are `dims / 2` [S6, unofficial]. It parallelizes over the Z dimension using a semaphore channel [S6, unofficial]. For each $(x, y, z)$ in the new grid, it iterates over a 3x3x3 neighborhood in the source, mapping to source coordinates $x_{new} = 2(xx + x)$, etc. [S6, unofficial]. It checks bounds and sets the new value if any source voxel is active (value 1) [S6, unofficial]. It handles boundary conditions by skipping out-of-bounds source coordinates [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels in the input grid, as each output voxel requires a constant number of reads (8 for 3D neighborhood) and writes [G].
*   **Memory Complexity:** $O(N/s^3)$ for the output grid. The GPU implementation requires additional memory for the cascade textures and compute buffers [G].
*   **Performance:** Uniform grid subsampling is significantly more cost-effective than multiresolution subsampling for remote visualization transmission [S5]. However, it may incur higher error in regions with high original grid density compared to adaptive multiresolution methods [S5].
*   **Strengths:** Simple implementation, fast execution, preserves dominant features (with max-pooling) or average intensity (with averaging) [G].
*   **Limitations:** Loses high-frequency details; aliasing artifacts may occur if the downsampling factor is too large; requires divisibility of grid dimensions for simple block reduction [G].

## Background

## Sources
[S1] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S2] arigo/CascatedVoxelConeTracing, https://github.com/arigo/CascatedVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S3] GitHub - UM-ARM-Lab/pytorch_volumetric: Volumetric structures such as ..., https://github.com/UM-ARM-Lab/pytorch_volumetric, fetched 2026-10-30 (unofficial)
[S4] Compressed volume rendering using deep learning, https://www.cs.umd.edu/sites/default/files/scholarly_papers/Jain.pdf, fetched 2026-10-26 (unofficial)
[S5] Comparison of remote visualization strategies for interactive exploration of large data sets, https://digital.library.unt.edu/ark:/67531/metadc710831/?q=multiresolution volume rendering, fetched 2026-10-28
[S6] neurodata/meshconverter, https://github.com/neurodata/meshconverter, fetched 2026-10-28 (unofficial)
