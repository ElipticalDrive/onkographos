# GeometryState Allocation

Also called: CudaRasterizer::GeometryState, GeometryState Buffer Layout, GeometryState/ImageState sizing, GeometryState::fromChunk, buffer allocation query

## Overview
GeometryState Allocation reserves and initializes contiguous device memory buffers for the 3D Gaussian Splatting rasterizer to process $P$ Gaussian primitives [S1, unofficial]. It solves dynamic memory management for intermediate rendering states by querying required sizes, allocating a single 128-byte aligned chunk, and initializing field pointers [S1, S2, S4, unofficial].

## How it works
**Inputs and Outputs:**
- Input: $P$ (number of active Gaussians), $W, H$ (image dimensions) [S2, unofficial].
- Output: `GeometryState` struct containing pointers to allocated device memory, and scalar values for `geom_size` and `img_size` representing the byte counts required for allocation [S1, S2, unofficial].

**Data Structures:**
The `GeometryState` is a struct containing pointers to device memory allocated from a single contiguous chunk [S1, S4, unofficial]. Fields and sizes per source:
- `depths`: float, size $P$ [S1, S3, S4, unofficial]
- `clamped`: float, size $3P$ [S3, S4, unofficial]
- `internal_radii`: Sources disagree on type and layout. [S1, unofficial] splits it into `internal_radii_x`, `internal_radii_y`, `internal_radii_z` (float, $P$ each). [S3, unofficial] lists `internal_radii` (float, $P$). [S4, unofficial] lists `internal_radii` (uint32, $P$) [S1, S3, S4, unofficial].
- `means2D`: float2 or float, size $P$ [S3, S4, unofficial]
- `cov3D`: float, size $6P$ [S1, S3, S4, unofficial]
- `conic_opacity`: Sources disagree. [S1, unofficial] lists `conic_opacity` (float, $P \times 7$). [S3, unofficial] lists `conic_opacity` (float, $P$). [S4, unofficial] lists `conic_opacity` (float4, $P$) [S1, S3, S4, unofficial].
- `rgb`: float, size $3P$ [S3, S4, unofficial]
- `semantic_feature`: float, size $C_{sem} \times P$ [S4, unofficial]
- `tiles_touched`: uint32_t, size $P$ [S1, S3, S4, unofficial]
- `scanning_space`: dynamic size from `cub::DeviceScan::InclusiveSum` [S1, S3, S4, unofficial]
- `point_offsets`: uint32_t, size $P$ [S1, S3, S4, unofficial]
- `means3D_norm`: float, size $P$ [S1, unofficial]

**Steps:**
1. **Query Sizes:** Call `required<GeometryState>(P)` to determine `geom_size`. Call `required<ImageState>(W*H)` to determine `img_size` [S2, unofficial].
2. **Allocate Chunk:** Call `obtain(chunk, ptr, size, alignment=128)` to obtain a contiguous memory chunk aligned to 128 bytes [S4, unofficial].
3. **Allocate Fields:** For each field, call `obtain(chunk, field_ptr, size, alignment=128)` to get pointers within the chunk [S1, S4, unofficial].
4. **Initialize State:** Construct the `GeometryState` object with the obtained pointers [S1, unofficial].
5. **Return Sizes:** Return `geom_size` and `img_size` as Python scalars [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def allocate_geometry_state(P, W, H, C_sem=0):
    # 1. Query required sizes [S2, unofficial]
    geom_size = required_geometry_state_size(P)
    img_size = required_image_state_size(W * H)

    # 2. Allocate main chunk with 128-byte alignment [S4, unofficial]
    class ContiguousAllocator:
        def __init__(self, size, alignment):
            self.buffer = bytearray(size)
            self.alignment = alignment
            self.offset = 0
        def obtain(self, field_size):
            aligned_offset = (self.offset + self.alignment - 1) & ~(self.alignment - 1)
            ptr = aligned_offset
            self.offset = aligned_offset + field_size
            return ptr

    allocator = ContiguousAllocator(geom_size, 128)

    # 3. Allocate fields (sizes in bytes) [S1, S3, S4, unofficial]
    depths = allocator.obtain(P * 4)
    clamped = allocator.obtain(3 * P * 4)
    internal_radii = allocator.obtain(P * 4)
    means2D = allocator.obtain(P * 8)
    cov3D = allocator.obtain(6 * P * 4)
    conic_opacity = allocator.obtain(P * 16)
    rgb = allocator.obtain(3 * P * 4)
    semantic_feature = allocator.obtain(C_sem * P * 4) if C_sem > 0 else None
    tiles_touched = allocator.obtain(P * 4)

    # 4. Allocate scanning space dynamically [S3, unofficial]
    # Query CUB for temporary buffer size for inclusive sum of P elements
    scan_size = 0  # Not given in the sources.
    scanning_space = allocator.obtain(scan_size)

    point_offsets = allocator.obtain(P * 4)

    # 5. Construct state object [S1, unofficial]
    geom_state = {
        'depths': depths, 'clamped': clamped, 'internal_radii': internal_radii,
        'means2D': means2D, 'cov3D': cov3D, 'conic_opacity': conic_opacity,
        'rgb': rgb, 'semantic_feature': semantic_feature, 'tiles_touched': tiles_touched,
        'scanning_space': scanning_space, 'point_offsets': point_offsets
    }

    return geom_state, geom_size, img_size
```

**Edge Cases and Pitfalls:**
- **Binning State:** The binning state size calculation is commented out in wrapper functions but must be dynamically allocated later based on the number of rendered (visible) Gaussians, not the total count $P$ [S2, unofficial].
- **Type Consistency:** Disagreement exists on whether `internal_radii` and `conic_opacity` are stored as `float`, `uint32`, or `float4` across implementations [S1, S3, S4, unofficial].
- **Alignment:** All allocations must respect 128-byte alignment to match the `obtain` call specification [S4, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for size queries, $O(P)$ for memory allocation [G].
- **Memory Complexity:** $O(P)$ bytes. The total size is the sum of all field sizes: $4P + 12P + 4P + 8P + 24P + 16P + 12P + 4PC_{sem} + 4P + \text{scan\_size} + 4P$ [G].
- **Scaling:** Linear with the number of Gaussians $P$ [G].
- **Strengths:** Efficient single-chunk allocation reduces fragmentation and simplifies memory management for the rasterizer [G].
- **Limitations:** Requires pre-knowledge of $P$ and $W, H$ [G].
- **When to use:** At the start of each rasterization pass where the number of active Gaussians is known [G].

## Background
GeometryState Allocation is part of the CUDA Rasterizer implementation for 3D Gaussian Splatting, originally introduced by Kerbl et al. in "3D Gaussian Splatting for Real-Time Radiance Field Rendering" [G]. The specific `GeometryState` struct and `obtain` allocator pattern are found in PyTorch/CUDA implementations of the rasterizer [S1, S2, S3, S4, unofficial].

## Sources
[S1] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
[S2] otakuxiang/gaussian-splatting-jittor, https://github.com/otakuxiang/gaussian-splatting-jittor, fetched 2026-10-27 (unofficial)
[S3] NorahCadeJS/GAI-GS, https://github.com/NorahCadeJS/GAI-GS, fetched 2026-10-27 (unofficial)
[S4] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
