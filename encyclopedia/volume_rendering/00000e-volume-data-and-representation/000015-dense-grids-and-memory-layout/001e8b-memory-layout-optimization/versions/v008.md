# Memory Layout Optimization
## Overview
Memory Layout Optimization encompasses techniques for organizing dense volumetric data in contiguous arrays or specialized structures to maximize memory bandwidth utilization, cache hit rates, and hardware-specific parallelism [G]. It solves the problem of inefficient memory access patterns that arise when 3D spatial locality is ignored during linear storage or when hardware bank conflicts occur during simultaneous access [G]. Unlike sibling methods that focus on traversal algorithms or compression, this family focuses strictly on the physical arrangement of voxels in memory, ranging from simple loop reordering to complex bit-interleaving and bank-skewing [S3, unofficial].

## Shared principles
All methods in this family share the following mechanisms:

1.  **Contiguous Linearization:** The 3D domain is mapped to a 1D linear address space to enable efficient bulk memory transfers [G].
2.  **Spatial Locality Preservation:** The mapping function aims to ensure that voxels spatially adjacent in $\mathbb{R}^3$ are also adjacent or near-adjacent in linear memory, minimizing cache line misses during sequential traversal [G].
3.  **Hardware Awareness:** Layouts are often tuned to specific hardware constraints, such as SDRAM bank counts, cache line sizes, or GPU warp widths, to avoid bank conflicts and maximize throughput [G].
4.  **Index Computation Trade-offs:** There is a fundamental trade-off between the computational cost of calculating the linear index (e.g., Morton codes vs. row-major strides) and the resulting memory access efficiency [S3, unofficial].

## Subtopics

### [Voxel Buffer Memory Layout and Loop Optimization](1598-voxel-buffer-memory-layout-and-loop-optimization.md)
This method defines the memory organization of a dense 3D voxel grid as a contiguous 1D array and the corresponding loop structures required to access it efficiently on modern hardware. It solves the problem of cache thrashing and memory bandwidth bottlenecks that occur when 3D coordinates are mapped to linear memory without regard for spatial locality or CPU/GPU cache line alignment. It focuses on contiguous 1D array mapping and loop ordering for cache efficiency, whereas sibling methods address hardware-specific bank conflicts or attribute interleaving. The primary trade-off is between simple row-major indexing (fast index calculation, poor spatial locality for non-sequential access) and Z-order indexing (excellent spatial locality, high index calculation cost).

### [Voxel Memory Bank Allocation and Miniblock Organization](1638-voxel-memory-bank-allocation-and-miniblock-organization.md)
Voxel Memory Bank Allocation and Miniblock Organization is a hardware-level memory layout strategy for dense volume grids that ensures burst-mode access and avoids memory bank conflicts in SDRAM-based volume rendering systems. It solves the problem of memory contention and cache thrashing by organizing voxels into $2 \times 2 \times 2$ miniblocks, distributing these blocks across multiple memory modules, and skewing them within modules to guarantee that adjacent voxels required for trilinear interpolation reside in distinct memory banks. Unlike [Skewed Memory Organization for Conflict-Free Ray Access](2351-skewed-memory-organization-for-conflict-free-ray-access.md) which focuses on conflict-free ray access, this method specifically targets SDRAM burst capabilities and bank-level parallelism. It builds on [Memory Layout Optimization](1798-memory-layout-optimization.md) by providing the concrete addressing logic and data structures for SDRAM interfaces.

### [Volume Interleaving](2174-volume-interleaving.md)
Volume Interleaving is a memory layout optimization technique that reduces cache misses in volume rendering by decomposing the volume into small blocks and interleaving the bits of the spatial coordinates. It differs from sibling methods like [Voxel Buffer Memory Layout and Loop Optimization](1598-voxel-buffer-memory-layout-and-loop-optimization.md) by focusing on bit-level permutation of addresses rather than loop restructuring, and from [Swizzling](21480-swizzling.md) by applying this permutation specifically to 3D voxel indices within fixed-size blocks rather than general 2D texture swizzling [G].

### [Memory-Insensitive Rendering](2774-memory-insensitive-rendering.md)
Memory-Insensitive Rendering (MIR) is a completely disk-based technique for rendering arbitrarily large unstructured volumetric grids on machines with limited main memory. It solves the problem of rendering datasets that exceed available RAM by avoiding random access to the dataset, requiring only a small, constant amount of main memory.

### [Host-side Complex Field Ingestion and Derivation](15389-host-side-complex-field-ingestion-and-derivation.md)
This method defines the host-side ingestion contract for converting a 3D array of complex numbers into a 1D float array with interleaved real and imaginary components, formatted for OpenGL 3D texture compatibility. It computes magnitude statistics on the host while deferring the actual magnitude and phase computation to the GPU shader stage at render time. It differs from sibling methods like [Voxel Buffer Memory Layout and Loop Optimization](1598-voxel-buffer-memory-layout-and-loop-optimization.md) by focusing specifically on the complex-to-real conversion and statistical derivation rather than general loop unrolling or cache blocking, and from [Volume Interleaving](2174-volume-interleaving.md) by enforcing a strict real-imaginary interleaving pattern for OpenGL compatibility rather than arbitrary component packing.

### DDS Channel Interleave/Deinterleave
- **Definition:** Converts between planar (deinterleaved) and interleaved byte layouts for multi-channel data, operating in blocks for memory efficiency [S1, unofficial].
- **Step:** If `skip <= 1`, return immediately (no interleaving needed) [S1, unofficial]. Allocate temporary buffer `data2`. For deinterleave (`restore=false`), scatter bytes: `for (ptr = data2, i = 0; i < skip; i++) for (j = i; j < bytes; j += skip) *ptr++ = data[j];` [S1, unofficial]. For interleave (`restore=true`), gather bytes: `for (ptr = data, i = 0; i < skip; i++) for (j = i; j < bytes; j += skip) data2[j] = *ptr++;` [S1, unofficial]. If `block > 0`, process data in chunks of `skip * block` bytes to limit peak memory usage [S1, unofficial].
- **Parameter:** `skip`: Number of channels (stride) [S1, unofficial]. `block`: Chunk size for block-wise processing. 0 means full array [S1, unofficial].

### Canonical terms optimization
- **Definition:** An optimization for fields where every term is of the form $w$, $w \cdot a$, or $w \cdot a \cdot b$ (with $a$ even, $b=a+1$), storing them as three weights per field and column to avoid iterating over a term list [S2, unofficial]. Register-form kernels read every shell of a chunk from groupshared memory: centre, cutoff, $l$, AO count, primitives, and rows of $C$ [S2, unofficial]. Chunks packed to at most 256 primitives [S2, unofficial]. Canonical terms (GTO_ISO_CANON_TERMS, default 1): When every term of every field is $w \cdot a$, $w \cdot a^2$ or $w \cdot a \cdot b$ with $a$ even and $b = a + 1$ (orbitals, density matrices, products of pairs), the set keeps them as three weights per field and column [S2, unofficial].
- **Step:** Stage a tile's weights in the epilogue [S2, unofficial]. Each thread applies the staged weights to its own accumulators [S2, unofficial]. Avoid rounds of 64 points over the term list [S2, unofficial]. In the vertex kernel, put a vertex's four channels on neighbouring lanes [S2, unofficial]. Shuffle the value channel to the gradient channels [S2, unofficial]. Accumulate corner values in memory over tiles instead of in registers [S2, unofficial]. Inner loop no longer waits on dependent global loads per shell [S2, unofficial]. Each point skips shells out of its reach [S2, unofficial]. Epilogues stage a tile's weights and every thread processes them [S2, unofficial].
- **Parameter:** GTO_ISO_CANON_TERMS: Boolean flag enabling canonical terms; default value is 1 [S2, unofficial].

### Linear Span Arena
- **Definition:** A contiguous memory allocator for fixed-size spans (words) that tracks usage with a boolean array to enable fast allocation, deallocation, and reuse [S3, unofficial].
- **Step:** `alloc` slides `sample_pos` backwards until `pos == 0` or `self.used[pos - 1]` is true to find `candidate_start` [S3, unofficial]. Calculates `candidate_end = candidate_start + span_len` [S3, unofficial]. If `candidate_end` exceeds data length, resets `next_alloc_start` to 0 and breaks [S3, unofficial]. Samples `(sample_pos + 1..candidate_end)` in reverse to verify no used words exist [S3, unofficial]. If free, sets range, updates `next_alloc_start`, and breaks [S3, unofficial]. Marks `self.used[range].fill(true)` and copies `span_data` [S3, unofficial].
- **Parameter:** `span_len`: length of the span to allocate in words [S3, unofficial]. `next_alloc_start`: tracks the next search position to avoid scanning from zero repeatedly; resets to 0 on wrap-around or after allocation [S3, unofficial].
- **Layout:** `self.used`: boolean array tracking allocated spans. `self.data`: underlying buffer for span data [S3, unofficial].
- **Code:** `let candidate_start = { let mut pos = sample_pos; 'slide: loop { if pos == 0 || self.used[pos - 1] { break 'slide; } pos -= 1; } pos };` [S3, unofficial].
- **Pitfall:** `populate_raw` rejects partial word data by panicking if `raw_data.len()` is not a multiple of `std::mem::size_of::<VxlData>()` [S3, unofficial].

### Avalanche Grid Memory Optimization
- **Definition:** A memory optimization technique for large volume grids (e.g., 1 mile x 1 mile x 1 mile at 6 inches resolution) by not allocating memory to empty voxels [S4, unofficial].
- **Parameter:** Data type: 16-bit floats are used for density storage, as they are usually sufficient [S4, unofficial].
- **Number:** For an Avalanche grid of 1 mile x 1 mile x 1 mile at 6 inches resolution (40,000 x 40,000 x 40,000), the implied memory is > 200 TB/frame, but actual memory usage is around 200 MB/frame due to sparse allocation [S4, unofficial].

### Positioning and final mapping
- **Step:** Compute the global position value in shared memory by adding the local block position to the prefix block sum, avoiding explicit movement to global memory to save read/write operations [S5, unofficial]. Permute the data using a simple mapping function based on the computed global positions [S5, unofficial].

### Quantized Batches
- **Definition:** A memory optimization technique storing point positions in fixed-point notation, segmented into high, medium, and low precision arrays to reduce GPU memory throughput [S6, unofficial].
- **Step:** Convert each point's position to fixed-point notation with 30-bit resolution, expressing a normalized location between the AABB bounds [S6, unofficial]. Split the 30-bit fixed-point number into three 10-bit segments (high, middle, low) [S6, unofficial]. Pack the top 10 bits of x, y, and z coordinates into a 32-bit unsigned integer with 2 bytes of padding [S6, unofficial]. Repeat for middle and lower bits [S6, unofficial]. Create three arrays storing the high, medium, and low precision data respectively [S6, unofficial]. Project the block's bounding box into clip space to determine required precision (10, 20, or 30 bits) based on screen resolution [S6, unofficial].
- **Parameter:** Batch size: 10,240 points per block [S6, unofficial].
- **Layout:** Position data is stored in three separate uint structured buffers: PointCloudPositionsHigh, PointCloudPositionsMedium, and PointCloudPositionsLow [S6, unofficial].
- **Comparison:** Unlike floating-point storage which requires all bits for precision and wastes precision away from 1.0, fixed-point allows splitting binary representation and selective precision usage [S6, unofficial].

## Background
The problem of memory layout in volume rendering has evolved from simple row-major storage to complex hardware-aware layouts [G]. Concurrently, GPU architectures drove the adoption of Z-order (Morton) curves and bit-interleaving to maintain spatial locality for ray-casting and ray-marching workloads [S3, unofficial]. More recent approaches address specific data types, such as complex fields for scientific visualization [S2, unofficial], and extreme-scale datasets that exceed main memory, requiring disk-based or sparse allocation strategies [S1, unofficial][S4, unofficial].

## Sources
[S1] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S2] md_gto_iso_gpu: optimized GPU isosurface extraction (non-blocking jobs, flood, one measured path), https://github.com/scanberg/mdlib/pull/15, fetched 2026-10-28 (unofficial)
[S3] MuffinTastic/rust-voxlap-vxl, https://github.com/MuffinTastic/rust-voxlap-vxl, fetched 2026-10-28 (unofficial)
[S4] PDF Production Volume Rendering - Clemson University, https://jtessen.people.clemson.edu/reports/papers_files/ProdVolRender.pdf, fetched 2026-10-27 (unofficial)
[S5] Fast 4-way parallel radix sorting on GPUs, https://www.sci.utah.edu/~csilva/papers/cgf.pdf, fetched 2026-10-29 (unofficial)
[S6] How we render extremely large point clouds — Magnopus, https://www.magnopus.com/blog/how-we-render-extremely-large-point-clouds, fetched 2026-10-26 (unofficial)
