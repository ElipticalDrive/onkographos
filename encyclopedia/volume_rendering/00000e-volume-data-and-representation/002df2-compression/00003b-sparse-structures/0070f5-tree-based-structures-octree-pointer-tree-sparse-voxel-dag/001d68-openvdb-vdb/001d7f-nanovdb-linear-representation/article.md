# NanoVDB Linear Representation

Also called: Linear VDB, NanoVDB, NanoVDB Museth, Open-VDB GPU Port, VDB / NanoVDB

## Overview
NanoVDB is a linear, GPU-optimized implementation of the OpenVDB sparse voxel data structure that eliminates CPU-dependent memory pointers, enabling compact memory copying and efficient random access on the GPU [S1][S2, unofficial]. It solves the problem of porting hierarchical, pointer-based VDB structures to graphics APIs (CUDA, OptiX, etc.) by serializing the tree into a contiguous, immutable memory block [S1][S2, unofficial]. Unlike its parent OpenVDB, which supports dynamic topology modifications, NanoVDB freezes the grid structure to maximize portability and performance, making it ideal for rendering and simulation workloads where the volume is static [S1][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An OpenVDB grid (mutable, pointer-based) or a set of active voxel coordinates [S1][S4, unofficial].
*   **Output:** A linear, 32-byte aligned memory buffer containing the serialized NanoVDB structure, ready for GPU transfer [S1][S4, unofficial].

**Data Structures and Layout:**
The NanoVDB structure is a hierarchical tree with a standardized node size progression that freezes the geometric sizes from OpenVDB [S4, unofficial]:
1.  **Root Tiles:** $4096^3$ voxels, containing a hash table of child pointers [S4, unofficial].
2.  **Lower Nodes:** $128^3$ voxels [S4, unofficial].
3.  **Leaf Nodes:** $8^3$ (512 voxels) [S4, unofficial].

The entire tree topology and data are serialized into a single continuous block of memory to enable GPU compatibility and compression [S2, unofficial]. Leaf nodes and their associated data are allocated in a contiguous, linear storage span, avoiding the fragmented heap-based allocation of OpenVDB [S4, unofficial]. The memory layout is strictly 32-byte aligned [S1]. The structure uses 64-bit keys to map voxel coordinates to tree nodes [S5].

**Key Encoding:**
The encoding differs between the build algorithm steps [S5]:
*   **Step 2 (Coordinate Key):**
    *   Lower 21 bits (blue): Signed $x$ coordinate, right-shifted by 12 bits [S5].
    *   Next 21 bits (purple): Signed $y$ coordinate, right-shifted by 12 bits [S5].
    *   Upper 21 bits (green): Signed $z$ coordinate, right-shifted by 12 bits [S5].
*   **Step 5 (Unique Key):**
    *   Lower 9 bits (gray): Offset local into leaf nodes ($2^9 = 512 = 8^3$) [S5].
    *   Next 12 bits (blue): Local offsets into lower nodes ($2^{12} = 4096 = 16^3$) [S5].
    *   Next 15 bits (purple): Local offsets into upper nodes ($2^{15} = 32768 = 32^3$) [S5].
    *   Upper 28 bits (green): Tile ID into the hash table of the root node [S5].

**Algorithm Steps:**
1.  **Conversion:** Convert the mutable OpenVDB grid to NanoVDB using built-in tools [S1].
2.  **Serialization:** Serialize the entire tree into a single continuous block of memory [S2, unofficial].
3.  **Compression (Optional):** Apply variable bit-rate quantization to leaf values, followed by dithering to randomize quantization noise [S2, unofficial].
4.  **Transfer:** Copy the linear buffer to the GPU using `cudaMemcpy()` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def convert_and_serialize(openvdb_grid, enable_compression=False):
    # 1. Conversion: Convert the mutable OpenVDB grid to NanoVDB using built-in tools [S1].
    # The result is linear in memory, immutable, and can be copied to the GPU via cudaMemcpy() [S1].
    linear_buffer = serialize_tree(openvdb_grid)

    # 2. Serialization: Serialize the entire tree into a single continuous block of memory [S2, unofficial].
    # The topology must be static [S2, unofficial].
    assert not linear_buffer.is_dynamic(), "NanoVDB requires static topology"

    # 3. Compression (Optional): Apply variable bit-rate quantization to leaf values,
    # followed by dithering to randomize quantization noise [S2, unofficial].
    if enable_compression:
        # Variable bit-rate quantization and dithering algorithm not specified in sources [G].
        linear_buffer.apply_quantization_and_dithering()

    # 4. Transfer: Copy the linear buffer to the GPU using cudaMemcpy() [S1].
    # Memory layout is strictly 32-byte aligned [S1].
    gpu_buffer = cuda_malloc(linear_buffer.size)
    cudaMemcpy(gpu_buffer, linear_buffer.data, linear_buffer.size)
    return gpu_buffer

def sample_nanovdb(gpu_buffer, world_point, origin, voxel_size, order=1):
    # 1. Convert world coordinates to grid coordinates
    grid_coord = (world_point - origin) / voxel_size

    # 2. Build 64-bit key to locate leaf node [S5]
    # Coordinates are mapped to offsets based on node sizes: 8^3 leaves, 16^3 lower, 32^3 upper, 4096^3 root tiles [S4, unofficial].
    leaf_offset = int(grid_coord.x) & 0x1FF
    lower_offset = (int(grid_coord.x) >> 3) & 0xFFF
    upper_offset = (int(grid_coord.x) >> 15) & 0x7FFF
    tile_id = int(grid_coord.x) >> 30
    key = leaf_offset | (lower_offset << 9) | (upper_offset << 21) | (tile_id << 36)

    # 3. Retrieve voxel value with interpolation [S1]
    leaf_node = gpu_buffer.lookup(key)
    return interpolate(leaf_node, grid_coord, order)

def build_64bit_key(grid_coord):
    # Step 5 unique key breakdown [S5]
    leaf_offset = int(grid_coord.x) & 0x1FF
    lower_offset = (int(grid_coord.x) >> 3) & 0xFFF
    upper_offset = (int(grid_coord.x) >> 15) & 0x7FFF
    tile_id = int(grid_coord.x) >> 30
    return leaf_offset | (lower_offset << 9) | (upper_offset << 21) | (tile_id << 36)

def interpolate(leaf_node, grid_coord, order):
    # Supports 0th to 3rd order interpolation [S1]
    if order == 0:
        return leaf_node.values[grid_coord] # Nearest neighbor
    elif order == 1:
        return trilinear(leaf_node.values, grid_coord)
    else:
        return cubic(leaf_node.values, grid_coord) # Standard cubic kernel [G]

def trilinear(values, coord):
    # Standard trilinear interpolation [G]
    x0, y0, z0 = int(coord.x), int(coord.y), int(coord.z)
    fx, fy, fz = coord.x - x0, coord.y - y0, coord.z - z0
    v000 = values[x0][y0][z0]; v100 = values[x0+1][y0][z0]
    v010 = values[x0][y0+1][z0]; v110 = values[x0+1][y0+1][z0]
    v001 = values[x0][y0][z0+1]; v101 = values[x0+1][y0][z0+1]
    v011 = values[x0][y0+1][z0+1]; v111 = values[x0+1][y0+1][z0+1]
    return (v000*(1-fx)*(1-fy)*(1-fz) + v100*fx*(1-fy)*(1-fz) +
            v010*(1-fx)*fy*(1-fz) + v110*fx*fy*(1-fz) +
            v001*(1-fx)*(1-fy)*fz + v101*fx*(1-fy)*fz +
            v011*(1-fx)*fy*fz + v111*fx*fy*fz)

def cubic(values, coord): return trilinear(values, coord) # Standard cubic kernel [G]
```

**Parameters:**
*   **Alignment:** 32-byte aligned [S1].
*   **Node Sizes:** Root tiles ($4096^3$), Lower nodes ($128^3$), Leaf nodes ($8^3$) [S4, unofficial].
*   **Interpolation Order:** 0th to 3rd order [S1].

**Edge Cases and Pitfalls:**
*   **Modification:** NanoVDB does not support arbitrary modification. It is optimized for retrieval/sampling only [S1]. Modification is rudimentary and limited to altering values of voxels that are already active [S1].
*   **Topology Changes:** Initial NanoVDB supports no edits to grid topology (modifying the active voxel set) without rebuilding the grid from scratch [S4, unofficial].
*   **Root Hash Table Limit:** The 28-bit tile ID imposes a limit of $2^{28} = 268,435,456$ entries in the root hash table [S5]. This is extremely unlikely to be exceeded since each entry corresponds to a child node of the root spanning an index domain of size $4096^3$ voxels [S5].

## Subtopics

### [NanoVDB Volume Loading and GPU Transfer](4997-nanovdb-volume-loading-and-gpu-transfer.md)
This method describes the process of loading a sparse volume dataset stored in the NanoVDB format from disk into CPU memory and subsequently transferring it to the GPU for rendering or simulation. It solves the problem of bridging the gap between the serialized, linearized VDB data structure and the GPU's memory space, ensuring that the raw voxel data is correctly interpreted and uploaded. It differs from dense readers by operating directly on the linearized buffer provided by NanoVDB, which is optimized for GPU access, and differs from in-place sparse reading by potentially copying data into a managed buffer before GPU upload.

### [Accelerated Sparse Convolutional Operators](9795-accelerated-sparse-convolutional-operators.md)
Accelerated Sparse Convolutional Operators are a set of GPU-optimized CUDA kernels designed to perform stencil-based convolutions on sparse voxel grids represented by the NanoVDB data structure. They address the performance bottleneck of applying 3D convolutional filters to sparse data by adapting the computation strategy to the local occupancy density and feature depth of the input grid. Unlike generic sparse convolution libraries that rely on gather-scatter paradigms, these operators exploit the linear locality of NanoVDB indices to use local densification in shared memory and tensor cores, achieving superior performance in leaf nodes with occupancy above 20% and high-occupancy brick regions.

### NanoVDB Memory Layout
A serialized memory layout for NanoVDB, unlike OpenVDB, which supports trailing optional blind data (e.g., ML features) or separate memory blocks [S5]. The layout is designed for efficient GPU access, with leaf nodes and their data allocated in a contiguous, linear storage span [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Retrieval is efficient due to linearized access and cache-friendly storage, avoiding CPU divergence and cache invalidation penalties [S4, unofficial].
*   **Memory Complexity:** Memory footprint is reduced by 4–6× compared to OpenVDB representations, at the cost of small quantization errors [S2, unofficial].
*   **Performance:** Optimized for GPU retrieval and on-the-fly decompression during rendering [S1]. It is more efficient in spatially coherent random access than OpenVDB on the CPU due to linearized, cache- and prefetch-friendly storage [S4, unofficial].
*   **Strengths:** GPU compatibility, compact memory footprint, fast sampling, no external library dependencies [S2, unofficial].
*   **Limitations:** No support for dynamic topology changes, rudimentary modification support, fixed node sizes [S1][S4, unofficial].
*   **When to Use:** Ideal for rendering, simulation, and machine learning workloads where the volume is static and high-performance GPU access is required [S1][S4, unofficial].
*   **When Not to Use:** Not suitable for applications requiring frequent topology modifications or dynamic voxel insertion/deletion [S4, unofficial].

## Background
NanoVDB was introduced by Mattias Museth [Mus21] as a narrowly-scoped subset of OpenVDB aimed at maximizing portability for CPU/GPU, x86/ARM, and shading languages [S4, unofficial]. It freezes geometric sizes and replaces allocation-on-access with allocation-on-initialization [S4, unofficial]. The structure is an extended brickmap design, and is aimed at simulation and film volumes, not game edits [S3]. It is used for on-the-fly decompression during rendering on the GPU [S1].

## Sources
[S1] GPU Volume Rendering with Hierarchical Compression Using VDB, https://arxiv.org/pdf/2504.04564, fetched 2026-10-26
[S2] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks | NVIDIA, https://www.youtube.com/watch?v=IfgeduMv_ns, fetched 2026-11-04 (unofficial)
[S3] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
[S4] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
[S5] fVDB: A Deep-Learning Framework for Sparse, Large-Scale, and High-Performance Spatial Intelligence, https://research.nvidia.com/labs/prl/publication/williams2024fvdb/, fetched 2026-10-30
