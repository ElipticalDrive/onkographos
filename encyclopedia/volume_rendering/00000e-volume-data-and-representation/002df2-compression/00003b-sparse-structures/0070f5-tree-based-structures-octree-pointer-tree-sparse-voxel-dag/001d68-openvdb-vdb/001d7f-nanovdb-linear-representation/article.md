# NanoVDB Linear Representation

Also called: Linear VDB, NanoVDB, NanoVDB Museth, Open-VDB GPU Port, VDB / NanoVDB

## Overview
NanoVDB is a linear, GPU-optimized implementation of the OpenVDB sparse voxel data structure that eliminates CPU-specific dependencies and memory pointers, enabling compact memory copying and efficient random access on GPUs [S1][S2, unofficial]. Unlike its parent OpenVDB, which supports dynamic topology modifications, NanoVDB represents a static "linear snapshot" of the grid, prioritizing retrieval performance and compression for rendering and simulation workloads over editability [S1][S4, unofficial].

## How it works
NanoVDB converts a dynamic OpenVDB grid into a contiguous, immutable memory block optimized for GPU sampling [S1]. The process involves serialization, quantization, and linearization of the tree structure [S2, unofficial].

### Inputs and Outputs
- **Input**: An OpenVDB grid (mutable, heap-allocated, pointer-based) [S1].
- **Output**: A NanoVDB grid (immutable, linear memory block, pointer-free) [S1].

### Data Structures and Layout
NanoVDB freezes the geometric sizes of the tree nodes from OpenVDB to a standardized progression [S4, unofficial]:
- **Root**: Tiles $4096^3$ voxels.
- **Internal Nodes**: $32^3$ (Upper) and $128^3$ (Lower) voxels [S3][S4, unofficial].
- **Leaves**: $8^3$ voxels [S3][S4, unofficial].

**Memory Layout**:
The entire tree is serialized into a single continuous block of memory, 32-byte aligned [S1][S4, unofficial]. This layout avoids fragmented heap allocation, making it cache- and prefetch-friendly [S4, unofficial]. The structure includes:
1.  **Grid Handle**: Metadata describing the grid [S1].
2.  **Tree Structure**: Linearized nodes [S2, unofficial].
3.  **Data Buffer**: Leaf values and internal tile values [S2, unofficial].
4.  **Optional Blind Data**: Trailing data for auxiliary information (e.g., ML features) [S5].

**Key Encoding**:
Voxel coordinates are encoded into 64-bit keys for hashing and indexing [S5]:
- **Step 2 Key (Coordinate Hash)**:
    - Lower 21 bits (Blue): Signed $x$ coordinate, right-shifted 12 bits [S5].
    - Next 21 bits (Purple): Signed $y$ coordinate, right-shifted 12 bits [S5].
    - Upper 21 bits (Green): Signed $z$ coordinate, right-shifted 12 bits [S5].
- **Step 5 Key (Tree Index)**:
    - Lower 9 bits (Gray): Offset local to leaf nodes ($2^9 = 512 = 8^3$) [S5].
    - Next 12 bits (Blue): Local offsets into lower nodes ($2^{12} = 4096 = 16^3$) [S5].
    - Next 15 bits (Purple): Local offsets into upper nodes ($2^{15} = 32768 = 32^3$) [S5].
    - Upper 28 bits (Green): Tile ID into the root hash table. This limits the root hash table to $2^{28}$ entries, a limit rarely exceeded as each entry spans $4096^3$ voxels [S5].

### Numbered Steps
1.  **Conversion**: Convert the OpenVDB grid to NanoVDB using built-in tools. The resulting structure is linear in memory and immutable [S1].
2.  **Quantization**: Apply variable bit-rate quantization to leaf values to compress the volume data in-place or during serialization [S2, unofficial].
3.  **Dithering**: Apply dithering to the quantized values to randomize quantization noise, reducing visual artifacts [S2, unofficial].
4.  **Serialization**: Serialize the tree topology and data into a single continuous memory block [S2, unofficial].
5.  **Transfer**: Copy the linear block to the GPU using `memcpy` (e.g., `cudaMemcpy`) [S1].

### Formulas
- **Quantization Error**: Small quantization errors are introduced by the variable bit-rate quantization [S2, unofficial].
- **Memory Reduction**: NanoVDB reduces memory footprint by a factor of 4–6 compared to OpenVDB [S2, unofficial].

### Parameters
- **Alignment**: 32-byte aligned [S1].
- **Node Sizes**: Fixed at $4096^3$ (Root), $32^3$ (Upper), $128^3$ (Lower), $8^3$ (Leaf) [S4, unofficial].

### Edge Cases and Pitfalls
- **Modification**: NanoVDB does not support arbitrary modification. It is optimized for retrieval/sampling only. Modification is rudimentary, limited to altering values of already active voxels [S1].
- **Topology Changes**: Initial NanoVDB supports no edits to grid topology (modifying the active voxel set) without rebuilding the grid from scratch [S4, unofficial].
- **Precision**: Quantization introduces small errors; the fixed-tree assumption is ideal for rendering and some simulation applications [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def convert_openvdb_to_nanovdb(openvdb_grid):
    # Step 1: Linearize the tree structure into a contiguous buffer
    linear_buffer = serialize_tree(openvdb_grid)
    
    # Step 2 & 3: Quantize leaf values and apply dithering
    for leaf in linear_buffer.leaves:
        leaf.values = quantize_and_dither(leaf.values)
        
    # Step 4: Ensure 32-byte alignment
    linear_buffer = align_buffer(linear_buffer, alignment=32)
    
    return linear_buffer

def transfer_to_gpu(linear_buffer, gpu_device):
    # Step 5: Compact copy using standard memory copy operation
    gpu_buffer = gpu_device.allocate(size=linear_buffer.size)
    gpu_device.memcpy(dst=gpu_buffer, src=linear_buffer.data, size=linear_buffer.size)
    return gpu_buffer

def sample_nanovdb(gpu_buffer, x, y, z, interpolation_order=1):
    # Encode voxel coordinates into a 64-bit key for hashing
    key = encode_voxel_key(x, y, z)
    # Lookup the corresponding leaf node in the linear buffer
    leaf = lookup_leaf(gpu_buffer, key)
    # Apply interpolation (0th to 3rd order) and gradient computation
    value = interpolate(leaf.values, x, y, z, order=interpolation_order)
    return value
```

## Subtopics

### [NanoVDB Volume Loading and GPU Transfer](4997-nanovdb-volume-loading-and-gpu-transfer.md)
This method reads a serialized NanoVDB grid from disk, extracts its raw data buffer, and transfers it to a GPU buffer. It bridges the linearized VDB data structure and GPU memory by parsing the grid handle, computing buffer metadata, and uploading the data via a managed array.

### [Accelerated Sparse Convolutional Operators](9795-accelerated-sparse-convolutional-operators.md)
Accelerated Sparse Convolutional Operators are a set of GPU-optimized CUDA kernels designed to perform stencil-based convolutions on sparse voxel grids represented by the NanoVDB data structure. They address the performance bottleneck of applying 3D convolutional filters to sparse data by adapting the computation strategy to the local occupancy density and feature depth of the input grid. Unlike generic sparse convolution libraries that rely on gather-scatter paradigms, these operators exploit the linear locality of NanoVDB indices to use local densification in shared memory and tensor cores, achieving superior performance in leaf nodes with occupancy above 20% and high-occupancy brick regions. They build on the linear, GPU-optimized implementation of VDB [NanoVDB Linear Representation](1527-nanovdb-linear-representation.md) and complement the volume loading and transfer pipeline [NanoVDB Volume Loading and GPU Transfer](4997-nanovdb-volume-loading-and-gpu-transfer.md).

## Operating characteristics
- **Time Complexity**: O(1) random access for retrieval due to linearized structure and hashing [S4, unofficial].
- **Memory Complexity**: 4–6× reduction in memory footprint compared to OpenVDB [S2, unofficial].
- **Performance**: Optimized for GPU retrieval and sampling; supports 0th to 3rd order interpolation and gradient computation [S1].
- **Strengths**: High portability (CPU/GPU, x86/ARM, shading languages), compact memory layout, fast on-the-fly decompression during rendering [S1][S2, unofficial].
- **Limitations**: No support for dynamic topology changes; rudimentary modification support; quantization errors [S1][S2, S4, unofficial].
- **When to Use**: Rendering and simulation workloads where the grid is static, and ML workloads via Index-Grids [S1][S4, unofficial].
- **When Not to Use**: Applications requiring frequent topology modifications or dynamic voxel insertion/deletion [S4, unofficial].

## Background
NanoVDB was introduced by Mattias Museth [Mus21] as a narrowly-scoped subset of OpenVDB aimed at maximizing portability for CPU/GPU, x86/ARM, and shading languages [S4, unofficial]. It freezes geometric sizes and replaces allocation-on-access with allocation-on-initialization [S4, unofficial]. The structure is a shallow B+tree, an extended brickmap design ported to the GPU for ray tracing, aimed at simulation and film volumes rather than game edits [S3]. It is used for on-the-fly decompression during rendering [S1].

## Sources
[S1] GPU Volume Rendering with Hierarchical Compression Using VDB, https://arxiv.org/pdf/2504.04564, fetched 2026-10-26
[S2] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks | NVIDIA, https://www.youtube.com/watch?v=IfgeduMv_ns, fetched 2026-11-04 (unofficial)
[S3] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
[S4] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
[S5] fVDB: A Deep-Learning Framework for Sparse, Large-Scale, and High-Performance Spatial Intelligence, https://research.nvidia.com/labs/prl/publication/williams2024fvdb/, fetched 2026-10-30
