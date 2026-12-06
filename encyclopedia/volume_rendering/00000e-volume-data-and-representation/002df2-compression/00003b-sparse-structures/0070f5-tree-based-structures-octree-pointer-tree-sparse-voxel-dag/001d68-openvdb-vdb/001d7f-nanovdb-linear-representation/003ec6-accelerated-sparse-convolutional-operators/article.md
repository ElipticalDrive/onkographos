# Accelerated Sparse Convolutional Operators

Also called: NanoVDB Convolution, Sparse Convolution Kernels

## Overview
Accelerated Sparse Convolutional Operators are a set of GPU-optimized CUDA kernels designed to perform stencil-based convolutions on sparse voxel grids represented by the NanoVDB data structure [S1]. They solve the performance bottleneck of applying 3D convolutional filters to sparse data by adapting the computation strategy to the local occupancy density and feature depth of the input grid [S1]. Unlike generic sparse convolution libraries that rely on gather-scatter paradigms, these operators exploit the linear locality of NanoVDB indices to use local densification in shared memory and tensor cores, achieving superior performance in leaf nodes with occupancy above 20% and high-occupancy brick regions [S1].

## How it works
The method implements three distinct kernel strategies based on the sparsity pattern and feature depth of the input data. The operators are integrated into a deep learning framework (e.g., PyTorch) and operate on `GridBatch` and `JaggedTensor` structures [S1].

### Inputs and Outputs
*   **Input:** A `GridBatch` containing NanoVDB index grids and a `JaggedTensor` containing per-voxel feature data. The `JaggedTensor` consists of `jdata` (concatenated feature vectors), `joffsets` (start/end indices for each grid in the batch), and `jidx` (grid index for each element) [S1].
*   **Output:** A `JaggedTensor` with the same structure, containing the convolved feature vectors.

### Data Structures
The NanoVDB structure provides a linear index for active voxels. Active voxels in a contiguous sub-sequence of linear indices are geometrically clustered [S1]. This allows treating the linear index as a "hash key" with built-in locality, making the structure compatible with hash-based sparse convolution backends like SpConv v2 [S1].

### Kernel Strategies

#### Scenario 1: Low-depth convolutions (Leaf Node)
Used for leaf nodes with occupancy $\ge 20\%$ and shallow feature depths (e.g., width 8) [S1].

1.  **Shared Memory Allocation:** Allocate shared memory for a $10 \times 10 \times 10$ input window straddling the $8 \times 8 \times 8$ leaf node, including a 1-voxel halo. For FP32/TF32 data with feature width 8, the footprint is 31.25 KB [S1]. Allocate an $8 \times 8 \times 8$ output buffer of 16-wide feature vectors (32 KB footprint) [S1].
2.  **Data Loading:** Fetch input activations from global memory into the shared memory window.
3.  **Warp Subdivision:** Subdivide the $8^3$ local domain into 32 subtiles of size $8 \times 2 \times 1$. Assign each subtile to a warp (1024 total threads) [S1].
4.  **Tensor Core GEMM:** Within each warp, use $16 \times 16 \times 8$ WMMA tensor core GEMMs (TF32 precision with FP32 accumulate) to apply each of the 27 stencil spokes [S1].
5.  **Writeback:** Write the convolution result to global memory. Since active indices within a leaf node are sequentially indexed, the writeback occurs on a fully sequential memory range [S1].

#### Scenario 2: High local occupancy (Brick)
Used for macroscopically sparse domains with high local density (>60-70% occupancy in local windows) and moderate-to-high feature depths (width $\ge 32$) [S1].

1.  **Window Definition:** Define a $4 \times 2 \times 2$ output window. Fetch input activations on-demand from a $6 \times 4 \times 4$ spatial extent including a 1-voxel halo [S1].
2.  **Custom Tensor Core Implementation:** Use a custom implementation via the CuTe library to perform the convolution [S1].
3.  **Compute:** Execute the locally-dense convolution on the $4 \times 2 \times 2$ window. This approach exceeds 70% peak compute bandwidth for feature depths 32-64 and >90% for depths $\ge 128$ [S1].
4.  **Output:** Produce the convolution result for the $4 \times 2 \times 2$ block.

#### Scenario 3: Highly sparse topology, high feature depth (LGGS)
Used when occupancy is very low (average active neighbors $\le 4-5$ out of 26) and feature depth is high ($\ge 128$) [S1]. Standard gather-GEMM-scatter is inefficient due to multiple streaming passes and scattering overhead [S1].

1.  **Blocking:** Block the operation on a contiguous subsequence of output indices from the NanoVDB structure, typically 64 indices at a time. Due to NanoVDB mapping, these indices correspond to geometrically clustered coordinates [S1].
2.  **Gather:** Gather input activations for the 27 stencil offsets.
3.  **Shared Memory Scatter Destination:** Instead of scattering directly to global memory, use a temporary buffer in GPU shared memory as the destination for scatter operations on the 64 indices [S1].
4.  **Accumulation:** Collect contributions from all 27 stencil offsets into the shared memory buffer.
5.  **Compute:** Perform the GEMM operations on the accumulated data.
6.  **Writeback:** Write the final results to global memory.

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for Scenario 1 (Leaf Node Convolution)
# Assumes CUDA context, shared memory allocation, and warp-level operations

def convolve_leaf_node(leaf_node, input_features, weights):
    # 1. Shared Memory Allocation
    # Input window: 10x10x10, Output buffer: 8x8x8
    shared_input = allocate_shared_memory(10, 10, 10, feature_width)
    shared_output = allocate_shared_memory(8, 8, 8, feature_width)
    
    # 2. Data Loading
    # Fetch 10x10x10 window from global memory, including 1-voxel halo
    fetch_from_global_to_shared(leaf_node, shared_input)
    
    # 3. Warp Subdivision
    # 32 subtiles of 8x2x1 assigned to warps
    num_warps = 32
    for warp_id in range(num_warps):
        # 4. Tensor Core GEMM
        # 16x16x8 WMMA GEMM for each of 27 stencil spokes
        # TF32 precision, FP32 accumulate
        for spoke in range(27):
            wmma_gemm(shared_input, weights[spoke], shared_output, warp_id)
            
    # 5. Writeback
    # Sequential write to global memory
    write_shared_to_global(shared_output, leaf_node.active_indices)

# Pseudocode for Scenario 3 (Highly Sparse, High Depth)
def convolve_highly_sparse(grid_batch, jagged_tensor, weights):
    # 1. Blocking
    # Process 64 contiguous indices at a time
    block_size = 64
    num_blocks = ceil(jagged_tensor.num_elements / block_size)
    
    for block_id in range(num_blocks):
        # 2. Gather
        # Gather input activations for 27 stencil offsets
        # Indices are clustered due to NanoVDB locality
        gathered_inputs = gather_inputs(jagged_tensor, block_id, block_size, offsets=27)
        
        # 3. Shared Memory Scatter Destination
        # Use shared memory buffer for scatter
        shared_scatter_buffer = allocate_shared_memory(block_size, feature_width)
        
        # Scatter inputs to shared buffer
        scatter_to_shared(gathered_inputs, shared_scatter_buffer)
        
        # 4. Compute
        # Perform GEMM on accumulated data
        result = gemm(shared_scatter_buffer, weights)
        
        # 5. Writeback
        # Write to global memory
        write_to_global(result, jagged_tensor, block_id, block_size)
```

### Parameters
*   **Leaf Node Size:** $8 \times 8 \times 8$ [S1].
*   **Input Window Size (Scenario 1):** $10 \times 10 \times 10$ [S1].
*   **Output Window Size (Scenario 2):** $4 \times 2 \times 2$ [S1].
*   **Input Window Size (Scenario 2):** $6 \times 4 \times 4$ [S1].
*   **Feature Width (Scenario 1):** 8 (typical for low-depth) [S1].
*   **Feature Width (Scenario 2/3):** $\ge 32$ (moderate-to-high) [S1].
*   **Tensor Core Precision:** TF32 with FP32 accumulate [S1].
*   **Block Size (Scenario 3):** 64 indices [S1].

### Edge Cases and Pitfalls
*   **Low Occupancy in Leaf Nodes:** If leaf node occupancy is below 20%, the local densification approach (Scenario 1) may underperform compared to gather-scatter methods due to unnecessary computation [S1].
*   **CPU Conversion Overhead:** In hash-based sparse convolution variants (see Subtopics), conversion routines may run on CPU, which is suboptimal [S3].
*   **Shift Invariance:** Unlike dense convolutions, sparse convolutions on octree structures are not shift-invariant by design [S3].

## Subtopics

### [Sparse Convolution](9837-sparse-convolution.md)
Sparse convolution is a variant of standard convolution where only a subset of input elements, defined by a support set of indices, is used to improve computational efficiency. It differs from standard convolution by selecting specific input elements rather than processing all elements in the kernel window. This method serves as a core operator for sparse VDB grids, supporting various sparsity levels and feature depths.

### Jagged Tensors
A novel data processing paradigm that unlocks aggressive optimizations in the application of stencil-based operators (such as convolution) by handling irregular data layouts efficiently [S1]. A data structure in fVDB for encoding a minibatch of sparse voxel grids where each grid has a different number of voxels, efficiently storing per-voxel features contiguously in memory [S1]. Tensor shape notation: -1 refers to a jagged dimension. For example, a JaggedTensor containing voxel coordinates of a GridBatch has shape $[k, -1, 3]$ [S1]. A JaggedTensor consists of three parts: (a) `jdata`: a $[\sum n_i, *]$-shaped tensor equivalent to concatenating $n_1, ..., n_k$ along their first axis; (b) `joffsets`: a $[k, 2]$-shaped tensor such that `joffsets[i, :]` is the start and end tensor $n_i$ in `jdata`; (c) `jidx`: a $[\sum n_i]$-shaped tensor such that `jidx[i]` is the index (from 0 to $k-1$) of the $i$-th element in `jdata` [S1]. Used in fVDB to improve performance of convolution and other stencil operations on sparse data [S1]. Used to encode per-voxel features in a minibatch of sparse voxel grids, where each grid has a different number of voxels [S1].

### Dense Convolutions with Zeroing for Sparse Voxels
A technique to handle sparse voxel grids in the generator by using dense convolutions and zeroing out feature map values for pruned voxels, instead of using sparse convolution libraries [S2]. FID 14.4 for sparse implementation on FFHQ 256 [S2]. FID 9.0 for dense implementation on FFHQ 256 [S2]. Sparse convolutions training iterations: 30M [S2]. Dense convolutions training iterations: 60M [S2]. Dense convolutions with zeroing allow training for 60M iterations compared to 30M for sparse convolutions, improving FID from 14.4 to 9.0 on FFHQ 256 [S2].

### Hash-based Sparse Convolution
A custom convolutional layer that operates on feature maps represented as hash tables instead of dense arrays, supporting strided convolutions and up-convolutions with arbitrary filter sizes [S3]. Step: Convert the sparse feature map (hash table) to a feature matrix using a custom operation analogous to im2col [S3]. Multiply the feature matrix by the weight matrix of the layer [S3]. Execute matrix multiplication on GPU using standard optimized functions [S3]. Convert the result back into a sparse feature tensor (hash table) using a custom operation analogous to col2im [S3]. Parameter: Filter sizes: arbitrary sizes are supported, though experiments primarily use $2 \times 2 \times 2$ for up-convolutions [S3]. Pitfall: The conversion routines currently run on CPU, which is suboptimal, though computation times remain comparable to dense convolutions at $32^3$ resolution [S3]. Complexity: Memory and computation scale near-quadratically for real-world objects (representing smooth 2D surfaces in 3D space), whereas dense grids scale cubically [S3]. Comparison: Unlike dense convolutions, OGN convolutions are not shift invariant by design [S3].

## Operating characteristics
*   **Performance (Scenario 1):** Superior performance relative to SpConv v2 default backend in leaf nodes with occupancy of 20% or higher, up to a 2.5x-3x advantage for a dense domain [S1].
*   **Performance (Scenario 2):** Exceeds 70% peak compute bandwidth for moderate feature depths of 32-64, and above 90% for feature depths of 128 or higher [S1]. Outperforms SpConv v2 for occupancy patterns exceeding 60-70% on average across $4 \times 2 \times 2$ windows, with notable margin in dense/semi-dense domains [S1].
*   **Compatibility:** NanoVDB is compatible with SpConv v2 by treating the linear index of each active voxel as a 'hash key' with built-in locality properties, matching SpConv v2 efficiency at the operator level [S1].
*   **Complexity (Hash-based):** Memory and computation scale near-quadratically for real-world objects, whereas dense grids scale cubically [S3].
*   **Strengths:** High performance on GPU via tensor cores; efficient handling of varying sparsity patterns; integration with deep learning frameworks [S1].
*   **Limitations:** Requires custom CUDA implementation; shift invariance is not guaranteed for octree-based sparse convolutions [S3].

## Background
The Accelerated Sparse Convolutional Operators are part of the fVDB framework, a deep-learning framework for sparse, large-scale, and high-performance spatial intelligence [S1]. fVDB exposes differentiable deep learning primitives that operate on minibatches of sparse voxel grids [S1]. The framework is fully integrated with PyTorch and demonstrates effectiveness on tasks such as large-scale point-cloud segmentation, high-resolution 3D generative modeling, unbounded scale Neural Radiance Fields, and large-scale point cloud reconstruction [S1]. The operators leverage the NanoVDB linear representation, which is GPU-optimized and allows compact copying via memcpy [Parent].

## Sources
[S1] fVDB: A Deep-Learning Framework for Sparse, Large-Scale, and High-Performance Spatial Intelligence, https://research.nvidia.com/labs/prl/publication/williams2024fvdb/, fetched 2026-10-30
[S2] VoxGRAF: Fast 3D-Aware Image Synthesis with Sparse Voxel Grids, https://doi.org/10.52202/068431-2464, fetched 2026-10-26
[S3] Octree Generating Networks: Efficient Convolutional Architectures for High-resolution 3D Outputs, https://doi.org/10.1109/iccv.2017.230, fetched 2026-10-26
