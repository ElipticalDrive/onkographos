# CUDA Backprojection Implementation
Also called: CUDA Core Implementation, CUDA Parallelization Strategy
## Overview
This method implements the backprojection step of differentiable X-ray computed tomography on NVIDIA GPUs using CUDA [S1, unofficial][S2, unofficial]. It efficiently maps projection data into a 3D reconstruction volume by parallelizing computation over the output space (reconstruction voxels) [S1, unofficial][S2, unofficial]. It is distinguished from CPU implementations by its use of 3D thread blocks and 3D texture memory for input data access, and it supports both Siddon and SF projector models [S1, unofficial][S2, unofficial]. It builds on [GPU Backprojection](5843-gpu-backprojection.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** CT projection data stored as a contiguous 32-bit floating-point array [S1, unofficial][S2, unofficial].
*   **Output:** Reconstruction volume stored as a contiguous 32-bit floating-point array [S1, unofficial][S2, unofficial].
*   Users provide pointers to these arrays [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Projection Data:** Contiguous 1D array of `float32` values representing the 2D projection images [S1, unofficial][S2, unofficial].
*   **Reconstruction Volume:** Contiguous 1D array of `float32` values representing the 3D voxel grid [S1, unofficial][S2, unofficial].
*   **Texture Memory:** 3D texture memory is used for input data (CT projections for backprojection) [S1, unofficial][S2, unofficial].

**Parameters:**
*   **Geometry:** Three CT geometries are supported, though specific configurations are Not given in the sources [S1, unofficial][S2, unofficial].
*   **Projector Model:** Either "Siddon" or "SF" [S1, unofficial][S2, unofficial].
*   **Thread Configuration:** 3D thread blocks are used for parallelization [S1, unofficial][S2, unofficial].

**Algorithm Steps:**
1.  **Data Preparation:** If the input projection data is not already on the GPU, copy it from CPU memory to GPU global memory [S1, unofficial][S2, unofficial].
2.  **Texture Binding:** Bind the input projection data to 3D texture memory [S1, unofficial][S2, unofficial].
3.  **Kernel Launch:** Launch a CUDA kernel where computation is parallelized over the reconstruction voxels using 3D threads [S1, unofficial][S2, unofficial].
4.  **Voxel Processing:** Each thread processes its assigned voxel using the 3D texture memory for data access [S1, unofficial][S2, unofficial].
5.  **Result Retrieval:** If the output was computed on the GPU, copy the reconstruction volume back to CPU memory [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def run_backprojection(projection_data, reconstruction_volume, volume_shape, projection_shape, geometry):
    # Data Preparation: Copy to GPU if not already present [S1, unofficial][S2, unofficial]
    d_projection = allocate_and_copy_to_device(projection_data)
    d_volume = allocate_and_copy_to_device(reconstruction_volume)

    # Texture Binding: Bind input projection data to 3D texture memory [S1, unofficial][S2, unofficial]
    texture_obj = bind_to_3d_texture(d_projection, projection_shape)

    # Kernel Launch: Parallelize over reconstruction voxels using 3D threads [S1, unofficial][S2, unofficial]
    block = (16, 16, 16)
    grid = tuple((s + b - 1) // b for s, b in zip(volume_shape, block))
    # CUDA kernel launch syntax omitted; see CUDA programming guide [G]

    # Result Retrieval: Copy result back to CPU [S1, unofficial][S2, unofficial]
    return copy_from_device_to_host(d_volume)

def allocate_and_copy_to_device(data): return data
def bind_to_3d_texture(data, shape): return data
def copy_from_device_to_host(data): return data
```

**Edge Cases and Pitfalls:**
*   **Data Transfer Overhead:** If data is not on the GPU, the copy overhead can dominate computation time [S1, unofficial][S2, unofficial].
*   **Missing Implementation Details:** Specific ray-tracing formulas, accumulation logic, and boundary handling are Not given in the sources [S1, unofficial][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Performance:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial][S2, unofficial].

## Background
The CUDA backprojection implementation was developed as part of a differentiable forward projector for X-ray computed tomography [S1, unofficial][S2, unofficial]. The implementation is part of a library that provides both CPU and GPU versions of forward and backprojection algorithms for three CT geometries using Siddon and SF projector models [S1, unofficial][S2, unofficial]. It integrates with PyTorch via a `Projector` class derived from `torch.nn.Module` to enable automatic differentiation [S1, unofficial].

## Sources
[S1] PDF Differentiable Forward Projector for X-ray Computed Tomography, https://differentiable.xyz/papers-2023/paper_48.pdf, fetched 2026-10-29 (unofficial)
[S2] Differentiable Forward Projector for X-ray Computed ..., https://openreview.net/forum?id=dX8khDFGHv, fetched 2026-11-06 (unofficial)
