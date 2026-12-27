# GPU Evaluation and Occupancy Assembly

Also called: CUDA Voxelization Kernel

## Overview
This method performs GPU-accelerated voxelization by evaluating geometric primitives against a target grid and assembling occupancy data [S1, unofficial]. It serves as the computational core for [GPU-based Voxelization (CUDA)](14644-gpu-based-voxelization-cuda.md), translating continuous scene data into discrete voxel flags [G]. It differs from siblings like [Vessel Voxelizer](2321-vessel-voxelizer.md) and [Flexible Dual Grid Mesh Voxelization](2640-flexible-dual-grid-mesh-voxelization.md) by focusing on raw parallel evaluation and assembly rather than specific topological representations or mesh-based approaches [G].

## How it works
**Inputs and Outputs:**
The exact input tensor layouts and output bit-packing formats are not given in the sources [S1, unofficial]. The implementation processes scene data (e.g., 5 million splats) through a CUDA kernel named `collision_voxelization.cu` [S1, unofficial].

**Data Structures:**
The kernel allocates its own CUDA stream and raw `cudaMalloc` buffers, bypassing the application's memory pool [S1, unofficial]. Input tensors are copied to the host memory before processing [S1, unofficial].

**Steps:**
1. **Host Data Transfer:** Copy four tensors to the host memory, consuming approximately 220 MB for 5 million splats, because the voxelizer does not integrate with the project's tensor library [S1, unofficial].
2. **Host-Side Preprocessing:** Execute mathematical transformations (sigmoid, exponential, and quaternion-to-axes conversion) in a TBB thread pool loop, which duplicates work already performed by `SplatData` on the GPU [S1, unofficial].
3. **Kernel Execution:** Launch the `collision_voxelization.cu` kernel on the dedicated stream to evaluate primitive-voxel intersections [S1, unofficial]. // Note: The exact intersection logic is not provided in the sources.
4. **Post-Processing:** Perform outlier statistics calculation using six `nth_element` passes on the CPU, while bounds and BVH construction remain CPU-bound [S1, unofficial].

**Parameters:**
The `--auto` flag assumes scene units are in metres [S1, unofficial]. The `recommendCollisionVoxelSize` function floors values at 0.05 and rounds to 0.01 [S1, unofficial]. A 137,000 primitive scene scaled by 0.01 yields a voxel size of 0.05, resulting in a 16-cell grid with 48 voxels [S1, unofficial].

**Pitfalls:**
* **Memory Management:** Using raw `cudaMalloc` buffers with dedicated streams ignores the memory pool, causing VRAM to sit at 1.75 GB after model reset and peak at 2.25 GB for a 5 million primitive scene [S1, unofficial].
* **Redundant Computation:** Copying data to the host and redoing GPU-computed transformations wastes bandwidth and CPU cycles [S1, unofficial].
* **CPU Bottlenecks:** Host-side `std::sort` of bricks takes 1.9 seconds out of a 7.9-second total at 0.01 scale, and should run on the device [S1, unofficial]. Pipeline failures can block viewport initialization for all users and force `VK_KHR_fragment_shading_rate` enablement globally [S1, unofficial].

## Subtopics

### [GPU-Based Voxel Carving with Systematic Occlusion Handling](21365-gpu-based-voxel-carving-with-systematic-occlusion-handling.md)
This method computes the minimal visual hull of multiple people in real-time within multi-camera environments containing static occlusions. It solves incorrect voxel removal when foreground subjects are partially hidden by static background objects by integrating depth-based occlusion maps into the silhouette projection process. Unlike standard voxel carving, it preserves voxels occluded by known foreground/occluder geometry, ensuring the resulting hull is both correct and minimal. It builds on this method by providing the specific kernel logic for occlusion-aware carving.

## Operating characteristics
* **Memory:** High VRAM consumption due to raw buffer allocations and host-device data duplication, peaking at 2.25 GB for 5 million primitives [S1, unofficial].
* **Performance:** Bottlenecks include redundant host-side preprocessing and CPU-bound sorting of bricks (1.9 s `std::sort` out of 7.9 s total at 0.01 scale) [S1, unofficial].
* **Limitations:** Lack of integration with existing tensor libraries and memory pools leads to inefficiency [S1, unofficial].

## Background
This method originates from the LichtFeld-Studio project repository pull request [S1, unofficial]. It addresses the need for efficient, parallel voxel evaluation on the GPU, replacing legacy CPU-based voxelizers and dense paths [S1, unofficial].

## Sources
[S1] feat(collision): add compact GPU voxelization and pair export, https://github.com/MrNeRF/LichtFeld-Studio/pull/3789, fetched 2026-10-26 (unofficial)
