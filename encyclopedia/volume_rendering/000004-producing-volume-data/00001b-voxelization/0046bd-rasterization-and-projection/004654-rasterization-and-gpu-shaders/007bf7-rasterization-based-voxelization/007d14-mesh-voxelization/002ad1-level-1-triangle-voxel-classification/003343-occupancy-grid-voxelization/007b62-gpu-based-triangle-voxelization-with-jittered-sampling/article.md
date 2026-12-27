# GPU-based Triangle Voxelization with Jittered Sampling

Also called: Jittered Triangle Voxelization, Stochastic Mesh Voxelization

## Overview
This method converts triangle meshes into a 3D binary occupancy grid by stochastically sampling points within each triangle and marking the corresponding voxels as occupied [S1, unofficial]. It uses parallel GPU threads to generate jittered samples, trading sampling accuracy for computational speed based on the number of samples per triangle [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `vertices` (array of vertex structures containing 3D position data), `faceIndices` (array of indices defining the triangles, storing 4 integers per face), `c_aabb` (device global variable of type `AABBGPU` representing the axis-aligned bounding box of the voxel grid), `c_gridDimensions` (device global variable of type `uvec3` storing the width, height, and depth of the voxel grid), `numFaces` (total number of triangles), `numSamples` (number of jittered samples per triangle face), and `noise` (array of 2D vectors used as jitter offsets) [S1, unofficial].
*   **Outputs:** `grid` (1D array representing the occupancy grid, where `1` indicates an occupied voxel) [S1, unofficial].

**Data Structures:**
*   `vertices`: Array of vertex structures containing position data [S1, unofficial].
*   `faceIndices`: Array of indices defining the triangles [S1, unofficial].
*   `noise`: Pre-generated array of 2D vectors (`vec2`) used as jitter offsets [S1, unofficial].
*   `c_aabb`: Device global variable of type `AABBGPU`, representing the bounding box of the voxel grid [S1, unofficial].
*   `c_gridDimensions`: Device global variable of type `uvec3`, storing the width ($W$), height ($H$), and depth ($D$) of the voxel grid [S1, unofficial].
*   `grid`: 1D array of size $W \times H \times D$ [S1, unofficial].

**Numbered Steps:**
1.  Each GPU thread calculates a unique `threadID` using `threadIdx.x + blockIdx.x * blockDim.x` [S1, unofficial].
2.  The thread checks if `threadID < numFaces * numSamples`; if not, it exits [S1, unofficial].
3.  The thread determines the triangle index (`faceIdx`) and the sample index (`sampleIdx`) within that triangle [S1, unofficial].
4.  The thread fetches the three vertices ($v_1, v_2, v_3$) of the triangle from the `vertices` array using `faceIndices` [S1, unofficial].
5.  The thread computes edge vectors $u = v_2 - v_1$ and $v = v_3 - v_1$ [S1, unofficial].
6.  The thread fetches a pre-generated jitter noise sample (`noiseSample`) from the `noise` array using `sampleIdx` [S1, unofficial].
7.  The thread normalizes the jitter: if `noiseSample.x + noiseSample.y >= 1.0f`, it reflects the sample via `noiseSample = 1.0f - noiseSample` [S1, unofficial].
8.  The thread computes the 3D point on the triangle: $point = v_1 + u \cdot noiseSample.x + v \cdot noiseSample.y$ [S1, unofficial].
9.  The thread maps the point to voxel indices $(x, y, z)$ using the bounding box `c_aabb` [S1, unofficial].
10. The thread calculates the 1D linear index in the grid: $positionIndex = x \cdot c\_gridDimensions.y \cdot c\_gridDimensions.z + y \cdot c\_gridDimensions.z + z$ [S1, unofficial].
11. The thread marks the voxel as occupied: `grid[positionIndex] = 1` [S1, unofficial].

**Formulas:**
*   Triangle Point:
    $$point = v_1 + (v_2 - v_1) \cdot s_x + (v_3 - v_1) \cdot s_y$$
    where $s_x, s_y$ are the normalized jitter coordinates [S1, unofficial].
*   Grid Index:
    $$positionIndex = x \cdot c\_gridDimensions.y \cdot c\_gridDimensions.z + y \cdot c\_gridDimensions.z + z$$
    where $(x, y, z)$ are the voxel coordinates derived from the point [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize_thread(threadID, vertices, faceIndices, noise, c_aabb, c_gridDimensions, grid, numFaces, numSamples):
    if threadID >= numFaces * numSamples:
        return

    faceIdx = (threadID // numSamples) * 4
    sampleIdx = threadID % numSamples

    idx0 = faceIndices[faceIdx]
    idx1 = faceIndices[faceIdx + 1]
    idx2 = faceIndices[faceIdx + 2]

    v1 = vertices[idx0]
    v2 = vertices[idx1]
    v3 = vertices[idx2]

    u = v2 - v1
    v = v3 - v1

    noiseSample = noise[sampleIdx]

    if noiseSample.x + noiseSample.y >= 1.0:
        noiseSample = 1.0 - noiseSample

    point = v1 + u * noiseSample.x + v * noiseSample.y

    voxelIndices = c_aabb.getVoxel(point)
    x, y, z = voxelIndices.x, voxelIndices.y, voxelIndices.z

    positionIndex = x * c_gridDimensions.y * c_gridDimensions.z + y * c_gridDimensions.z + z

    grid[positionIndex] = 1
```

**Edge Cases and Pitfalls:**
*   **Jitter Normalization:** If the sum of jitter coordinates exceeds 1.0, the point lies outside the triangle [S1, unofficial]. The method handles this by reflecting the jitter (`1.0 - noiseSample`) [S1, unofficial].
*   **Thread Launch Size:** The kernel expects exactly `numFaces * numSamples` threads to be launched [S1, unofficial].
*   **Precision:** Floating-point precision in point-to-voxel mapping can cause boundary errors. The AABB implementation must handle points exactly on the boundary consistently [G].

## Subtopics

### Stochastic Triangle Sampling Voxelization
A variant that fills a regular 3D grid by sampling random points on input triangles [S1, unofficial]. It differs by explicitly supporting concurrent processing of multiple model components using CUDA streams to overlap voxelization tasks [S1, unofficial]. The number of samples `n` controls the accuracy-speed trade-off: fewer samples are faster but less accurate, while more samples are slower but more accurate [S1, unofficial]. It is implemented in the CUDAVoxelizer project to generate `.ply` and `.obj` files [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of faces and $S$ is the number of samples per face [G].
*   **Memory Complexity:** $O(W \cdot H \cdot D)$ for the occupancy grid, plus $O(N)$ for vertices and $O(S)$ for noise samples [G].
*   **Performance:** Benchmarked on AMD Ryzen Threadripper 3970X and 2x NVIDIA A6000. Performance is measured in milliseconds, excluding data transfer to the GPU [S1, unofficial].
*   **Strengths:** Highly parallelizable on GPU hardware and easy to tune accuracy via sample count [S1, unofficial].
*   **Limitations:** Stochastic nature means results may vary slightly between runs. Requires careful tuning of `numSamples` for desired accuracy [S1, unofficial].
*   **When to use:** When a quick, approximate occupancy grid is needed for large meshes, and deterministic precision is not critical [S1, unofficial].
*   **When not to use:** When exact boundary representation is required, or when memory bandwidth is a bottleneck for large grids [G].

## Background
The method is implemented in the CUDAVoxelizer project, an open-source tool developed using CUDA 11.8, OpenGL 4.5, and ImGui 1.82 [S1, unofficial]. It is designed to generate `.ply` and `.obj` files from voxels filled by input model polygons, supporting models loaded via Assimp [S1, unofficial]. The project includes a naïve shading scenario for visualization [S1, unofficial].

## Sources
[S1] EMinsight/CUDAVoxelizer, https://github.com/EMinsight/CUDAVoxelizer, fetched 2026-11-06 (unofficial)
