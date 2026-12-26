# Voxel Translation Generation

Also called: Occupied Voxel Translation Array Generation, GPU Voxel Center List Construction [S1, unofficial]

## Overview
Voxel Translation Generation is a method to generate a list of translation vectors for each occupied voxel, effectively creating an instance list for instanced rendering [S1, unofficial]. It filters a dense voxel grid to extract only the centers of non-empty cells, mapping their discrete indices to world-space coordinates [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 1D occupancy grid `grid` of size `numVoxels` (where `grid[i] > 0` indicates an occupied voxel), the grid dimensions `c_gridDimensions` (width, height, depth), the bounding box minimum `c_aabb.min`, and the voxel step length `c_aabb.stepLength` [S1, unofficial].
*   **Output:** An array `translation` of `vec3` containing the world-space center coordinates of occupied voxels, and a counter `count` tracking the number of occupied voxels [S1, unofficial].

**Data Structures:**
*   `grid`: 1D array of integers or floats, size `numVoxels` [S1, unofficial].
*   `translation`: 1D array of `vec3` (3 floats), size equal to the number of occupied voxels [S1, unofficial].
*   `count`: Integer scalar or atomic counter [S1, unofficial].

**Steps:**
1.  **Thread Indexing:** Each thread computes a unique global index `cellIdx` based on its block and thread ID [S1, unofficial].
2.  **Occupancy Check:** The thread checks if `cellIdx` is within the bounds of `numVoxels` and if `grid[cellIdx] > 0` [S1, unofficial].
3.  **Index Assignment:** If occupied, the thread atomically increments a global counter `count` to obtain a unique `translationIndex` for this voxel [S1, unofficial].
4.  **Coordinate Decomposition:** The 1D `cellIdx` is decomposed into 3D integer coordinates $(x, y, z)$ using the grid dimensions [S1, unofficial].
5.  **Center Calculation:** The world-space center is calculated by applying the bounding box offset, scaling by the voxel size, and adding the half-voxel offset [S1, unofficial].

**Formulas:**
The decomposition of the 1D index into 3D coordinates is:
$$x = \left\lfloor \frac{\text{cellIdx}}{c\_gridDimensions.y \times c\_gridDimensions.z} \right\rfloor$$
$$y = \left\lfloor \frac{(\text{cellIdx} \pmod{c\_gridDimensions.y \times c\_gridDimensions.z})}{c\_gridDimensions.z} \right\rfloor$$
$$z = (\text{cellIdx} \pmod{c\_gridDimensions.y \times c\_gridDimensions.z}) \pmod{c\_gridDimensions.z}$$
The translation vector is:
$$\text{translation}[\text{translationIndex}] = c\_aabb.min + c\_aabb.stepLength \times \vec{3}(x, y, z) + \frac{c\_aabb.stepLength}{2.0}$$
[S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard CUDA execution configuration variables
# threadIdx.x: thread index within a block
# blockIdx.x: block index within a grid
# blockDim.x: number of threads per block
# atomic_add: standard atomic increment operation
# vec3: 3-component floating-point vector
def voxel_translation_kernel(grid, num_voxels, c_grid_dimensions, c_aabb_min, c_aabb_step_length, count, translation):
    cell_idx = threadIdx.x + blockIdx.x * blockDim.x
    if cell_idx < num_voxels and grid[cell_idx] > 0:
        translation_index = atomic_add(count, 1)
        y_dim = c_grid_dimensions[0]
        z_dim = c_grid_dimensions[1]
        x = cell_idx // (y_dim * z_dim)
        y = (cell_idx % (y_dim * z_dim)) // z_dim
        z = (cell_idx % (y_dim * z_dim)) % z_dim
        center_offset = vec3(x, y, z) * c_aabb_step_length
        half_step = vec3(c_aabb_step_length / 2.0)
        translation[translation_index] = c_aabb_min + center_offset + half_step
```

**Parameters:**
*   `numVoxels`: Total number of voxels in the dense grid [S1, unofficial].
*   `count`: A pointer to a counter used to assign unique indices to occupied voxels [S1, unofficial].
*   `translation`: An output array of `vec3` to store the center positions of occupied voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Voxel Instance Loading
A method to load voxel data for rendering, setting up Vertex Array Objects (VAOs) and multi-instance Vertex Buffer Objects (VBOs) with the generated translation data [S1, unofficial].
*   **Definition:** A method to load voxel data for rendering, setting up VAOs and multi-instance VBOs with translation data [S1, unofficial].
*   **Steps:**
    1.  Set the number of voxels and voxel length parameters: `_numVoxels = numVoxels`, `_voxelLength = voxelScale` [S1, unofficial].
    2.  Build the VAO structure: `this->buildVao(component)` [S1, unofficial].
    3.  Define a multi-instance VBO for positions with a default value of 0: `component->_vao->defineMultiInstancingVBO(VAO::VBO_MULTI_POSITION, vec3(.0f), .0f, GL_FLOAT)` [S1, unofficial].
    4.  Set the VBO data using the translation array: `component->_vao->setVBOData(VAO::VBO_MULTI_POSITION, translation, numVoxels)` [S1, unofficial].
*   **Parameters:**
    *   `translation`: Array of `vec3` containing the center positions of occupied voxels [S1, unofficial].
    *   `numVoxels`: Number of occupied voxels [S1, unofficial].
    *   `voxelScale`: The size of each voxel (step length) [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
It is implemented in the CUDAVoxelizer project [S1, unofficial]. It is part of a chain of coordinate space conversions designed to prepare voxel data for efficient GPU rendering via instancing [S1, unofficial].

## Sources
[S1] EMinsight/CUDAVoxelizer, https://github.com/EMinsight/CUDAVoxelizer, fetched 2026-11-06 (unofficial)
