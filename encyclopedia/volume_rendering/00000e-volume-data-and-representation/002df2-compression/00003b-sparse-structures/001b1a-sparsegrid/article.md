# SparseGrid

Also called: SparseGrid Data Structure

## Overview
SparseGrid is a sparse adaptive grid that allocates memory only for cells explicitly added to the structure, making it suitable for large domains containing small active regions [S1, unofficial]. It differs from pointer-based trees by storing values and cell indices contiguously on the GPU device, eliminating pointer-chasing overhead [S1, unofficial]. It serves as the foundational data structure for GPU-based implicit surface extraction and distance queries [S1, unofficial].

## How it works
**Inputs and Outputs:**
The structure is initialized with a logical grid `shape` (number of sample points per dimension), an axis-aligned bounding box (`aabb_min`, `aabb_max`), and a `default_value` for unset points [S1, unofficial]. It accepts 1D `int32` tensors of linear cell indices for adding or removing cells [S1, unofficial]. It outputs tensors of corner coordinates, scalar values, and connectivity for active cells [S1, unofficial].

**Data Structures:**
The core state resides on the GPU device using Thrust containers [S1, unofficial]:
*   `values`: `thrust::device_vector<float>` storing scalar values at cell corners [S1, unofficial].
*   `cell_indices`: `thrust::device_vector<uint>` storing linear indices of active cells [S1, unofficial].
*   `shape`: `uint3` defining the logical grid dimensions [S1, unofficial].
*   `aabb_min`, `aabb_max`: `float3` defining the spatial bounds [S1, unofficial].
*   `default_value`: `float` for unset points (default `FLT_MAX`) [S1, unofficial].

**Numbered Steps:**
1.  **Add Cells:** `add_cells` accepts a 1D `int32` tensor of linear indices and registers those cells as active [S1, unofficial].
2.  **Remove Cells:** `remove_cells` accepts a 1D `int32` tensor of linear indices and deregisters those cells [S1, unofficial].
3.  **Get Corner Coordinates:** `get_points_by_cell_indices` accepts a 1D `int32` tensor of cell indices and returns an $(N, 8, 3)$ `float32` tensor containing the 3D coordinates of the 8 corners for each cell [S1, unofficial].
4.  **Filter Iso-surface Cells:** `filter_cell_indices` accepts `cell_indices`, `values` (shape $N, 8$), and a `level` (default $0.0$) [S1, unofficial]. It returns a 1D `int32` tensor of indices for cells where the scalar values cross the iso-surface threshold [S1, unofficial].
5.  **Get Dual Quads:** `get_dual_quads` takes `edges` (`NDArray<uint2>`) and `is_out` (`NDArray<bool>`) and returns a tuple of `thrust::device_vector<int4>` (quad vertices), `thrust::device_vector<bool>` (orientation flags), and `thrust::device_vector<uint2>` (deduplicated edge indices) [S1, unofficial].
6.  **Get Grid View:** Returns a `GridView` struct containing `shape`, `aabb_min`, `aabb_max`, pointers to `values.data()` and `cell_indices.data()`, and a boolean flag `true` [S1, unofficial].

**Formulas:**
Cells are identified by linear indices within the implied lattice defined by `shape` [S1, unofficial]. The total number of sample points in the full grid is $\text{shape}.x \times \text{shape}.y \times \text{shape}.z$ [S1, unofficial]. The number of active cells is $\text{cell\_indices.size()}$ [S1, unofficial]. The number of corner points associated with active cells is $\text{cell\_indices.size()} \times 8$ [S1, unofficial]. Grid spacing is not given in the sources.

**Parameters:**
*   `shape`: `uint3`, number of sample points in each dimension [S1, unofficial].
*   `aabb_min`: `float3`, minimum corner of the bounding box. Default is $[-1, -1, -1]$ [S1, unofficial].
*   `aabb_max`: `float3`, maximum corner of the bounding box. Default is $[1, 1, 1]$ [S1, unofficial].
*   `default_value`: `float`, scalar value for unset points. Default is $\text{FLT\_MAX}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Triangles:** When computing closest points on triangles, degenerate cases (zero area) must be handled to avoid division by zero in barycentric coordinate calculations [S1, unofficial]. The source code checks `sum == 0.0f` and returns vertex `a` [S1, unofficial].
*   **NaN Handling:** Predicates exist to filter out NaN values in point clouds or grid data [S1, unofficial].
*   **Centroid Placement:** When placing vertices at the centroid of edge intersection points, no clipping is needed because the centroid of points on the cell boundary always lies inside the cell [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SparseGrid:
    def __init__(self, shape, aabb_min, aabb_max, default_value=float('inf')):
        self.shape = list(shape)
        self.aabb_min = list(aabb_min)
        self.aabb_max = list(aabb_max)
        self.default_value = default_value
        self.cell_indices = []
        self.values = {}

    def add_cells(self, linear_indices):
        for idx in linear_indices:
            if idx not in self.cell_indices:
                self.cell_indices.append(idx)
                if idx not in self.values:
                    self.values[idx] = [self.default_value] * 8

    def remove_cells(self, linear_indices):
        for idx in linear_indices:
            if idx in self.cell_indices:
                self.cell_indices.remove(idx)
            if idx in self.values:
                del self.values[idx]

    def get_points_by_cell_indices(self, cell_indices):
        points = []
        dx = (self.aabb_max[0] - self.aabb_min[0]) / (self.shape[0] - 1)
        dy = (self.aabb_max[1] - self.aabb_min[1]) / (self.shape[1] - 1)
        dz = (self.aabb_max[2] - self.aabb_min[2]) / (self.shape[2] - 1)
        for idx in cell_indices:
            iz = idx // (self.shape[0] * self.shape[1])
            iy = (idx % (self.shape[0] * self.shape[1])) // self.shape[0]
            ix = idx % self.shape[0]
            corners = []
            for k in [0, 1]:
                for j in [0, 1]:
                    for i in [0, 1]:
                        corners.append([
                            self.aabb_min[0] + (ix + i) * dx,
                            self.aabb_min[1] + (iy + j) * dy,
                            self.aabb_min[2] + (iz + k) * dz
                        ])
            points.append(corners)
        return points

    def filter_cell_indices(self, cell_indices, values, level=0.0):
        crossing_indices = []
        for i, idx in enumerate(cell_indices):
            cell_vals = values[i]
            min_val = min(cell_vals)
            max_val = max(cell_vals)
            if (min_val - level) * (max_val - level) <= 0:
                crossing_indices.append(idx)
        return crossing_indices

    def get_dual_quads(self, edges, is_out):
        # The source does not detail the exact topology generation algorithm for dual quads.
        # This stub returns the expected structure types.
        quad_vertices = []
        is_out_flags = []
        dedup_edges = []
        return quad_vertices, is_out_flags, dedup_edges
```

## Subtopics

### SPGrid
A blocked/tiled sparse grid scheme using hardware-friendly layouts [S2, unofficial]. It uses a pyramid of sparsely populated uniform grids to support adaptive, multi-resolution stencil work without explicit tree traversal [S2, unofficial]. It addresses cache locality issues associated with deep tree traversals and pointer chasing by grouping voxels into contiguous memory blocks [S2, unofficial]. Choose this variant when stencil computations on sparse data require high cache efficiency and adaptive multi-resolution support without tree overhead [S2, unofficial]. See SPGrid.

## Operating characteristics
*   **Memory:** Memory usage is proportional to the number of active cells and their corner values, not the full domain size [S1, unofficial].
*   **Time Complexity:** Not given in the sources.
*   **Performance:** By storing data on the device and avoiding pointer chasing, it offers better cache locality than pointer-based trees [S2, unofficial].
*   **Limitations:** The structure relies on explicit cell management (`add_cells`/`remove_cells`), which may require application-level logic to maintain sparsity [S1, unofficial].
*   **Use Cases:** Ideal for large domains with sparse active regions, such as implicit surface rendering or distance field queries [S1, unofficial].
*   **Measured Performance and Scaling:** Not given in the sources.

## Background
The implementation resides in the `isoext` repository [S1, unofficial]. It is designed to support efficient marching tetrahedra and dual mesh generation on the GPU [S1, unofficial]. The concept of blocked/tiled sparse grids, exemplified by SPGrid, was introduced to improve cache performance for stencil computations on sparse data [S2, unofficial].

## Sources
[S1] GuangyanCai/isoext, https://github.com/GuangyanCai/isoext, fetched 2026-10-27 (unofficial)
[S2] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
