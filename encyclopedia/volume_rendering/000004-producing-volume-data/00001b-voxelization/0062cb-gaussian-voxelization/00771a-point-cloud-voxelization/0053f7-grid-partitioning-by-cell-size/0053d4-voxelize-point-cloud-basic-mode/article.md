# Voxelize Point Cloud (Basic Mode)
Also called: Basic partitioning mode

## Overview
Voxelize Point Cloud (Basic Mode) generates a regular 3D grid of cubic cells from a point cloud by calculating grid spacing based on a user-requested number of cells per axis and the cloud's bounding box extent, then applying a fixed padding to the extent before finalizing dimensions [S1, unofficial]. It differs from [Voxelize Point Cloud (Advanced Mode)](15082-voxelize-point-cloud-advanced-mode.md) by using a fixed padding strategy and from [Voxelize Point Cloud (Existing Partition Grid Mode)](15084-voxelize-point-cloud-existing-partition-grid-mode.md) by not validating for zero spacing, which can lead to division-by-zero errors [S1, unofficial].

## How it works
**Inputs:**
- Point cloud positions (array of 3D coordinates) [G].
- User-requested number of cells per axis, $N$ (integer) [S1, unofficial].
- Bounding box of the point cloud, defined by minimum $(b_{min})$ and maximum $(b_{max})$ coordinates [G].

**Outputs:**
- An image geometry (grid) with calculated origin, spacing, and dimensions [S1, unofficial].
- A voxelized representation of the point cloud (indices or occupancy) [G].

**Data Structures:**
- Builds on [Grid Partitioning by Cell Size](15111-grid-partitioning-by-cell-size.md), which defines the grid via Origin $(o_x, o_y, o_z)$, uniform Spacing $s$, and Dimensions $(D_x, D_y, D_z)$ [G].
- For a point $p = (p_x, p_y, p_z)$, the voxel indices $(v_x, v_y, v_z)$ are computed as:
  $$ v_i = \lfloor (p_i - o_i) / s \rfloor $$
  applied independently for each axis $i \in \{x, y, z\}$ [G]. Indices are clamped to the valid range $[0, D_i - 1]$ [G].

**Steps:**
1.  **Preflight Calculation:**
    - Calculate the bounding box extent $E = b_{max} - b_{min}$ [G].
    - Calculate initial spacing $s = E / N$ [S1, unofficial].
    - Create a preflight geometry with dimensions $N \times N \times N$ and spacing $s$ [S1, unofficial].
2.  **Execution (Dimension Recalculation):**
    - Apply a padding factor of 0.1% to the extent; the source specifies a multiplier of 1.002 in the dimension formula [S1, unofficial].
    - Recalculate dimensions:
      $$ D_i = \lceil 1.002 \times E_i / s \rceil $$
    - The spacing $s$ remains unchanged from the preflight step [S1, unofficial].
    - The origin is typically set to $b_{min}$ or adjusted to accommodate the padded extent [G].
3.  **Voxelization:**
    - For each point $p$, compute voxel indices using the formula above [G].
    - Assign points to voxels [G].

**Parameters:**
- $N$: User-requested cells per axis. Typical values not specified, but $N < 500$ exhibits specific behavior [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Dimension Mismatch for Small N:** If $N < 500$, the executed dimensions are $N+1$, not $N$. For example, $N=10$ results in $11 \times 11 \times 11$, and $N=2$ results in $4 \times 4 \times 4$ [S1, unofficial].
- **Zero Extent and Divide-by-Zero:** If the bounding box has zero extent on an axis (e.g., a planar cloud at $z=100$) and the padding (specified as $1e-6$ in one context, but 0.1% in another) is smaller than half a float32 ULP (~7.6e-6), the padded extent becomes 0. This results in spacing 0, causing a divide-by-zero in dimension calculation ($\lceil distance/0 \rceil = \infty$), leading to undefined behavior, `bad_alloc`, or incorrect grids [S1, unofficial].
- **Preflight/Output Disagreement:** Preflight dimensions and origin do not agree with the output dimensions, causing downstream filters to receive incorrect geometry information during preflight [S1, unofficial].
- **Zero Spacing Validation:** Unlike the 'Existing Image Geometry' path, Basic mode allows zero spacing if not fixed, leading to division by zero [S1, unofficial].

## Subtopics

### Adaptive Axis-Aligned Grid Generation
Generates a grid aligned to the shortest axis of a point cloud, with padding $\epsilon$ [S2, unofficial]. It computes the bounding box from min/max of points, identifies the shortest axis, and uses `linspace` for the shortest axis with $\epsilon$ padding, while using `arange` for the other two axes with spacing derived from the shortest axis length [S2, unofficial]. It returns a dictionary with keys: 'grid_points' (tensor [N, 3]), 'shortest_axis_length' (float), 'xyz' (list of 1D arrays), and 'shortest_axis_index' (int) [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of points for voxel assignment, plus constant time for grid setup [G].
- **Memory Complexity:** Proportional to the number of voxels $D_x \times D_y \times D_z$ for the grid structure [G].
- **Strengths:** Simple to implement; user-controlled resolution via $N$ [G].
- **Limitations:** Prone to errors with small $N$ (dimension mismatch) and degenerate inputs (zero extent). Preflight geometry is inconsistent with output geometry [S1, unofficial].
- **When to use:** When a fixed number of cells is desired and the point cloud is well-formed (non-zero extent on all axes) [G].
- **When not to use:** For planar or degenerate point clouds, or when strict preflight/output consistency is required [G].

## Background
This method is part of the `VoxelizePointCloud` filter in the simplnx library [S1, unofficial]. It is designed to handle basic voxelization tasks with a focus on user-defined resolution [S1, unofficial]. The implementation details, including the padding and dimension recalculation, are specific to this library's approach to image geometry management [S1, unofficial].

## Sources
[S1] FILT: Voxelize Point Cloud, https://github.com/BlueQuartzSoftware/simplnx/pull/1724, fetched 2026-10-27 (unofficial)
[S2] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
