# Grid Partitioning by Cell Size


## Overview
Grid Partitioning by Cell Size divides 3D space into a regular, axis-aligned grid of cubic cells defined by a uniform spacing parameter, mapping input points to voxel indices via floor-based arithmetic [G]. It differs from adaptive methods (like [Octree Construction for Point Clouds](1070-octree-construction-for-point-clouds.md)) by using a fixed resolution regardless of local density, and from [Hard Voxelization](5345-hard-voxelization.md) by strictly enforcing cubic cell geometry and uniform spacing across all axes [G].

## Shared principles
The method relies on a regular 3D grid defined by three parameters [G]:
1. **Origin** $(o_x, o_y, o_z)$: The 3D coordinates of the grid's starting corner [G].
2. **Spacing** $s$: A scalar value representing the uniform edge length of each cubic cell ($s_x = s_y = s_z = s$) [G].
3. **Dimensions** $(D_x, D_y, D_z)$: The number of cells along each axis, determined by the spatial extent of the data and the spacing [G].

For any point $p = (p_x, p_y, p_z)$, the voxel indices $(v_x, v_y, v_z)$ are computed as:
$$ v_i = \lfloor (p_i - o_i) / s \rfloor $$
for each axis $i \in \{x, y, z\}$ [G]. The resulting indices are clamped to the valid range $[0, D_i - 1]$ to handle points outside the grid bounds [G].

## Subtopics

### [Voxelize Point Cloud (Basic Mode)](15079-voxelize-point-cloud-basic-mode.md)
Generates a regular 3D grid by calculating grid spacing based on a user-requested number of cells per axis ($N$) and the cloud's bounding box extent, then applying a fixed padding (multiplier 1.002) to the extent before finalizing dimensions. It differs from [Advanced Mode](15082-voxelize-point-cloud-advanced-mode.md) by using a fixed padding strategy and from [Existing Partition Grid Mode](15084-voxelize-point-cloud-existing-partition-grid-mode.md) by not validating for zero spacing, which can lead to division-by-zero errors. Choose this when a target cell count is preferred over a target cell size.

### [Voxelize Point Cloud (Advanced Mode)](15082-voxelize-point-cloud-advanced-mode.md)
Partitions 3D space into a regular grid of cubic cells based on a user-defined cell length parameter. Unlike [Existing Partition Grid Mode](15084-voxelize-point-cloud-existing-partition-grid-mode.md) which rejects zero spacing with error -45983, this mode allows zero spacing, resulting in a silent failure where all points are skipped and the output mask is all zeros. Choose this when a specific physical cell size is required.

### [Voxelize Point Cloud (Existing Partition Grid Mode)](15084-voxelize-point-cloud-existing-partition-grid-mode.md)
Voxelizes a point cloud by mapping points into a pre-existing, user-defined regular grid geometry rather than computing grid parameters from the point cloud's bounding box. It differs from [Basic Mode](15079-voxelize-point-cloud-basic-mode.md) and [Advanced Mode](15082-voxelize-point-cloud-advanced-mode.md) by rejecting automatic grid generation, instead relying on an external grid specification [G]. It builds on the shared principles of [Grid Partitioning by Cell Size](15111-grid-partitioning-by-cell-size.md) [G]. Choose this when integrating with existing grid-based pipelines or when the grid geometry is determined by downstream constraints.

### [Smart Seed Preparation](21428-smart-seed-preparation.md)
Generates a classification texture ($T_{EXp}$) that identifies valid starting points (seeds) for a subsequent line-search vector field integration. It solves the problem of determining which surface fragments of a mesh $M$ should initiate stroke generation by classifying them into Core, Halo, or Contact regions based on their distance from the center of a grid cell. It sets itself apart from sibling methods by explicitly encoding a "permeability" factor to prevent strokes from different regions from merging, and by adapting the seed radius based on the local surface normal relative to the viewer. Choose this for vector field integration or stroke-based rendering where seed quality affects coherence.

### Partition Geometry Validation
#### pitfall
- [S1, unofficial] `DataCheckNumberOfPartitions` takes `int32` values but casts them to `usize` before checking against `<= 0`. A negative value like -1 becomes $2^{64}-1$, passes validation, and requests a very large geometry.
- [S1, unofficial] `DataCheckCellLength` only rejects negative values, allowing zero cell length.
- [S1, unofficial] `DataCheckBoundingBoxCoords` only rejects `min > max`, allowing `min == max`.

### Optimal Grid Resolution
#### parameter
- [S2, unofficial] Cell edge length should be about the average size of the objects (e.g., measured by their BBox).
- [S2, unofficial] Cells should be cuboid-like.
#### pitfall
- [S2, unofficial] Too many cells cause slow traversal, heavy memory usage, and bad cache utilization.
- [S2, unofficial] Too few cells cause too many objects per cell.

## Background
The concept of partitioning space into regular grids for acceleration or voxelization is a foundational technique in computer graphics and computational geometry [G]. The trade-offs between grid resolution, memory usage, and traversal efficiency are well-documented in standard computer graphics literature [S2, unofficial]. Validation pitfalls regarding zero spacing and dimension calculations are observed in specific implementations [S1, unofficial].

## Sources
[S1] FILT: Voxelize Point Cloud, https://github.com/BlueQuartzSoftware/simplnx/pull/1724, fetched 2026-10-27 (unofficial)
[S2] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
