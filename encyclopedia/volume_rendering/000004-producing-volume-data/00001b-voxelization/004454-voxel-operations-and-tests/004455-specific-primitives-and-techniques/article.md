# Specific Primitives and Techniques
## Overview
This family defines specialized geometric primitives and filtering techniques applied during or after the voxelization process to handle specific data characteristics, such as porosity, connectivity constraints for curves, or localized memory optimization [G]. Unlike standard binary voxelization which retains all computed voxels, these methods introduce selective retention (porosity), specific intersection targets (crosshairs), or parametric sampling strategies (line segments) to optimize for performance, connectivity, or memory usage [G].
## Shared principles
## Subtopics

### [Porous Voxelization](4361-porous-voxelization.md)
Porous Voxelization is a technique that generates sponge-like meshes by randomly discarding voxels during the voxelization process based on a spatial hash of their coordinates. It differs from standard binary voxelization, which retains all computed voxels, by selectively removing them to create a porous structure while maintaining spatial distribution properties.

### [Crosshairs Intersection Target Method](4608-crosshairs-intersection-target-method.md)
The Crosshairs Intersection Target Method constructs a mesh object centered at a candidate voxel's origin to serve as an intersection test primitive during the voxelization of 1D curves. This mesh consists of three orthogonal planar faces (quadrilaterals) extending along the X, Y, and Z axes, effectively forming a 3D crosshair. When a 1D curve intersects this mesh, the voxel is included in the output set. The specific geometry ensures that the resulting voxel set is 26-connected.

### [Parametric Line Segment Voxelization](17103-parametric-line-segment-voxelization.md)
The Parametric Method is an algorithm for generating a 3D line segment primitive by computing points along the segment using a parameter $t$, then mapping these points to voxels. It is identified as having the best performance characteristics in terms of speed and potential for parallelization in GPGPU implementation compared to other methods like the seven-neighbor search.

### Local Voxelization
**Definition**: Voxelize a mesh in the region of a cube around a specific point, rather than globally. This is useful to reduce memory cost for small values of pitch as opposed to global voxelization [S1].
**Parameters**: `mesh`: Source geometry, type `trimesh.Trimesh` [S1]. `point`: Point in space to voxelize around, shape `(3,)` float [S1]. `pitch`: Side length of a single voxel cube [S1]. `radius`: Number of voxel cubes to return in each direction [S1]. `fill`: Boolean, default `True`. When `True`, uses `proximity.contains` to fill the resulting voxels [S1].
**Layout**: Returns a `VoxelGrid` instance with resolution $(m, m, m)$ where $m=2 \times \text{radius} + 1$ [S1].
**Code Signature**: `local_voxelize(mesh, point: ArrayLike, pitch: float | int, radius: float | int, fill: bool = True, **kwargs) → VoxelGrid | None` [S1].
**Pitfall**: When `fill=True`, the method uses `proximity.contains` to fill voxels, which may be meaningless for non-watertight meshes [S1].

### Piecewise Boxing for Tubular Structures
**Definition**: A method for hardware volume rendering of tubular colon structures using a series of piecewise boxes with intelligent visibility determination [S2, unofficial]. The darkened segments indicating the connections or boundaries between the boxes in the piecewise boxing sequence are called portals [S2, unofficial].
**Steps**: Approximate the twisted colon structure with a sequence of boxes [S2, unofficial].
**Parameters**: All boxes must be on the 32-voxel boundary of the volume, as required by Cube-4/VolumePro subvolume rendering [S2, unofficial].

## Background
The concept of local voxelization is implemented in the `trimesh` library (version 5.1.1/5.2.0) to optimize memory usage for localized queries [S1]. The piecewise boxing technique for tubular structures was developed for virtual colonoscopy and flight simulation applications, specifically to leverage hardware volume rendering capabilities like Cube-4/VolumePro [S2, unofficial].
## Sources
[S1] trimesh.voxel.creation - trimesh 5.1.1 documentation, https://trimesh.org/trimesh.voxel.creation.html, fetched 2026-10-26
[S2] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
