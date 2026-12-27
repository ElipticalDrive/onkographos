# Voxel Grid Bounding Box Calculation

Also called: BOUNDINGBOX, Bounding Box Calculation, Min-Max Voxel Extent, Spatial Extent Computation

## Overview
Computes the minimum and maximum voxel coordinates occupied by a set of input voxels to determine the spatial extent of the dataset [S3, unofficial]. Returns inclusive index bounds `[[xmin, ymin, zmin], [xmax, ymax, zmax]]` where indices are absolute and may be negative [S4, unofficial].

## How it works
**Inputs and Outputs**
- Input: `voxels`, a slice or array of 3D integer voxel coordinates (`IVec3`) [S3, unofficial]. For real-world bounds, inputs are `RBBox` (minimum and maximum points in $\mathbb{R}^3$) and `vSize` (voxel dimensions) [S1].
- Output: A tuple `(min, max)` where `min` and `max` are `IVec3` structures representing the inclusive lower and upper bounds of the voxel set [S3, unofficial].

**Data Structures**
- `IVec3`: A 3-component integer vector with fields `x`, `y`, `z` [S3, unofficial].
- `IVec3::MAX` and `IVec3::MIN`: The maximum and minimum representable integer values for each component, used as initial bounds [G].
- `IVec3::ZERO`: The zero vector `(0, 0, 0)` [S3, unofficial].

**Algorithm Steps**
1. Validate the input voxel array. If empty, return `(IVec3::ZERO, IVec3::ZERO)` [S3, unofficial].
2. Initialize `min` to `IVec3::MAX` and `max` to `IVec3::MIN` [S3, unofficial].
3. Iterate through each voxel `v` in `voxels`: update `min = min.min(v)` and `max = max.max(v)` component-wise [S3, unofficial].
4. Return the tuple `(min, max)` [S3, unofficial].
5. For real-to-voxel conversion: compute `ZMinP = MinBoundRP_to_ZP(RBBox.Min, vSize)` and `ZMaxP = MaxBoundRP_to_ZP(RBBox.Max, vSize)` [S1].

**Formulas**
- Minimum bound (ceiling): $ZP_x = u \cdot \lceil x/u \rceil$, $ZP_y = v \cdot \lceil y/v \rceil$, $ZP_z = w \cdot \lceil z/w \rceil$ [S1].
- Maximum bound (floor): $ZP_x = u \cdot \lfloor x/u \rfloor$, $ZP_y = v \cdot \lfloor y/v \rfloor$, $ZP_z = w \cdot \lfloor z/w \rfloor$ [S1].
- Where $(x,y,z)$ is the real-world coordinate, and $(u,v,w)$ is the voxel size [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_min_max(voxels):
    if not voxels:
        return ((0, 0, 0), (0, 0, 0))
    min_coord = (float('inf'), float('inf'), float('inf'))
    max_coord = (float('-inf'), float('-inf'), float('-inf'))
    for x, y, z in voxels:
        min_coord = (min(min_coord[0], x), min(min_coord[1], y), min(min_coord[2], z))
        max_coord = (max(max_coord[0], x), max(max_coord[1], y), max(max_coord[2], z))
    return (min_coord, max_coord)
```

**Parameters**
- `voxels`: The set of voxel coordinates [S3, unofficial].
- `vSize`: Voxel dimensions $(u,v,w)$ [S1].

**Edge Cases and Pitfalls**
- Empty input returns `(0,0,0)` for both bounds, which may cause downstream bounds calculations to produce a size of 1 instead of 0 if not handled separately [S3, unofficial]. Some implementations raise a `ValueError` for empty inputs instead [S4, unofficial].
- Indices are absolute and may be negative, reflecting the coordinate system of the voxel grid [S4, unofficial].

## Subtopics

### Light Space Bounding Box Calculation
Computes the axis-aligned bounding box of a voxel grid in a directional light's view space by transforming the grid's 8 corner vertices and clamping to the light's frustum [S5, unofficial]. Initialize `min` to `(FLT_MAX, FLT_MAX, FLT_MAX)` and `max` to `(FLT_MIN, FLT_MIN, FLT_MIN)` [S5, unofficial]. Construct the voxel grid center as a `vec4` $(m\_Center.x, m\_Center.y, m\_Center.z, 0.0f)$ [S5, unofficial]. Generate 8 corner vectors by adding/subtracting $m\_Extent.x/y/z$ to the center [S5, unofficial]. For each corner, transform it by the light's view matrix (`light.m_LightMtx`) and update `min`/`max` components by comparing transformed coordinates [S5, unofficial]. Input: `DirLight` struct containing `m_LightMtx`, voxel grid defined by `m_Center` and `m_Extent` [S5, unofficial]. Output: `min` and `max` `vec3` references updated in place [S5, unofficial].

## Operating characteristics
- Time complexity: $O(N)$, where $N$ is the number of voxels [G].
- Memory complexity: $O(1)$ auxiliary space [G].
- Strengths: Extremely fast and memory-efficient for sparse data; does not require densifying the voxel grid into a dense array [S4, unofficial].
- Limitations: Result is sensitive to empty inputs, requiring explicit handling; bounds are in voxel indices rather than world units, so it does not directly account for voxel spacing [S4, unofficial].

## Background
Used in `sparsecubes.measure.bounding_box` to compute index bounds for voxel sets [S4, unofficial]. Integrated into `svo-rs` for spatial extent calculation [S3, unofficial]. Originates from voxelization algorithms for geospatial applications [S1].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
[S3] mkmarek/svo-rs, https://github.com/mkmarek/svo-rs, fetched 2026-10-26 (unofficial)
[S4] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
[S5] MangoSister/HarshLight, https://github.com/MangoSister/HarshLight, fetched 2026-10-26 (unofficial)
