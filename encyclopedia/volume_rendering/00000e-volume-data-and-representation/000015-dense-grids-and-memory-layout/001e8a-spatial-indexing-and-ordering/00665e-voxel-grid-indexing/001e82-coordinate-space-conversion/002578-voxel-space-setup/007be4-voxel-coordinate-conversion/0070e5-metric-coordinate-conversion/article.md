# Metric Coordinate Conversion

Also called: World Metric Coordinate Construction

## Overview
Metric Coordinate Conversion transforms a point in DICOM LPS (Left-Posterior-Superior) world coordinates, measured in millimeters, into voxel indices within a dense volume grid [S1, unofficial]. It solves the problem of mapping continuous physical space to discrete grid cells for sampling or ray-casting [S1, unofficial]. It is distinguished from [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md) by its use of a fixed linear transformation based on DICOM headers, and from [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md) by operating on the full 3D volume rather than specific planar slices [S1, unofficial].

## How it works
The method computes voxel indices by applying an inverse direction matrix to the displacement vector from the volume origin, then dividing by voxel spacing [S1, unofficial]. It further decomposes the result into whole-meter and fractional components for chunk-based addressing [S2, unofficial].

**Inputs:**
- `world`: A 3D point in LPS world coordinates (millimeters).
- `origin_lps`: The world coordinate of the voxel at index $(0,0,0)$ [S1, unofficial].
- `direction_lps`: A $3 \times 3$ matrix where columns are the unit vectors for the x, y, and z axes in LPS world space [S1, unofficial].
- `spacing_xyz_mm`: A 3D vector containing the voxel dimensions (spacing) in millimeters along the x, y, and z axes [S1, unofficial].

**Outputs:**
- `voxel_indices`: The integer voxel coordinates $(i, j, k)$ [S1, unofficial].
- `metric_coord`: A `WorldMetricCoordinate` struct containing `wholeMeters` and `fractionalMeter` for chunk-level addressing [S2, unofficial].

**Data Structures:**
1. **WorldTransform**:
   - `origin`: `Vec3` (3 floats).
   - `inverseDirection`: `Mat3` (9 floats, row-major order). This is the inverse of `direction_lps` [S1, unofficial].
   - `spacing`: `Vec3` (3 floats) [S1, unofficial].
2. **WorldMetricCoordinate**:
   - `wholeMeters`: `int64_t` [S2, unofficial].
   - `fractionalMeter`: `float` [S2, unofficial].

**Steps:**
1. **Calculate Displacement**: Compute the vector from the volume origin to the world point:
   $$
   \begin{aligned}
   dx &= world.x - origin[0] \\
   dy &= world.y - origin[1] \\
   dz &= world.z - origin[2]
   \end{aligned}
   $$
   [S1, unofficial]

2. **Apply Inverse Direction and Scale**: Transform the displacement into unscaled voxel space using the inverse direction matrix and divide by spacing:
   $$
   \begin{aligned}
   voxel\_x\_unscaled &= \frac{m[0] \cdot dx + m[1] \cdot dy + m[2] \cdot dz}{spacing[0]} \\
   voxel\_y\_unscaled &= \frac{m[3] \cdot dx + m[4] \cdot dy + m[5] \cdot dz}{spacing[1]} \\
   voxel\_z\_unscaled &= \frac{m[6] \cdot dx + m[7] \cdot dy + m[8] \cdot dz}{spacing[2]}
   \end{aligned}
   $$
   where $m$ is the `inverseDirection` matrix [S1, unofficial].

3. **Decompose into Whole Meters and Fractional**: For each axis, decompose the unscaled voxel coordinate into a whole-meter component and a fractional component [S2, unofficial]. Note: The source terminology "whole meters" implies a chunking or grid-level abstraction where the voxel index is scaled or interpreted relative to a meter-based chunk size, or `localPosition` refers to the continuous position in meters before voxel discretization [S2, unofficial]. Let $p$ be the continuous position in meters (derived from `voxel_*_unscaled` scaled by spacing, or directly from world coordinates if spacing is 1mm/voxel and units are consistent) [S2, unofficial]. The source defines:
   $$
   localWholeMeters = \lfloor localPosition \rfloor
   $$
   $$
   fractionalMeter = localPosition - localWholeMeters
   $$
   [S2, unofficial]
   The axis-specific whole meters for the chunk are calculated as:
   $$
   axis.wholeMeters = chunkCoordinate \times CHUNK\_SIZE + localWholeMeters
   $$
   [S2, unofficial]

4. **Assert Fractional Range**: Assert that $0.0 \le fractionalMeter < 1.0$ [S2, unofficial]. This is guaranteed by the floor-based decomposition [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def metric_coordinate_conversion(world, origin, inverse_direction, spacing, chunk_coordinate=0, chunk_size=1):
    """
    Transforms a world point in LPS (mm) to voxel indices and metric coordinates.
    
    Args:
        world: tuple (x, y, z) in mm
        origin: tuple (ox, oy, oz) in mm
        inverse_direction: list of 9 floats (row-major 3x3 matrix)
        spacing: tuple (sx, sy, sz) in mm/voxel
        chunk_coordinate: int, the base coordinate for chunk addressing
        chunk_size: int, size of a chunk in meters
        
    Returns:
        voxel_indices: tuple (ix, iy, iz)
        metric_coord: dict with 'wholeMeters' (tuple) and 'fractionalMeter' (tuple)
    """
    # Step 1: Displacement
    dx = world[0] - origin[0]
    dy = world[1] - origin[1]
    dz = world[2] - origin[2]
    
    # Step 2: Inverse Direction and Scaling
    vx_unscaled = (inverse_direction[0] * dx + inverse_direction[1] * dy + inverse_direction[2] * dz) / spacing[0]
    vy_unscaled = (inverse_direction[3] * dx + inverse_direction[4] * dy + inverse_direction[5] * dz) / spacing[1]
    vz_unscaled = (inverse_direction[6] * dx + inverse_direction[7] * dy + inverse_direction[8] * dz) / spacing[2]
    
    # Step 3: Decompose into Whole Meters and Fractional
    local_positions = [vx_unscaled, vy_unscaled, vz_unscaled]
    whole_meters = []
    fractional_meters = []
    
    for p in local_positions:
        local_whole = math.floor(p)
        frac = p - local_whole
        # Handle fractional rollover if adding offset pushes >= 1.0
        if frac >= 1.0:
            whole_offset = math.floor(frac)
            frac -= whole_offset
            local_whole += whole_offset
        whole_meters.append(chunk_coordinate * chunk_size + local_whole)
        fractional_meters.append(frac)
        
    # Step 4: Assert Fractional Range
    assert all(0.0 <= f < 1.0 for f in fractional_meters)
    
    voxel_indices = tuple(math.floor(p) for p in local_positions)
    metric_coord = {
        'wholeMeters': tuple(whole_meters),
        'fractionalMeter': tuple(fractional_meters)
    }
    
    return voxel_indices, metric_coord
```

**Parameters:**
- `origin_lps`: World coordinate of the $(0,0,0)$ voxel [S1, unofficial].
- `direction_lps`: $3 \times 3$ matrix of axis unit vectors [S1, unofficial].
- `spacing_xyz_mm`: Voxel dimensions in mm [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Fractional Precision Boundary**: The `fractionalMeter` must be strictly less than $1.0$ [S2, unofficial]. This is handled by using `floor` for the integer part [S2, unofficial].
- **Fractional Rollover**: Adding an offset may push `fractionalMeter` $\ge 1.0$ [S2, unofficial]. This is handled by extracting the `wholeMeterOffset` via `floor` and carrying it to `wholeMeters` [S2, unofficial].

## Subtopics

### Origin Rebasing
A technique to shift the world origin by a delta vector [S3, unofficial]. It iterates over all meshes in the scene, skipping those with a parent (as their transforms are relative to the parent, not the world origin), and subtracts the delta vector from their position in place [S3, unofficial]. If a mesh's world matrix is frozen, it is re-frozen to update its internal state [S3, unofficial]. Octree blocks are also updated via the manager's rebase method [S3, unofficial]. Parented meshes must be skipped to avoid double-transform errors [S3, unofficial]. Frozen world matrices require a double-freeze call to properly update their internal state after position changes [S3, unofficial].

### Display Coordinate Icon Rotation
A technique to overcome perceptual difficulties caused by non-equal z/x/y scaling [S4, unofficial]. It rotates the icon in display coordinates before positioning it in the display volume, sacrificing physical accuracy for perceptual accuracy [S4, unofficial]. A pitfall is that objects may appear to climb or descend much faster than they actually do because each meter in z covers a greater view volume distance than a meter in x or y [S4, unofficial]. Additionally, missile trajectory tail markers may not match the displayed missile path orientation, as the path voxels are correct in space but the missile orientation in the view volume is not portrayed correctly in the display volume [S4, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per point, involving a fixed number of arithmetic operations (matrix-vector multiplication and division) [G].
- **Memory Complexity**: $O(1)$ auxiliary space for the transformation struct [G].
- **Strengths**: Direct mapping from DICOM headers; supports arbitrary voxel orientations via the direction matrix; precise fractional decomposition for interpolation [S1, unofficial][S2, unofficial].
- **Limitations**: Assumes linear spacing and rigid transformation; does not handle non-linear distortions or anisotropic scaling beyond the direction matrix [G].
- **When to use**: When working with DICOM volumes where spatial accuracy is required and the volume has a known affine transformation [S1, unofficial].

## Background
The method originates from medical imaging viewers, specifically those handling DICOM LPS coordinates for sinus CT and cone-beam CT studies [S1, unofficial]. It is part of a pipeline that includes Smooth Multiplanar Reconstruction and Interactive 3D Rendering using VTK.js [S1, unofficial]. The specific decomposition into `wholeMeters` and `fractionalMeter` appears in voxel lab implementations for chunk-based density field sampling [S2, unofficial]. The related "Origin Rebasing" technique is found in voxel engine implementations like NOA [S3, unofficial]. The "Display Coordinate Icon Rotation" pitfall is documented in early 3D display device interface research (Omniview) [S4, unofficial].

## Sources
[S1] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
[S2] aaron-eugene/PlaneVoxelLab, https://github.com/aaron-eugene/PlaneVoxelLab, fetched 2026-10-27 (unofficial)
[S3] fenomas/noa, https://github.com/fenomas/noa, fetched 2026-10-26 (unofficial)
[S4] DTIC ADA258995: A User Interface to a True 3-D Display Device, https://archive.org/details/DTIC_ADA258995, fetched 2026-10-26 (unofficial)
