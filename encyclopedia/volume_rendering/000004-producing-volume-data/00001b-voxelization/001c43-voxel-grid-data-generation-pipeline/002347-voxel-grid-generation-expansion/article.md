# Voxel Grid Generation & Expansion


## Overview
This method generates a 3D occupancy grid representing a volumetric smoke cloud by expanding a spherical radius from a central origin point over time [S1, unofficial]. It solves the problem of creating simple, analytically defined volumetric smoke without relying on particle systems or billboard geometry, instead driving a two-stage GPU ray march with an occupancy buffer [S1, unofficial].

## How it works
**Inputs:**
- `boundsExtent`: `Vector3` defining the half-size of the volume bounds (Default: `(3, 3, 3)`).
- `voxelSize`: `float` defining the grid resolution/voxel edge length (Default: `0.5`).
- `smokeRadius`: `float` defining the maximum expansion radius (Default: `4`).
- `smokeExpansionTime`: `float` defining the time required to reach `smokeRadius` (Not given in the sources).
- `smokeOrigin`: `Vector3` defining the center point of volume expansion (Not given in the sources).
- `smokeTimer`: `float` current elapsed time since expansion start (Not given in the sources).
- `easingCurve`: A function or curve object that maps a normalized time value `[0, 1]` to a scalar expansion factor (Not given in the sources).

**Outputs:**
- A 1D array of integers (`int`) representing the occupancy grid, uploaded to a GPU `StructuredBuffer<int>` [S1, unofficial].

**Data Structures:**
- **Occupancy Buffer**: A linear array of `int` (4 bytes each) [S1, unofficial]. Size is `totalVoxels`.
- **Indexing**: Linear index `i` for voxel at `(x, y, z)` is calculated as:
  $$ i = x + y \cdot \text{voxelsX} + z \cdot \text{voxelsX} \cdot \text{voxelsY} $$

**Steps:**
1. **Calculate Grid Dimensions**:
   Compute the number of voxels along each axis based on the bounds and voxel size [S1, unofficial]:
   $$ \text{voxelsX} = \lceil \frac{\text{boundsExtent}.x}{\text{voxelSize}} \rceil $$
   $$ \text{voxelsY} = \lceil \frac{\text{boundsExtent}.y}{\text{voxelSize}} \rceil $$
   $$ \text{voxelsZ} = \lceil \frac{\text{boundsExtent}.z}{\text{voxelSize}} \rceil $$
   $$ \text{totalVoxels} = \text{voxelsX} \cdot \text{voxelsY} \cdot \text{voxelsZ} $$

2. **Initialize Buffer**:
   Create a buffer of size `totalVoxels` filled with `0` [S1, unofficial].

3. **Clear Buffer (Periodic)**:
   On every update cycle (specified as every 30 frames in the source), reset all values in the buffer to `0` [S1, unofficial].

4. **Iterate and Evaluate**:
   Iterate through all voxel coordinates $x \in [0, \text{voxelsX})$, $y \in [0, \text{voxelsY})$, $z \in [0, \text{voxelsZ})$ [S1, unofficial].
   a. **Compute Voxel World Position**:
      The source defines the voxel position relative to the bounds extent [S1, unofficial]:
      $$ \text{voxelPos} = \text{float3}(x \cdot \text{voxelSize}, y \cdot \text{voxelSize}, z \cdot \text{voxelSize}) - \text{float3}(\text{boundsExtent}.x, 0, \text{boundsExtent}.z) $$
   b. **Compute Distance to Origin**:
      $$ \text{distance} = \text{length}(\text{voxelPos} - \text{smokeOrigin}) $$
   c. **Compute Current Radius**:
      Calculate the normalized expansion progress using inverse linear interpolation:
      $$ \text{normalValue} = \frac{\text{smokeTimer} - 0}{\text{smokeExpansionTime} - 0} $$
      $$ \text{currentSmokeRadius} = \text{easingCurve.Evaluate}(\text{normalValue}) \cdot \text{smokeRadius} $$
   d. **Set Occupancy**:
      If $\text{distance} \le \text{currentSmokeRadius}$, set the buffer value at index $i$ to `1` [S1, unofficial]. Otherwise, it remains `0` (from the clear step) [S1, unofficial].

5. **Upload to GPU**:
   Transfer the populated integer array to the GPU buffer (`smokeBuffer.SetData(smokeData)`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_smoke_voxels(bounds_extent, voxel_size, smoke_radius, smoke_expansion_time, smoke_origin, smoke_timer):
    # 1. Calculate dimensions
    voxels_x = math.ceil(bounds_extent[0] / voxel_size)
    voxels_y = math.ceil(bounds_extent[1] / voxel_size)
    voxels_z = math.ceil(bounds_extent[2] / voxel_size)
    total_voxels = voxels_x * voxels_y * voxels_z
    
    # 2. Initialize buffer
    smoke_data = [0] * total_voxels
    
    # 3. Calculate current radius
    # inlerp(0, smokeExpansionTime, smokeTimer) is standard inverse linear interpolation [G]
    normal_value = smoke_timer / smoke_expansion_time if smoke_expansion_time > 0 else 0.0
    # easing_curve.evaluate(t) is source-specific; assumed to return a scalar expansion factor [G]
    current_smoke_radius = 1.0 * smoke_radius  # Placeholder for easing_curve.evaluate(normal_value) * smoke_radius
    
    # 4. Iterate and fill
    for x in range(voxels_x):
        for y in range(voxels_y):
            for z in range(voxels_z):
                # Compute voxel world position (matches source offset: boundsExtent.x, 0, boundsExtent.z)
                voxel_pos_x = x * voxel_size - bounds_extent[0]
                voxel_pos_y = y * voxel_size
                voxel_pos_z = z * voxel_size - bounds_extent[2]
                
                # Compute distance to smoke origin
                dx = voxel_pos_x - smoke_origin[0]
                dy = voxel_pos_y - smoke_origin[1]
                dz = voxel_pos_z - smoke_origin[2]
                distance = math.sqrt(dx*dx + dy*dy + dz*dz)
                
                # Set occupancy
                if distance <= current_smoke_radius:
                    index = x + y * voxels_x + z * voxels_x * voxels_y
                    smoke_data[index] = 1
                    
    # 5. Upload to GPU (smokeBuffer.SetData(smoke_data)) [S1, unofficial]
    return smoke_data
```

**Edge Cases and Pitfalls:**
- **Stutter**: The buffer update runs on the CPU every 30 frames, which can cause potential stutter or delay in volume expansion responsiveness [S1, unofficial].
- **Coordinate Alignment**: The offset formula `float3(boundsExtent.x, 0, boundsExtent.z)` is specific and aligns the voxel grid relative to the bounds extent [S1, unofficial].
- **Blocky Edges**: Rendering is done to a reduced-resolution target without an upsampling filter, resulting in blocky edges under motion [S1, unofficial].
- **Sphere Falloff**: The density function is a simple sphere falloff, rendering a "smoke ball" rather than organic smoke; it lacks advection by a velocity field [S1, unofficial].

## Subtopics

### [Point Wisp Voxelization](10591-point-wisp-voxelization.md)
Point Wisp Voxelization is a procedural method for generating volumetric smoke data by distributing points around a guide particle using fractal noise and baking them into a voxel grid. It solves the problem of creating detailed, organic-looking smoke volumes from sparse particle data, distinguishing itself from standard point-splatting by using correlated random walks and radial displacement to form cohesive wisps rather than isolated blobs.

### [Virtual Smoke](17061-virtual-smoke.md)
Virtual Smoke is an interactive 3D flow visualization technique that simulates the injection of colored smoke from a user-selected seed point into a fixed vector field, where the smoke color is mapped to a local scalar value. It solves the problem of simultaneously visualizing flow direction (via vector fields) and scalar properties (e.g., temperature, concentration) in large 3D datasets. Unlike Voxel Grid Generation & Expansion, which uses a priority queue based on a "degree of interest," Virtual Smoke uses an event queue ordered by propagation time derived from velocity vectors to grow a control volume.

### [Voxel CFDG Expansion](19345-voxel-cfdg-expansion.md)
Voxel CFDG Expansion generates a 3D voxel structure using a Context-Free Grammar (CFDG) style recursive branching algorithm with probability-based face selection.

### [3D-to-4D Voxel Expansion Algorithm](19990-3d-to-4d-voxel-expansion-algorithm.md)
The 3D-to-4D Voxel Expansion Algorithm converts a static 3D occupancy grid into a 4D object-centric representation by clustering voxels based on geometry, color, and dynamics. It solves the problem of separating mixed volumetric data into distinct object slots, assuming voxels belonging to the same object share similar motion and appearance features. Unlike [Point Wisp Voxelization](10591-point-wisp-voxelization.md) which relies on point cloud structures, or [Virtual Smoke](17061-virtual-smoke.md) which models fluid dynamics explicitly, this method uses a graph-based connected components approach on pre-filtered voxel features to achieve unsupervised object-centric decomposition.

### Block-Palette Map Generation
Block-Palette Map Generation is a tool to generate a static physical walk-through grid of all registered voxels, exporting a block-palette matrix [S2, unofficial]. It is implemented by running `python map_maker.py`, which exports the block-palette matrix to `map/maps/default_map.npz` [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1, S2, unofficial].
- **Memory Complexity**: Not given in the sources [S1, S2, unofficial].
- **Performance**: The method relies on CPU iteration for grid generation, which is updated every 30 frames. This periodic update can cause stutter [S1, unofficial]. The rendering phase is GPU-accelerated via ray marching through the occupancy buffer [S1, unofficial].
- **Strengths**: Simple to implement; no particle system overhead; GPU-friendly data structure for ray marching.
- **Limitations**: Produces a simple spherical "smoke ball" rather than organic smoke; CPU-bound update loop causes latency/stutter; blocky rendering artifacts due to lack of upsampling filtering [S1, unofficial].
- **When to use**: Not given in the sources [S1, S2, unofficial].
- **When not to use**: Not given in the sources [S1, S2, unofficial].

## Background
This method originates from a 2024 Unity-based project by Schokolasbotter, which implements volumetric smoke rendered entirely on the GPU using a voxel grid to drive a two-stage ray march, with animated Worley noise breaking up the silhouette [S1, unofficial]. It is part of a pipeline that includes a compute shader for noise generation and a ray tracing shader for accumulation [S1, unofficial].

## Sources
[S1] Schokolasbotter/volumetric-smoke-raymarching, https://github.com/Schokolasbotter/volumetric-smoke-raymarching, fetched 2026-10-28 (unofficial)
[S2] herbal1st/pyvorengi-sdk-demo, https://github.com/herbal1st/pyvorengi-sdk-demo, fetched 2026-10-27 (unofficial)
