# Dual Contouring Configuration

Also called: DualContouringConfig

## Overview
Dual Contouring Configuration applies volume and algorithm settings to a compute shader when a configuration change is detected [S1, unofficial]. It propagates voxel grid dimensions, spacing, and sharp feature detection thresholds to the surface extraction kernels [S1, unofficial].

## How it works
**Inputs:**
- `VoxelVolumeConfig`: Contains voxel grid dimensions and physical spacing [S1, unofficial].
- `DualContouringConfig`: Contains algorithmic parameters for sharp feature handling and optimization [S1, unofficial].

**Outputs:**
- Compute shader global variables:
  - `NumberOfVoxels` (`uint3`): The dimensions of the voxel grid [S1, unofficial].
  - `VoxelSpacing` (`float`): The physical size of a single voxel [S1, unofficial].
  - `CosOfHalfSharpFeatureAngle` (`float`): Precomputed cosine for sharp feature angle detection [S1, unofficial].
  - `SchmitzParticleIterations` (`int`): Iteration count for Schmitz particle optimization [S1, unofficial].
  - `SchmitzParticleStepSize` (`float`): Step size for Schmitz particle optimization [S1, unofficial].

**Data Structures:**
The configuration objects contain the following fields [S1, unofficial]:
- `VoxelVolumeConfig`: `NumberOfVoxels` (`uint3`), `VoxelSpacing` (`float`).
- `DualContouringConfig`: `SharpFeatureAngle` (`float`), `SchmitzParticleIterations` (`int`), `SchmitzParticleStepSize` (`float`).

**Steps:**
1. **Trigger:** The configuration update is triggered on a configuration change event (`OnDirtied`) [S1, unofficial].
2. **Voxel Configuration:** Read `NumberOfVoxels` and `VoxelSpacing` from `VoxelVolumeConfig` and assign them to the compute shader globals [S1, unofficial].
3. **Sharp Feature Angle:** Read `SharpFeatureAngle` from `DualContouringConfig` [S1, unofficial].
4. **Cosine Precomputation:** Calculate `CosOfHalfSharpFeatureAngle` using the formula:
   $$ \text{CosOfHalfSharpFeatureAngle} = \cos\left(\text{radians}\left(0.5 \times \text{SharpFeatureAngle}\right)\right) $$
   Assign the result to the compute shader global `CosOfHalfSharpFeatureAngle` [S1, unofficial].
5. **Schmitz Parameters:** Read `SchmitzParticleIterations` and `SchmitzParticleStepSize` from `DualContouringConfig` and assign them to the corresponding compute shader globals [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def apply_dual_contouring_config(voxel_config, dual_contouring_config, shader_globals):
    # Step 2: Apply Voxel Volume Config
    shader_globals.NumberOfVoxels = voxel_config.NumberOfVoxels
    shader_globals.VoxelSpacing = voxel_config.VoxelSpacing

    # Step 3 & 4: Apply Sharp Feature Angle
    sharp_feature_angle = dual_contouring_config.SharpFeatureAngle
    cos_of_half_angle = math.cos(math.radians(0.5 * sharp_feature_angle))
    shader_globals.CosOfHalfSharpFeatureAngle = cos_of_half_angle

    # Step 5: Apply Schmitz Particle Parameters
    shader_globals.SchmitzParticleIterations = dual_contouring_config.SchmitzParticleIterations
    shader_globals.SchmitzParticleStepSize = dual_contouring_config.SchmitzParticleStepSize
```

**Parameters:**
- `SharpFeatureAngle`: Float defining the angle threshold for sharp features [S1, unofficial].
- `SchmitzParticleIterations`: Integer controlling the number of iterations for Schmitz particle optimization [S1, unofficial].
- `SchmitzParticleStepSize`: Float controlling the step size for Schmitz particle optimization [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Dynamic CSG Data Structure Management](23573-dynamic-csg-data-structure-management.md)
A data structure management scheme for maintaining a mesh generated from a multi-resolution octree during Constructive Solid Geometry (CSG) operations, involving dynamic addition and removal of vertices and polygons. It enables efficient incremental updates to the dual contouring output by keeping the vertex and topology arrays consistent without full regeneration, distinguishing it from static meshing approaches that require rebuilding the entire structure after geometric modifications.

## Operating characteristics
Not given in the sources.

## Background
This method is part of the dual contouring pipeline implemented in the `Voxels` project by Tantenfisch [S1, unofficial]. It is designed to work with GPU compute shaders for efficient surface extraction from voxel data [S1, unofficial].

## Sources
[S1] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
