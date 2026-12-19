# Porous Voxelization

Also called: Random Voxel Dropping

## Overview
Porous Voxelization is a voxelization technique that generates porous or sponge-like meshes by randomly discarding voxels during the voxelization process based on a spatial hash of their coordinates [S1, unofficial]. It differs from standard binary voxelization, which retains all computed voxels, by selectively removing them to create a porous structure while maintaining spatial distribution properties [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A mesh to be voxelized, a base voxelization resolution, and an optional porosity parameter `p` of type `Option<f64>` [S1, unofficial].
- **Output**: A set of voxels representing the mesh, with a subset removed based on the porosity threshold [S1, unofficial].

**Data Structures**
- **Voxel Coordinates**: Integer triplets $(x, y, z)$ representing the voxel grid position [G].
- **Porosity Parameter**: `Option<f64>`, where `Some(p)` indicates the threshold for retention, and `None` indicates no dropping [S1, unofficial]. Valid values for $p$ are in the range $[0.0, 1.0]$ [S1, unofficial].

**Algorithm Steps**
1. Perform standard surface or solid voxelization to generate a candidate set of voxels [G].
2. For each candidate voxel with coordinates $(x, y, z)$:
   a. Compute a scalar `dot` from the coordinates $(x, y, z)$ [G].
   b. Compute the hash value using the fractional sine-based spatial hash:
      $$ h = | \text{fract}( \sin(\text{dot}) \times 43758.5453 ) | $$
      where $\text{fract}(x)$ extracts the fractional part of $x$ [G].
   c. If the porosity parameter is `Some(p)`:
      i. Check if $h \ge p$.
      ii. If true, keep the voxel.
      iii. If false, discard the voxel [S1, unofficial].
   d. If the porosity parameter is `None`, keep the voxel [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def porous_voxelization_step(candidate_voxels, porosity):
    """
    Apply porous voxelization filtering to a list of candidate voxels.
    
    Args:
        candidate_voxels: List of (x, y, z) integer triplets from base voxelization.
        porosity: Optional float in [0.0, 1.0]. If provided, voxels are kept 
                  only if their spatial hash >= porosity.
    
    Returns:
        A list of voxel coordinates (x, y, z) that are kept.
    """
    kept_voxels = []
    
    for x, y, z in candidate_voxels:
        # Step 2a: Compute dot product from coordinates [G]
        dot = x + y + z
        
        # Step 2b: Compute hash
        sin_val = math.sin(dot)
        scaled = sin_val * 43758.5453
        fract_part = scaled - math.floor(scaled)
        h = abs(fract_part)
        
        # Step 2c: Apply porosity filter
        final_keep = True  # Result of base voxelization checks [G]
        
        if porosity is not None:
            if h >= porosity:
                final_keep = True
            else:
                final_keep = False
        
        if final_keep:
            kept_voxels.append((x, y, z))
            
    return kept_voxels
```

**Parameters**
- `porosity`: `Option<f64>`. Threshold for voxel retention. If `Some(p)`, voxels are kept only if their hash value is $\ge p$. Valid values are in the range $[0.0, 1.0]$ [S1, unofficial].

**Edge Cases and Pitfalls**
- **Invalid Porosity Values**: The library API (`MeshProcessor::voxelize`) does not validate porosity values outside the range $[0.0, 1.0]$ or for `NaN` [S1, unofficial].
  - If `porosity = Some(1.5)`, the condition $h \ge 1.5$ will always be false (since $h \in [0, 1]$), effectively dropping all voxels [S1, unofficial].
  - If `porosity = Some(-0.5)` or `Some(NaN)`, the condition $h \ge -0.5$ is always true (since $h \ge 0$), effectively disabling dropping [S1, unofficial].

## Subtopics

### [Random Packed-Sphere Porous Geometry Generator](21268-random-packed-sphere-porous-geometry-generator.md)
This method generates voxelized representations of porous media by packing spheres into a volume, either with fixed radii or variable radii to match a target porosity. It differs from standard binary voxelization by incorporating a distance-rejection check for sphere placement and a subsequent grid-averaging step to smooth discrete sphere boundaries. It builds on [Porous Voxelization](4361-porous-voxelization.md) by providing a specific geometric primitive (spheres) and placement algorithm.

## Operating characteristics

## Background
Porous Voxelization was implemented in the `voxelizer-rs` project (lhemerly/voxelizer-rs) as part of Pull Request #179, added to the `MeshProcessor::voxelize` method and CLI interface [S1, unofficial]. The feature was contributed by `lhemerly` and added to the CLI with a `--porosity` flag [S1, unofficial].

## Sources
[S1] ✨ Add `--porosity` flag for porous voxelization, https://github.com/lhemerly/voxelizer-rs/pull/179, fetched 2026-10-27 (unofficial)
