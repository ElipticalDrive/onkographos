# Multi-resolution Interpolation

Also called: Point-search interpolation, Variable resolution interpolation

## Overview
Multi-resolution interpolation is an algorithm to interpolate values at boundaries of voxel blocks with different resolutions by searching for the common finest grid between neighbours [S1]. It solves the problem of interpolating values across block boundaries where simple trilinear interpolation fails due to non-uniform voxel spacing [S1]. It sets itself apart from standard [Voxel Interpolation (Nearest, Trilinear, Triquadratic, Tricubic)](6486-voxel-interpolation-nearest-trilinear-triquadratic-tricubic.md) by dynamically adjusting the sampling grid to the finest common resolution among neighbors, ensuring smooth transitions between Level-of-Detail (LoD) boundaries [S1].

## How it works
**Inputs:**
- A 3D sampling point $p_w$ in world coordinates [S1].
- A target scale $l$ (resolution level) [S1].
- A hierarchical grid structure (e.g., Sparse Voxel Octree) where each voxel block stores its last updated scale [S1].

**Outputs:**
- Interpolated value (e.g., opacity, radiance) at $p_w$ [S1].

**Data Structures:**
- Each voxel block in the hierarchy contains a metadata field `last_updated_scale` indicating the finest resolution at which data has been integrated [S1].
- Voxel values are stored at integer coordinates $(i, j, k)$ relative to their block origin [G].

**Algorithm Steps:**
1. **Coordinate Conversion:** Convert the world sampling point $p_w$ to voxel coordinates $x^l_w$ at the target scale $l$ [S1].
2. **Base Point Fetch:** Identify the base voxel at scale $l$ corresponding to $x^l_w$ [S1].
3. **Neighbor Search:** Fetch the 8 neighboring voxels required for trilinear interpolation at scale $l$ [S1].
4. **Resolution Constraint Check:** For each of the 8 neighbors, check if the neighbor's `last_updated_scale` is greater than the current scale $l$ [S1]. If `last_updated_scale` > $l$, the neighbor has finer data that has not yet been downsampled or synchronized to scale $l$, violating the uniformity constraint [S1].
5. **Coarse Search:** If any neighbor violates the constraint, decrease the scale $l$ (move to a coarser resolution) and repeat steps 1–4 at the new coarser scale [S1]. This ensures interpolation occurs on the "common finest grid" shared by all 8 neighbors [S1].
6. **Interpolation:** Once all 8 neighbors satisfy the constraint (i.e., their data is available at scale $l$ or coarser), perform standard trilinear interpolation using the values at scale $l$ [S1].

**Initialization of Uninitialized Voxels:**
- Fine voxels that have not yet been initialized (e.g., during delta propagation) are handled by extrapolating values from parent grids at block boundaries [S1]. This avoids synchronization issues and ensures smooth initialization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_resolution_interpolate(p_w, grid, target_scale):
    """
    Interpolate value at p_w using multi-resolution point-search.
    grid: dict mapping (scale, i, j, k) to block objects with .last_updated_scale and .value
    target_scale: integer scale level to start search
    """
    l = target_scale
    
    while l >= 0:
        # 1. Coordinate Conversion: Convert world point to voxel coordinates at scale l
        scale_factor = 2 ** l
        x_l_w = (int(p_w[0] / scale_factor), int(p_w[1] / scale_factor), int(p_w[2] / scale_factor))
        
        # 2 & 3. Base Point Fetch & Neighbor Search: Get the 8 neighbors in the grid at scale l
        neighbors = []
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    key = (l, x_l_w[0] + dx, x_l_w[1] + dy, x_l_w[2] + dz)
                    block = grid.get(key)
                    if block is not None:
                        neighbors.append(block)
        
        # 4. Resolution Constraint Check
        violation_found = False
        for neighbor in neighbors:
            if neighbor.last_updated_scale > l:
                violation_found = True
                break
        
        if not violation_found:
            # 6. Interpolation: Perform standard trilinear interpolation
            # Compute fractional offsets for trilinear weights
            frac = [(p_w[i] / scale_factor) % 1.0 for i in range(3)]
            val = 0.0
            for idx, n in enumerate(neighbors):
                bit = idx
                w = 1.0
                for i in range(3):
                    if (bit >> i) & 1:
                        w *= frac[i]
                    else:
                        w *= (1.0 - frac[i])
                val += n.value * w
            return val
        
        # 5. Coarse Search: If violation, search at coarser scale
        l -= 1
        
    raise ValueError("Scale too coarse to find valid neighbors")
```

## Subtopics

### [Plane-based Quadratic 4D Interpolation](23427-plane-based-quadratic-4d-interpolation.md)
A method to interpolate multi-resolution volumetric fields (opacity and radiance) stored in a Sparse Voxel Octree (SVO) using local plane samples (function value and spatial gradient) to achieve quadratic accuracy in 3D space and linear accuracy in Level-of-Detail (LoD) space. It sets itself apart from standard trilinear interpolation by allowing field extrema to be positioned continuously in 3D space rather than being fixed to discrete node centers, which is critical for fine geometry reconstruction from coarse initial SVOs.

## Operating characteristics
- **Time Complexity:** Not given in the sources. The method avoids expensive linear system solving required by other methods [S1].
- **Memory Complexity:** Requires storing metadata (`last_updated_scale`) for each voxel block [S1].
- **Strengths:** Ensures smooth rendering at LoD boundaries without visible artifacts; avoids complex linear system solving required by other methods [S1].
- **Limitations:** Requires checking resolution constraints for all 8 neighbors; initialization of fine voxels requires careful extrapolation to avoid artifacts [S1].
- **When to use:** When rendering volumetric data with adaptive resolution (e.g., SLAM, dynamic scenes) where blocks are updated at different rates [S1].
- **When not to use:** Not given in the sources.

## Background
Originated in the context of adaptive-resolution octree-based volumetric SLAM (Simultaneous Localization and Mapping) [S1]. The method was introduced to handle the challenge of rendering volumetric data where the camera moves closer to surfaces, causing progressive smoothing and refinement of the octree structure [S1]. It addresses the issue that lastly integrated data may not have the same resolution as neighboring blocks, which would otherwise require expensive linear system solving for interpolation coefficients [S1].

## Sources
[S1] Adaptive-resolution octree-based volumetric SLAM, https://www.doc.ic.ac.uk/~sleutene/publications/Vespa_3DV19.pdf, fetched 2026-10-29
