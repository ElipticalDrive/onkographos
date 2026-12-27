# Simplified Splatting for Interactive Viewing

Also called: 3D footprint rendering, Simplified Splatting, Sobierajski's splatting approximation

## Overview
Simplified Splatting is an approximation of volume splatting designed for interactive viewing speeds by restricting rendering to the object's surface [S1, unofficial][S2, unofficial]. Unlike full splatting which processes all voxels, this method maintains only surface voxels, representing each with a 3D footprint of multiple points fed to a geometry engine [S1, unofficial][S2, unofficial]. It distinguishes itself through adaptive refinement, rendering low-quality single points during interaction and high-quality footprints when stationary [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- Volume data containing voxel scalar values and gradients [S1, unofficial][S2, unofficial].
- Camera parameters (view and projection matrices) [G].
- Interaction state flag (manipulating vs. stationary) [G].

**Outputs:**
- 2D image frame [S1, unofficial][S2, unofficial].

**Data Structures:**
- **Surface Voxel List:** A list of voxels identified as part of the object's surface. Each voxel stores a set of 3D points $\{\mathbf{f}_{i,j}\}$ that approximate the voxel's contribution footprint [S1, unofficial][S2, unofficial].

**Steps:**
1. **Surface Extraction:** Maintain only voxels comprising the object's surface [S1, unofficial][S2, unofficial].
2. **Footprint Generation:** Represent each voxel by several 3D points (a 3D footprint) that spread the voxel's energy across pixels [S1, unofficial][S2, unofficial].
3. **Culling:** Cull voxels that have a normal pointing away from the observer [S1, unofficial][S2, unofficial].
4. **Adaptive Refinement:** Render only one point per voxel when the volume is manipulated (low quality). Render the rest of the points when the volume remains stationary for a short period (high quality) [S1, unofficial][S2, unofficial].
5. **Transformation and Rasterization:** Feed the multiple points per voxel to a contemporary geometry engine for rendering [S1, unofficial][S2, unofficial].
6. **Compositing:** Composited with the image array [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simplified_splatting(volume_data, camera_view_matrix, camera_proj_matrix, is_manipulating):
    # 1. Surface Extraction: Maintain only voxels comprising the object's surface
    surface_voxels = []
    for v in volume_data:
        # Not given in sources. Standard threshold-based surface detection.
        if v.scalar_value > SURFACE_THRESHOLD:
            surface_voxels.append(v)

    # 4. Adaptive Refinement: Determine points per voxel based on interaction state
    # When manipulating: 1 point. When stationary: multiple points.
    points_per_voxel = 1 if is_manipulating else 8

    render_points = []
    for voxel in surface_voxels:
        # 3. Culling: Cull voxels that have a normal pointing away from the observer
        # Not given in sources. Standard gradient-based normal computation.
        normal = normalize(voxel.gradient)
        view_dir = normalize(camera_view_matrix.position - voxel.center)
        if dot(view_dir, normal) < 0:
            continue

        # 2. Footprint Generation: Represent each voxel by several 3D points
        # Not given in sources. Standard kernel sampling within voxel bounds.
        footprint = []
        for i in range(points_per_voxel):
            footprint.append(voxel.center + voxel.half_extent * sample_unit_vector(i))

        for pt in footprint:
            # 5. Transformation: Feed to contemporary geometry engine
            # Standard MVP transformation
            clip_pt = camera_proj_matrix * camera_view_matrix * pt
            render_points.append(clip_pt)

    # 6. Compositing: Composited with the image array
    # Standard point rasterization and alpha blending
    for p in render_points:
        if is_in_viewport(p):
            screen_pt = project_to_screen(p)
            alpha_blend(screen_pt, p.alpha, image_array)
```

**Edge Cases and Pitfalls:**
- **Stationary Detection:** The "short period" for stationary detection is not quantified in the sources [S1, unofficial][S2, unofficial]. Implementation requires a timer or frame count threshold [G].
- **Precision:** Floating-point precision during MVP transformation and viewport culling may cause artifacts near clipping planes [G].

## Operating characteristics
- Enables interactive viewing speeds by reducing the number of primitives and culling back-facing voxels [S1, unofficial][S2, unofficial].

## Background
Originated by Sobierajski et al. as a simplified approximation to splatting for interactive volume viewing [S1, unofficial][S2, unofficial]. It addresses the time-consuming nature of extensive filtering in traditional splatting by focusing on surface voxels and using adaptive refinement [S1, unofficial][S2, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
