# SDF-based Voxel Carving
Also called: SplatEditCarve
## Overview
SDF-based Voxel Carving removes 3D Gaussian Splatting samples within a volumetric region by rendering an axis-aligned box Signed Distance Field (SDF) with zero opacity [S1, unofficial]. It acts as a visual mask that hides splat samples inside the box while leaving samples outside unchanged, avoiding the thinning artifacts caused by deleting whole splats [S1, unofficial]. Unlike packed-array opacity mutation which deletes whole splats (causing visible thinning in neighboring voxels for anisotropic splats), SDF mutation is per-sample [S1, unofficial]. Inside the box, the sample becomes invisible; outside, it remains untouched, resulting in a hole with the exact shape of the box [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A `SplatMesh` containing the 3D Gaussian splats, a target voxel defined by `localCenter` and `voxelSize`, and a `SplatEdit` component instance [S1, unofficial].
*   **Output:** A visual modification where splats intersecting the voxel volume are masked out (opacity zeroed) without modifying the underlying splat data structure [S1, unofficial].

**Data Structures:**
*   `SplatEdit`: A component attached to the `SplatMesh` that manages SDF masks and maintains a map of active SDFs keyed by voxel identifier [S1, unofficial].
*   `SplatEditSdf`: Represents a single carving primitive with fields `type` (set to `BOX`), `invert` (set to `false`), `opacity` (set to `0`), `position` (local center), and `scale` (half `voxelSize` per dimension) [S1, unofficial].

**Numbered Steps:**
1.  Initialize the `SplatEdit` component with `rgbaBlendMode` set to `MULTIPLY`, `softEdge` set to `0`, and `sdfSmooth` set to `0` [S1, unofficial].
2.  Attach the `SplatEdit` instance as a child of the `SplatMesh` so that its coordinate system aligns with the mesh's local frame [S1, unofficial].
3.  To carve a voxel at `localCenter` with `voxelSize`: create a new `SplatEditSdf` with `type` set to `BOX`, `invert` set to `false`, and `opacity` set to `0` [S1, unofficial]. Set the SDF `position` to the voxel's local center and `scale` to half the `voxelSize` in all dimensions [S1, unofficial]. Add the SDF to the `SplatEdit` instance and store the reference in a map keyed by the voxel identifier [S1, unofficial].
4.  To uncarve: remove the SDF from the `SplatEdit` instance and delete the reference from the map [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
*   `rgbaBlendMode`: Set to `MULTIPLY` [S1, unofficial].
*   `softEdge`: Set to `0` [S1, unofficial].
*   `sdfSmooth`: Set to `0` [S1, unofficial].
*   `voxelSize`: The side length of the cubic voxel being carved [S1, unofficial].

**Edge Cases and Pitfalls:**
*   This method is a visual mask only; the underlying splat data is unmodified [S1, unofficial].
*   Hard deletes (e.g., for PLY export or multiplayer sync) require baking the SDFs back into packed-array opacity [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

class SplatEditSdf:
    def __init__(self, sdf_type, invert, opacity, position, scale):
        self.type = sdf_type
        self.invert = invert
        self.opacity = opacity
        self.position = position
        self.scale = scale

class SplatEdit:
    def __init__(self):
        self.rgba_blend_mode = "MULTIPLY"
        self.soft_edge = 0
        self.sdf_smooth = 0
        self.active_sdfs = {}  # Map: voxel_id -> SplatEditSdf

    def add_carve(self, voxel_id, local_center, voxel_size):
        sdf = SplatEditSdf(
            sdf_type="BOX",
            invert=False,
            opacity=0,
            position=local_center,
            scale=Vec3(voxel_size / 2, voxel_size / 2, voxel_size / 2)
        )
        self.active_sdfs[voxel_id] = sdf

    def remove_carve(self, voxel_id):
        if voxel_id in self.active_sdfs:
            del self.active_sdfs[voxel_id]
```

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Avoids thinning artifacts in neighboring voxels that occur when deleting whole splats, particularly for anisotropic splats [S1, unofficial]. Provides precise, box-shaped holes [S1, unofficial].
*   **Limitations:** Does not remove data, only masks it [S1, unofficial]. Requires additional processing (baking) for permanent removal [S1, unofficial].

**When to Use:**
Use when visual editing of a Gaussian Splatting scene is required without permanently altering the source data or causing visible artifacts from partial splat deletion [S1, unofficial].

**When Not to Use:**
Do not use when permanent data reduction is needed for export or network transmission without a subsequent baking step [S1, unofficial].

## Background
**Origin:**
Not given in the sources.

**History and Development:**
Not given in the sources.

**Where it is used:**
Not given in the sources.

## Sources
[S1] stevekwon211/splatcarve, https://github.com/stevekwon211/splatcarve, fetched 2026-10-27 (unofficial)
