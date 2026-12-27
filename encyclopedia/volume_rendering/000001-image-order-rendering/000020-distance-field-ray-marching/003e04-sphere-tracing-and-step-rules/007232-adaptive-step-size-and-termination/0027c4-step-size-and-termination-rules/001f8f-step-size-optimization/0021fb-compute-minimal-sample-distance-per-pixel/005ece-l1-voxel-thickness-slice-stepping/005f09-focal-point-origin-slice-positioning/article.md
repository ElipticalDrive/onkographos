# Focal Point Origin Slice Positioning

Also called: Focal point based slice grid, Offset slice indexing

## Overview
This method defines the slice grid origin as the user-defined focal point rather than the volume's minimum corner, ensuring that the slice index $m$ corresponds to a position $m \cdot T_v$ from the focal point [S1, unofficial]. It solves the problem where standard implementations snap the focal point to a grid derived from the volume corner, which shifts the application's requested plane and causes voxels to appear split across neighboring slices [S1, unofficial]. It builds on [L1 Voxel Thickness Slice Stepping](17718-l1-voxel-thickness-slice-stepping.md) by using the L1 voxel thickness $T_v$ for the step size [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: The application-defined focal point $\mathbf{F}$ (3D vector), the L1 voxel thickness along the view plane normal $T_v$ (scalar), and the slice index $m$ (integer) [S1, unofficial].
- Output: The 3D position $\mathbf{P}_m$ of slice $m$ [S1, unofficial].

**Data structures:**
- $\mathbf{F}$: A 3D vector representing the center of the current view or the point of interest [S1, unofficial].
- $T_v$: The scalar step size calculated via the L1 norm of the projected voxel spacing vector along the view plane normal [S1, unofficial].

**Numbered steps:**
1. Retrieve the application-defined focal point $\mathbf{F}$ [S1, unofficial].
2. Retrieve the L1 voxel thickness $T_v$ computed by the parent method [L1 Voxel Thickness Slice Stepping](17718-l1-voxel-thickness-slice-stepping.md) [S1, unofficial].
3. For a given slice index $m$, calculate the offset from the focal point: $\text{offset} = m \cdot T_v$ [S1, unofficial].
4. Calculate the slice position: $\mathbf{P}_m = \mathbf{F} + \text{offset} \cdot \mathbf{n}$, where $\mathbf{n}$ is the view plane normal unit vector [S1, unofficial].

**Formulas:**
- Slice Position: $\mathbf{P}_m = \mathbf{F} + m \cdot T_v \cdot \mathbf{n}$ [S1, unofficial]
  - $\mathbf{P}_m$: Position of slice $m$.
  - $\mathbf{F}$: Focal point.
  - $m$: Slice index (integer).
  - $T_v$: L1 voxel thickness along the normal.
  - $\mathbf{n}$: View plane normal unit vector.

**Parameters:**
- $T_v$: Calculated as the L1 norm of the voxel spacing vector projected onto the view plane normal [S1, unofficial].

**Edge cases and pitfalls:**
- If the focal point is not snapped to a valid slice position, or if the slice grid origin is fixed at the volume corner (min), the application's requested plane may be shifted, or voxels may appear split across neighboring slices (horizontal lines) [S1, unofficial].
- The method requires that the focal point $\mathbf{F}$ is used as the origin [S1, unofficial].
- Precision issues in floating-point arithmetic can cause the focal point to drift off the grid if not handled, leading to non-idempotent snaps [S1, unofficial].
- A helper function `snapFocalPointToSlice` rounds the focal point onto the nearest slice position. It is called as `scroll(0)` in examples to fix defects, but should not be used to reset the application's focal point in production [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_slice_position(focal_point, normal, slice_index, l1_voxel_thickness):
    """
    Calculate the 3D position of a slice based on the focal point origin.
    
    Args:
        focal_point: 3D vector (x, y, z) representing the application-defined focal point.
        normal: 3D vector (x, y, z) representing the view plane normal unit vector.
        slice_index: Integer index of the slice.
        l1_voxel_thickness: Scalar value for the L1 voxel thickness along the normal.
        
    Returns:
        3D vector representing the position of the slice.
    """
    # Calculate the offset from the focal point
    offset = slice_index * l1_voxel_thickness
    
    # Calculate the slice position along the normal
    slice_position = focal_point + offset * normal
    
    return slice_position
```

## Subtopics

### [Snap Focal Point to Slice with Fixed Basis](17922-snap-focal-point-to-slice-with-fixed-basis.md)
This method defines a slice grid anchored to a single, fixed basis focal point provided by the application, rather than computing the grid relative to the current focal point or volume bounds. It solves the problem of non-idempotent snaps, non-returning round trips, and multiple snap positions for points within one slice that arise from floating-point rounding errors in the previous mapping. Unlike the prior implementation which introduced a scale factor $k \neq 1$ via normalized coordinates, this method ensures exact consistency by using the linear rule $basis + m \cdot T_v$ for both snapping and index mapping.

## Operating characteristics
- **Time complexity:** $O(1)$ per slice position calculation [G].
- **Memory complexity:** $O(1)$ additional memory [G].
- **Strengths:** Preserves the application's requested plane exactly, avoiding shifts caused by snapping to a volume-corner-based grid [S1, unofficial]. Ensures each slice index shows exactly one plane of voxels without splitting across neighbors [S1, unofficial].
- **Limitations:** Requires the application to provide a valid focal point [S1, unofficial]. If the focal point is not managed correctly (e.g., not snapped), visual artifacts may occur [S1, unofficial].
- **When to use:** When the application requires precise control over the slice position relative to a specific point of interest (e.g., a report point or shared viewport point) [S1, unofficial].
- **When not to use:** When the volume corner-based grid is sufficient and the application does not require precise focal point alignment [S1, unofficial].

## Background
This method addresses defects observed in implementations where the focal point is snapped to a grid derived from the volume corner, leading to visual artifacts such as horizontal lines when the focal point does not align with the slice grid [S1, unofficial]. It emphasizes the requirement that the viewport should not move the focal point onto a grid of its own, but rather keep the exact focal point given by the application and derive slice positions from it [S1, unofficial].

## Sources
[S1] A volume viewport steps an oblique slice by the L2 spacing, and shows the same voxels on two slices, https://github.com/cornerstonejs/cornerstone3D/issues/2912, fetched 2026-10-27 (unofficial)
