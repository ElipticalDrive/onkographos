# L1 Voxel Thickness Slice Stepping

Also called: L1 Slice Step Measure, L1 slice step, getVoxelThicknessAlongNormal

## Overview
L1 Voxel Thickness Slice Stepping is a method for determining the distance between consecutive oblique slices in a volume viewport to ensure no voxel overlap and no gaps [S1, unofficial]. It uses the L1 norm (Manhattan distance) of the projected voxel spacing vector along the view plane normal, rather than the L2 norm (Euclidean distance) [S1, unofficial]. It solves the problem where standard implementations use the L2 measure, which is always less than or equal to the L1 measure for oblique normals, causing consecutive slices to share voxels (overlap) and resulting in 22-40% redundant rendering for oblique views [S1, unofficial].

## How it works
**Inputs:**
- `imageVolume`: The volume dataset, containing spacing information [S1, unofficial].
- `viewPlaneNormal`: The normalized normal vector $\mathbf{n}$ of the view plane [S1, unofficial].
- `voxelSpacing`: A vector $\mathbf{s} = (s_0, s_1, s_2)$ representing the physical size of a voxel along each axis [G].
- `voxelAxes`: The basis vectors $\mathbf{a}_i$ of the voxel grid (typically unit vectors aligned with the coordinate axes) [S1, unofficial].

**Outputs:**
- `spacingInNormalDirection`: The step distance $T_v$ between consecutive slices [S1, unofficial].

**Data Structures:**
- `voxelSpacing`: Array or vector of 3 floats [G].
- `viewPlaneNormal`: Vector of 3 floats, normalized ($\|\mathbf{n}\|_2 = 1$) [G].

**Formulas:**
The L1 voxel thickness $T_v$ is calculated as:
$$ T_v = \sum_{i=0}^{2} | \mathbf{n} \cdot \mathbf{a}_i | \cdot s_i $$
Where:
- $T_v$ is the L1 voxel thickness along the normal [S1, unofficial].
- $\mathbf{n}$ is the view plane normal vector [S1, unofficial].
- $\mathbf{a}_i$ is the $i$-th basis vector of the voxel grid [S1, unofficial].
- $s_i$ is the voxel spacing (size) along the $i$-th axis [S1, unofficial].

The incorrect L2 measure $S_n$ (historically used) is:
$$ S_n = \sqrt{ \sum_{i=0}^{2} ( \mathbf{n} \cdot \mathbf{a}_i \cdot s_i )^2 } $$
Note that $S_n \le T_v$, with equality only when the normal is parallel to a voxel axis [S1, unofficial].

**Parameters:**
- `rendering.sliceStepMeasure`: A configuration flag that controls the behavior. It defaults to `'l2'` to keep current (historic) behavior, but can be set to `'l1'` to enable the correct L1-based slice stepping [S1, unofficial].

**Steps:**
1. Extract the voxel spacing vector $\mathbf{s}$ and the view plane normal $\mathbf{n}$ from the volume viewport configuration [G].
2. Determine the basis vectors $\mathbf{a}_i$ for the voxel grid [G].
3. For standard axis-aligned volumes, $\mathbf{a}_i$ are the unit vectors $(1,0,0), (0,1,0), (0,0,1)$ [G].
4. Compute the dot product of the normal with each basis vector scaled by the corresponding spacing: $d_i = (\mathbf{n} \cdot \mathbf{a}_i) \cdot s_i$ [G].
5. Sum the absolute values of these dot products to get the L1 thickness: $T_v = \sum_{i=0}^{2} |d_i|$ [S1, unofficial].
6. Return $T_v$ as the slice step distance [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def get_voxel_thickness_along_normal(image_volume, view_plane_normal):
    """
    Calculates the L1 voxel thickness along the view plane normal.
    
    Args:
        image_volume: Object containing voxel spacing information.
        view_plane_normal: Normalized vector (x, y, z) of the view plane.
        
    Returns:
        float: The L1 thickness T_v.
    """
    # Extract spacing along x, y, z axes
    s_x = image_volume.spacing[0]
    s_y = image_volume.spacing[1]
    s_z = image_volume.spacing[2]
    
    # Basis vectors for standard axis-aligned grid are unit vectors
    # a_0 = (1, 0, 0), a_1 = (0, 1, 0), a_2 = (0, 0, 1)
    # Dot products n . a_i are simply the components of n
    n_x = view_plane_normal[0]
    n_y = view_plane_normal[1]
    n_z = view_plane_normal[2]
    
    # Calculate L1 thickness: sum of absolute projected spacings
    # T_v = |n_x * s_x| + |n_y * s_y| + |n_z * s_z|
    thickness = abs(n_x * s_x) + abs(n_y * s_y) + abs(n_z * s_z)
    
    return thickness

def compute_slice_step(image_volume, view_plane_normal, slice_step_measure='l2'):
    """
    Computes the slice step distance based on the configured measure.
    
    Args:
        image_volume: Object containing voxel spacing information.
        view_plane_normal: Normalized vector (x, y, z) of the view plane.
        slice_step_measure: 'l1' or 'l2'. Defaults to 'l2' for backward compatibility.
        
    Returns:
        float: The slice step distance.
    """
    if slice_step_measure == 'l1':
        return get_voxel_thickness_along_normal(image_volume, view_plane_normal)
    else:
        # Fallback to L2 measure (historic behavior)
        # S_n = sqrt( (n_x * s_x)^2 + (n_y * s_y)^2 + (n_z * s_z)^2 )
        s_x = image_volume.spacing[0]
        s_y = image_volume.spacing[1]
        s_z = image_volume.spacing[2]
        n_x = view_plane_normal[0]
        n_y = view_plane_normal[1]
        n_z = view_plane_normal[2]
        
        l2_sum_sq = (n_x * s_x)**2 + (n_y * s_y)**2 + (n_z * s_z)**2
        return math.sqrt(l2_sum_sq)
```

**Edge Cases and Pitfalls:**
- **45-Degree Angle Artifact:** At specific angles like 45 degrees with isotropic voxels, using the L1 step with a symmetric strict depth test ($|d| < h - \epsilon$) causes every second plane of the voxel lattice to be hidden (0% coverage for those planes) because voxel centers fall exactly on slab boundaries [S1, unofficial]. This requires a half-open depth test (requirement I4) to resolve [S1, unofficial].
- **Axis-Aligned Normals:** When the normal is parallel to a voxel axis, $T_v = S_n$, so both measures yield the same result. The defect is not visible in acquisition-orientation views [S1, unofficial].
- **Overlap with L2:** Using the L2 measure $S_n$ for the slice step causes consecutive oblique slices to share voxels because $S_n < T_v$ for oblique normals. This results in 22-40% overlap for oblique normals [S1, unofficial].

## Subtopics

### [Focal Point Origin Slice Positioning](17784-focal-point-origin-slice-positioning.md)
This method defines the slice grid origin as the user-defined focal point rather than the volume's minimum corner, ensuring that the slice index $m$ corresponds to a position $m \cdot T_v$ from the focal point. It solves the problem where standard implementations snap the focal point to a grid derived from the volume corner, which shifts the application's requested plane and causes voxels to appear split across neighboring slices. It builds on [L1 Voxel Thickness Slice Stepping](17718-l1-voxel-thickness-slice-stepping.md) by using the L1 voxel thickness $T_v$ for the step size.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** In tests with isotropic 1mm voxels and oblique normals, the L1 step provides 100% coverage with 0% overlap, whereas the L2 step results in 22-40% overlap [S1, unofficial]. For a CT case with spacing 0.7/0.7/3 mm and double oblique angles (35/25 degrees), the L1 step also achieves 100% coverage with 0% overlap [S1, unofficial].
- **Strengths:** Ensures zero overlap and 100% coverage for a single plane fill. It is the correct measure for satisfying the requirement that a slice step is an overlap test (I1) [S1, unofficial].
- **Limitations:** Requires a half-open depth test (I4) to avoid hiding every second plane of the voxel lattice at 45-degree angles with isotropic voxels [S1, unofficial]. Without this, the L1 step performs worse than the current L2 behavior at 45 degrees [S1, unofficial].
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
The method originates from a discussion in the Cornerstone3D project regarding a bug where volume viewports stepped oblique slices by the L2 spacing, causing the same voxels to appear on two slices [S1, unofficial]. The issue was identified by user `wayfarer3130` in September 2026 [S1, unofficial]. The correct measure, L1 spacing, was proposed to fix the overlap issue [S1, unofficial]. An experimental flag `rendering.sliceStepMeasure` was added in PR #2743 to enable this behavior, defaulting to 'l2' to maintain current behavior [S1, unofficial]. The implementation involves the function `getVoxelThicknessAlongNormal` and requires additional changes to the depth test (I4) and focal point snapping (I2, I3, I5, I6) for full correctness [S1, unofficial].

## Sources
[S1] A volume viewport steps an oblique slice by the L2 spacing, and shows the same voxels on two slices, https://github.com/cornerstonejs/cornerstone3D/issues/2912, fetched 2026-10-27 (unofficial)
