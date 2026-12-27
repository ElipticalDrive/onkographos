# Camera Rotation Methods
Also called: Yaw, Roll, Pitch, Azimuth, Elevation

## Overview
Camera rotation methods manipulate the orientation of a camera in a right-handed coordinate system centered on the camera [S1, S3]. They apply specific angular transformations (pitch, yaw, roll, azimuth, elevation) or arbitrary axis rotations, while optionally pivoting around a specified center [S1, S2, S3]. They provide a direct interface for elementary rotation primitives rather than requiring manual matrix or quaternion composition [S1, S2, S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `angle`: The rotation angle (units not specified in the sources) [S1, S2, S3].
    *   `axis`: The arbitrary axis for `rotate()` and `iter_rotate()` [S1, S3].
    *   `rot_center`: The pivot point for the rotation [S1, S3].
*   **Outputs:**
    *   Updated camera orientation and properties [S1, S3].

**Data Structures:**
The camera maintains an internal state including:
*   `position`: 3D vector [S1, S3].
*   `focal_point`: 3D vector [S2].
*   `view_up`: 3D vector [S2].
*   Orientation vectors stored in a right-handed coordinate system centered on the camera [S1, S3].
*   `rot_center`: 3D vector, defaulting to `position` [S1, S3].

**Numbered Steps:**
1.  **Determine Pivot:** Identify the pivot point `P` [S1, S3]. If `rot_center` is not explicitly provided, `P` is set to the current camera `position` [S1, S3].
2.  **Select Axis:**
    *   For `pitch()`: The axis is the lateral axis [S1, S3]. ParaView's `Pitch(a)` rotates the focal point about the cross product of the view up vector and the direction of projection, using the camera position as the center [S2].
    *   For `yaw()`: The axis is the vertical axis (referred to as `north_vector` in the source) [S1, S3]. ParaView's `Yaw(a)` rotates the focal point about the view up vector, using the camera position as the center [S2].
    *   For `roll()`: The axis is the longitudinal axis (referred to as `normal_vector` in the source) [S1, S3]. ParaView's `Roll(a)` sets the roll angle about the direction of projection [S2].
    *   For `rotate()` and `iter_rotate()`: The axis is the user-provided arbitrary axis [S1, S3].
    *   For `Azimuth(a)`: The axis is the view up vector centered at the focal point [S2].
    *   For `Elevation(a)`: The axis is the cross product of the negative direction of projection and the view up vector, centered at the focal point [S2].
3.  **Apply Rotation:** Apply the rotation by the given `angle` around the determined axis and pivot point [S1, S2, S3]. The internal implementation updates the camera's orientation basis [G].
4.  **Iterative Update (for `iter_rotate`):** If `iter_rotate()` is used, the rotation is applied incrementally over multiple calls rather than as a single jump [S1, S3].
5.  **Trigger Update:** Any change triggers an update of all other camera properties (e.g., view matrix, frustum planes) [S1, S3].

**Formulas:**
Not given in the sources.

**Parameters:**
*   `rot_center`: Default is the camera position [S1, S3].

**Edge Cases and Pitfalls:**
*   **Default Pivot Behavior:** By default, `rot_center` is the camera position, meaning the camera does not change its position at all, it only changes its orientation [S1, S3].
*   **Coordinate System:** The camera exists in a right-handed coordinate system centered on the camera [S1, S3].
*   **View Up Vector:** In ParaView, the view up vector is set via `SetViewUp` and is not necessarily perpendicular to the direction of projection [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pitch(camera, angle, rot_center=None):
    """Rotate camera about its lateral (right) axis."""
    if rot_center is None:
        rot_center = camera.position
    axis = camera.right_vector
    apply_rotation(camera, angle, axis, rot_center)

def yaw(camera, angle, rot_center=None):
    """Rotate camera about its vertical (north/up) axis."""
    if rot_center is None:
        rot_center = camera.position
    axis = camera.up_vector
    apply_rotation(camera, angle, axis, rot_center)

def roll(camera, angle, rot_center=None):
    """Rotate camera about its longitudinal (forward) axis."""
    if rot_center is None:
        rot_center = camera.position
    axis = camera.forward_vector
    apply_rotation(camera, angle, axis, rot_center)

def rotate(camera, angle, axis, rot_center=None):
    """Rotate camera about an arbitrary axis."""
    if rot_center is None:
        rot_center = camera.position
    apply_rotation(camera, angle, axis, rot_center)

def iter_rotate(camera, total_angle, axis, steps, rot_center=None):
    """Iteratively rotate camera about an arbitrary axis."""
    if rot_center is None:
        rot_center = camera.position
    step_angle = total_angle / steps
    for _ in range(steps):
        apply_rotation(camera, step_angle, axis, rot_center)

def apply_rotation(camera, angle, axis, rot_center):
    """Apply rotation to camera orientation around rot_center."""
    # Compute rotation matrix R from angle and axis using Rodrigues' formula [G]
    R = axis_angle_to_rotation_matrix(axis, angle)
    
    # Update orientation (basis vectors)
    camera.right_vector = R @ camera.right_vector
    camera.up_vector = R @ camera.up_vector
    camera.forward_vector = R @ camera.forward_vector
    
    # Re-orthonormalize basis to prevent numerical drift [G]
    camera.forward_vector = normalize(camera.forward_vector)
    camera.right_vector = normalize(cross(camera.up_vector, camera.forward_vector))
    camera.up_vector = cross(camera.forward_vector, camera.right_vector)
    
    # Trigger update of view matrix and other properties [S1, S3]
    camera.update_view_matrix()

def axis_angle_to_rotation_matrix(axis, angle):
    """Compute 3x3 rotation matrix from axis and angle using Rodrigues' formula [G]."""
    k = normalize(axis)
    kx, ky, kz = k[0], k[1], k[2]
    cos_a = cos(angle)
    sin_a = sin(angle)
    one_minus_cos = 1.0 - cos_a
    R = [[
        one_minus_cos * kx * kx + cos_a,
        one_minus_cos * kx * ky - sin_a * kz,
        one_minus_cos * kx * kz + sin_a * ky
    ], [
        one_minus_cos * kx * ky + sin_a * kz,
        one_minus_cos * ky * ky + cos_a,
        one_minus_cos * ky * kz - sin_a * kx
    ], [
        one_minus_cos * kx * kz - sin_a * ky,
        one_minus_cos * ky * kz + sin_a * kx,
        one_minus_cos * kz * kz + cos_a
    ]]
    return R

def normalize(v):
    """Return normalized vector."""
    mag = sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if mag == 0:
        return [0.0, 0.0, 0.0]
    return [v[0]/mag, v[1]/mag, v[2]/mag]

def cross(a, b):
    """Compute cross product of two 3D vectors."""
    return [
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ]
```

## Operating characteristics
Not given in the sources.

## Background
These methods are part of the `yt` project's volume rendering visualization tools, specifically the `Camera` helper class [S1, S3]. They provide a high-level interface for manipulating camera orientation in 3D visualizations [S1, S3]. ParaView also implements equivalent rotation primitives (Azimuth, Yaw, Elevation, Pitch, Roll) with similar semantics for interactive data exploration [S2].

## Sources
[S1] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S2] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
[S3] https://yt-project.org/docs/dev/visualizing/volume_rendering.html, fetched 2026-10-29
