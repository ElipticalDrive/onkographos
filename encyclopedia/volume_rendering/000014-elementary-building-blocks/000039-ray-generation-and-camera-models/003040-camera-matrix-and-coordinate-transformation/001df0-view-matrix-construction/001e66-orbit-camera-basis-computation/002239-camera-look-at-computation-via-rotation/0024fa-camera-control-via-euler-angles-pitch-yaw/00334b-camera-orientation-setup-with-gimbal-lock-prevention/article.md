# Camera Orientation Setup with Gimbal Lock Prevention

Also called: Camera Matrix Setup, Spherical Camera Orientation with Up-Vector Flip, setCam

## Overview
This method computes a camera's position, look-at target, and orientation basis from spherical coordinates, explicitly flipping the up-vector when the camera points downwards or backwards to prevent gimbal lock and inverted views [S2, unofficial]. It constructs a 3×3 rotation matrix from the up, right, and forward vectors, optionally incorporating a roll angle to define the up vector [S1, unofficial]. Unlike [Camera Control via Euler Angles (Pitch/Yaw)](3431-camera-control-via-euler-angles-pitch-yaw.md) which updates position and forward direction using two rotation angles without roll, or [First-Person Camera Movement and Orientation Update](21085-first-person-camera-movement-and-orientation-update.md) which handles direct movement, this method focuses on spherical orbit positioning with explicit singularity handling and full basis matrix construction.

## How it works
### Inputs and Outputs
- **Inputs**: `cam_vz` (distance/zoom), `cam_dx` (horizontal angle), `cam_dy` (vertical angle), `cameraRoll` (optional roll angle), and `cameraTarget` (look-at point) [S1, unofficial][S2, unofficial].
- **Outputs**: `cameraPosition`, `cameraTarget`, `cameraForward`, `cameraUp`, `cameraRight`, and a 3×3 rotation matrix [S1, unofficial][S2, unofficial].

### Data Structures
Not given in the sources.

### Steps
1. Compute the vertical scaling factor: `val = cam_vz * cos(cam_dy)` [S2, unofficial].
2. Determine initial up-vector sign: if `val >= 0`, set `up_vektor = 1.0`; otherwise `up_vektor = -1.0` [S2, unofficial].
3. Flip sign for backward orientation: if `cam_vz < 0`, set `up_vektor = -up_vektor` [S2, unofficial].
4. Compute camera position using spherical coordinates: `cameraPosition = (-cam_vz*sin(cam_dx)*cos(cam_dy), cam_vz*sin(cam_dy), -cam_vz*cos(cam_dx)*cos(cam_dy))` [S2, unofficial].
5. Set look-at target to `(0, 0, 0)` [S2, unofficial].
6. Compute forward vector: `cameraForward = normalize(cameraTarget - cameraPosition)` [S1, unofficial].
7. Compute up vector: if `cameraRoll` is provided, calculate `cameraPlane = (sin(cameraRoll), cos(cameraRoll), 0.0)` and `cameraUp = normalize(cross(cameraForward, cameraPlane))`; otherwise set `cameraUp = (0, up_vektor, 0)` [S1, unofficial][S2, unofficial].
8. Compute right vector: `cameraRight = cross(cameraUp, cameraForward)` [S1, unofficial].
9. Construct the 3×3 rotation matrix using the basis vectors as columns: `mat3x3(cameraUp, cameraRight, cameraForward)` [S1, unofficial].

### Formulas
- Position: $\mathbf{p} = \begin{pmatrix} -v \sin \theta_x \cos \theta_y \\ v \sin \theta_y \\ -v \cos \theta_x \cos \theta_y \end{pmatrix}$ where $v = cam\_vz$, $\theta_x = cam\_dx$, $\theta_y = cam\_dy$ [S2, unofficial].
- Up-vector: $\mathbf{u} = \begin{pmatrix} 0 \\ \pm 1 \\ 0 \end{pmatrix}$ [S2, unofficial].
- The up-vector flips sign if $v \cos \theta_y < 0$ or $v < 0$ [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def setup_camera_orientation(cam_vz, cam_dx, cam_dy, camera_roll=0.0, camera_target=(0.0, 0.0, 0.0)):
    # Step 1: Compute vertical scaling factor
    val = cam_vz * math.cos(cam_dy)

    # Step 2: Determine initial up-vector sign
    if val >= 0:
        up_vektor = 1.0
    else:
        up_vektor = -1.0

    # Step 3: Flip sign for backward orientation
    if cam_vz < 0:
        up_vektor *= -1.0

    # Step 4: Compute camera position
    x = -cam_vz * math.sin(cam_dx) * math.cos(cam_dy)
    y = cam_vz * math.sin(cam_dy)
    z = -cam_vz * math.cos(cam_dx) * math.cos(cam_dy)
    camera_position = (x, y, z)

    # Step 5: Target is fixed at origin
    # camera_target = (0.0, 0.0, 0.0)

    # Step 6: Compute forward vector
    dx = camera_target[0] - camera_position[0]
    dy = camera_target[1] - camera_position[1]
    dz = camera_target[2] - camera_position[2]
    length = math.sqrt(dx*dx + dy*dy + dz*dz)
    if length == 0:
        camera_forward = (0.0, 0.0, -1.0) # Guard against zero length [G]
    else:
        camera_forward = (dx/length, dy/length, dz/length)

    # Step 7: Compute up vector
    if camera_roll != 0.0:
        plane = (math.sin(camera_roll), math.cos(camera_roll), 0.0)
        up_x = camera_forward[1]*plane[2] - camera_forward[2]*plane[1]
        up_y = camera_forward[2]*plane[0] - camera_forward[0]*plane[2]
        up_z = camera_forward[0]*plane[1] - camera_forward[1]*plane[0]
        up_len = math.sqrt(up_x**2 + up_y**2 + up_z**2)
        if up_len == 0:
            camera_up = (0.0, up_vektor, 0.0) # Fallback [G]
        else:
            camera_up = (up_x/up_len, up_y/up_len, up_z/up_len)
    else:
        camera_up = (0.0, up_vektor, 0.0)

    # Step 8: Compute right vector
    right_x = camera_up[1]*camera_forward[2] - camera_up[2]*camera_forward[1]
    right_y = camera_up[2]*camera_forward[0] - camera_up[0]*camera_forward[2]
    right_z = camera_up[0]*camera_forward[1] - camera_up[1]*camera_forward[0]
    camera_right = (right_x, right_y, right_z)

    # Step 9: Construct matrix (columns: up, right, forward)
    matrix = [camera_up, camera_right, camera_forward]

    return camera_position, camera_target, camera_up, camera_right, camera_forward, matrix
```

### Parameters
- `cam_vz`: Camera distance/zoom [S2, unofficial].
- `cam_dx`: Horizontal rotation angle [S2, unofficial].
- `cam_dy`: Vertical rotation angle [S2, unofficial].
- `cameraRoll`: Roll angle [S1, unofficial].
- Clipping planes: near `0.1f`, far `30.0f` [S2, unofficial].
- Typical values for angles and distance: Not given in the sources.

### Edge Cases and Pitfalls
- **Gimbal Lock/Inversion**: Occurs when the camera points straight down or backwards [S2, unofficial].
- **Zero Length Forward Vector**: If the camera position equals the target, normalization fails [G].
- **Precision**: Floating point comparisons for `val >= 0` are sensitive to precision near zero [G].

## Operating characteristics
- Time Complexity: $O(1)$ per frame [G].
- Memory Complexity: $O(1)$ [G].
- Measured performance with hardware, resolution, and scene: Not given in the sources.
- Scaling: Not given in the sources.
- Strengths: Explicitly flips the up-vector to avoid gimbal lock or inverted views when the camera points downwards or backwards [S2, unofficial].
- Limitations: Not given in the sources.
- When to use: Spherical camera controls where the user rotates around a central point [G].
- When not to use: Not given in the sources.

## Background
The method combines spherical coordinate camera positioning with an up-vector flip mechanism to prevent gimbal lock [S2, unofficial], and constructs a rotation matrix from basis vectors with optional roll [S1, unofficial]. The specific up-vector flip logic is documented in the `parallel-volume-rendering` repository [S2, unofficial]. The basis construction using roll is found in the `DivineVoxelEngine` [S1, unofficial].

## Sources
[S1] Divine-Star-Software/DivineVoxelEngine, https://github.com/Divine-Star-Software/DivineVoxelEngine, fetched 2026-10-26 (unofficial)
[S2] besnik/parallel-volume-rendering, https://github.com/besnik/parallel-volume-rendering, fetched 2026-10-27 (unofficial)
