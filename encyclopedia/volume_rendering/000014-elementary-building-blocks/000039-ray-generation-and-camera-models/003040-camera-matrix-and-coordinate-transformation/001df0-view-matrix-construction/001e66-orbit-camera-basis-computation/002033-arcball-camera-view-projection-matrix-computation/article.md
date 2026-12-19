# Arcball Camera View & Projection Matrix Computation

Also called: Arcball Camera Matrices, Camera View & Projection Matrix Computation, Perspective View Setup, Arcball::ApplyRotationMatrix

## Overview
Computes the view and perspective projection matrices for an arcball-style camera, handling rotation around a pivot point while explicitly avoiding pitch flip artifacts [S2, unofficial]. It differs from standard look-at methods by decomposing rotation into sequential yaw and pitch rotations around local axes, ensuring stable orientation during interactive orbiting [S2, unofficial], unlike [Camera Look-at Computation via Rotation](2696-camera-look-at-computation-via-rotation.md) or [Orbit Camera Controls](3262-orbit-camera-controls.md).

## How it works
**Inputs:**
- Camera position ($P$), target ($T$), and up vector ($U$) [S2, unofficial].
- Yaw angle ($\theta_{yaw}$) and pitch angle ($\theta_{pitch}$) [S2, unofficial].
- Pivot point ($C$) [S2, unofficial].
- Viewport dimensions: width ($w$), height ($h$) [S2, unofficial].
- Projection parameters: vertical field of view ($fov_y$), near plane ($z_{near}$), far plane ($z_{far}$) [S2, unofficial].

**Outputs:**
- View matrix ($M_{view}$) [S2, unofficial].
- Projection matrix ($M_{proj}$) [S2, unofficial].

**Data Structures:**
- Vectors are 3D Cartesian coordinates [G].
- Matrices are $4 \times 4$ column-major [G].

**Steps:**

1.  **Compute View Direction:**
    Calculate the normalized vector from the target to the current position:
    $$ V = \frac{P - T}{\|P - T\|} $$ [S2, unofficial].

2.  **Gimbal Lock / Pitch Flip Check:**
    Compute the dot product $d = V \cdot U$. If $d \cdot \text{sign}(\theta_{pitch}) > 0.99$, clamp $\theta_{pitch}$ to $0.0$ [S2, unofficial]. This prevents the camera from flipping when looking straight up or down [S2, unofficial].

3.  **Yaw Rotation:**
    Rotate the camera position around the pivot point using the yaw angle and the up vector as the rotation axis. Let $R_{yaw}$ be the rotation matrix for angle $\theta_{yaw}$ around axis $U$.
    $$ P_{yaw} = R_{yaw}(P - C) + C $$ [S2, unofficial].

4.  **Compute Right Vector:**
    Calculate the right vector for the current orientation to serve as the pitch axis.
    $$ R = U \times P_{yaw} $$
    Normalize $R$ [S2, unofficial].

5.  **Pitch Rotation:**
    Rotate the intermediate position $P_{yaw}$ around the pivot point using the pitch angle $\theta_{pitch}$ and the right vector $R$ as the rotation axis [S2, unofficial]. Let $R_{pitch}$ be the rotation matrix for angle $\theta_{pitch}$ around axis $R$ [S2, unofficial].
    $$ P_{final} = R_{pitch}(P_{yaw} - C) + C $$ [S2, unofficial].

6.  **Generate View Matrix:**
    Construct the view matrix using a look-at function with the final position, target, and up vector.
    $$ M_{view} = \text{look\_at}(P_{final}, T, U) $$ [S2, unofficial].

7.  **Generate Projection Matrix:**
    Construct the perspective projection matrix using the aspect ratio, vertical FOV, and clipping planes.
    $$ \text{aspect} = \frac{w}{h} $$
    $$ M_{proj} = \text{perspective}(fov_y, \text{aspect}, z_{near}, z_{far}) $$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rotate_vector(v, axis, angle):
    """Rotates vector v around axis by angle (radians) using Rodrigues' formula."""
    axis = axis / math.sqrt(sum(c*c for c in axis))
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    dot = sum(a*b for a, b in zip(axis, v))
    return [
        v[0]*cos_a + (axis[1]*v[2] - axis[2]*v[1])*sin_a + axis[0]*dot*(1 - cos_a),
        v[1]*cos_a + (axis[2]*v[0] - axis[0]*v[2])*sin_a + axis[1]*dot*(1 - cos_a),
        v[2]*cos_a + (axis[0]*v[1] - axis[1]*v[0])*sin_a + axis[2]*dot*(1 - cos_a)
    ]

def look_at(eye, target, up):
    """Constructs a 4x4 view matrix."""
    f = [target[i] - eye[i] for i in range(3)]
    flen = math.sqrt(sum(c*c for c in f))
    if flen < 1e-6: flen = 1e-6
    f = [c/flen for c in f]
    r = [up[1]*f[2] - up[2]*f[1], up[2]*f[0] - up[0]*f[2], up[0]*f[1] - up[1]*f[0]]
    rlen = math.sqrt(sum(c*c for c in r))
    if rlen < 1e-6: rlen = 1e-6
    r = [c/rlen for c in r]
    u = [r[1]*f[2] - r[2]*f[1], r[2]*f[0] - r[0]*f[2], r[0]*f[1] - r[1]*f[0]]
    return [
        [r[0], u[0], -f[0], 0],
        [r[1], u[1], -f[1], 0],
        [r[2], u[2], -f[2], 0],
        [-(r[0]*eye[0] + r[1]*eye[1] + r[2]*eye[2]), -(u[0]*eye[0] + u[1]*eye[1] + u[2]*eye[2]), (f[0]*eye[0] + f[1]*eye[1] + f[2]*eye[2]), 1]
    ]

def perspective(fovy, aspect, znear, zfar):
    """Constructs a 4x4 perspective projection matrix."""
    tan_half_fovy = math.tan(fovy / 2.0)
    mat = [[0]*4 for _ in range(4)]
    mat[0][0] = 1.0 / (aspect * tan_half_fovy)
    mat[1][1] = 1.0 / tan_half_fovy
    mat[2][2] = -(zfar + znear) / (zfar - znear)
    mat[2][3] = -1.0
    mat[3][2] = -(2.0 * zfar * znear) / (zfar - znear)
    mat[3][3] = 0.0
    return mat

def arcball_camera_matrices(position, target, up, yaw, pitch, pivot, width, height, fovy, znear, zfar):
    # Step 1: Compute View Direction
    view_dir = [position[i] - target[i] for i in range(3)]
    vlen = math.sqrt(sum(c*c for c in view_dir))
    if vlen < 1e-6: vlen = 1e-6
    view_dir = [c/vlen for c in view_dir]

    # Step 2: Pitch Flip Check
    cos_angle = sum(a*b for a, b in zip(view_dir, up))
    sign_p = 1.0 if pitch >= 0.0 else -1.0
    if cos_angle * sign_p > 0.99:
        pitch = 0.0

    # Step 3: Yaw Rotation
    pos_rel = [position[i] - pivot[i] for i in range(3)]
    pos_yaw = rotate_vector(pos_rel, up, yaw)
    pos_yaw = [pos_yaw[i] + pivot[i] for i in range(3)]

    # Step 4: Compute Right Vector
    right = [up[1]*pos_yaw[2] - up[2]*pos_yaw[1],
             up[2]*pos_yaw[0] - up[0]*pos_yaw[2],
             up[0]*pos_yaw[1] - up[1]*pos_yaw[0]]
    rlen = math.sqrt(sum(c*c for c in right))
    if rlen < 1e-6: rlen = 1e-6
    right = [c/rlen for c in right]

    # Step 5: Pitch Rotation
    pos_rel2 = [pos_yaw[i] - pivot[i] for i in range(3)]
    pos_final = rotate_vector(pos_rel2, right, pitch)
    pos_final = [pos_final[i] + pivot[i] for i in range(3)]

    # Step 6: Generate View Matrix
    view_matrix = look_at(pos_final, target, up)

    # Step 7: Generate Projection Matrix
    aspect = width / height
    proj_matrix = perspective(fovy, aspect, znear, zfar)

    return view_matrix, proj_matrix
```

**Parameters:**
- $z_{near}$: 0.01 [S2, unofficial].
- $z_{far}$: 100.0 [S2, unofficial].
- $fov_y$: $\pi / 2.0$ (90 degrees) [S2, unofficial].

**Edge Cases:**
- **Pitch Flip:** When the camera looks nearly parallel to the up vector, small pitch changes cause large orientation jumps [S2, unofficial]. Handled by clamping pitch to 0.0 when $\cos(\theta) \cdot \text{sign}(\theta_{pitch}) > 0.99$ [S2, unofficial].
- **Zero Length Vectors:** If position equals target, view direction is undefined [G]. A small epsilon guard is required [G].

## Operating characteristics
Time and memory complexity: Not given in the sources [S2, unofficial].
Measured performance: Not given in the sources [S2, unofficial].
Scaling: Not given in the sources [S2, unofficial].
Strengths and limitations: Not given in the sources [S2, unofficial].
When to use/not: Not given in the sources [S2, unofficial].

## Background
Not given in the sources [S2, unofficial].

## Sources
[S1] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)
[S2] thomasantony/splat, https://github.com/thomasantony/splat, fetched 2026-10-27 (unofficial)
