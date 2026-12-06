# Camera Control via Euler Angles (Pitch/Yaw)
Also called: 2-axis aircraft rotation, Camera Basis Vector Update from Euler Angles, Camera View Matrix and Vector Generation, Pitch/Yaw Camera Control, Scene Rotation via Elevation and Azimuth, forward-vec, rotate-point

## Overview
This method computes a camera's orientation and view matrix from two rotation angles: yaw (azimuth) and pitch (elevation), supporting movement along local axes without roll [S2, S4, unofficial]. It differs from its parent [Camera Look-at Computation via Rotation](2696-camera-look-at-computation-via-rotation.md) by explicitly deriving the basis vectors (forward, right, up) from the angles rather than assuming a pre-rotated forward vector, and from [Camera Control via Quaternions (Pitch/Yaw)](6974-camera-orientation-setup-with-gimbal-lock-prevention.md) by using direct trigonometric vector construction instead of quaternion conjugation [S5, unofficial].

## How it works
**Inputs:**
- Camera position $\mathbf{p} = (p_x, p_y, p_z)$ [S2, S4, unofficial].
- Yaw angle $\theta_y$ (azimuth, rotation about vertical axis) [S1, S3, unofficial].
- Pitch angle $\theta_p$ (elevation, rotation about horizontal axis) [S1, S2, unofficial].
- World up vector $\mathbf{u}_{world} = (0, 1, 0)$ [S2, S3, unofficial].
- Optional rotation center $\mathbf{c} = (c_x, c_y, c_z)$ for scene-relative rotation [S1, S4, unofficial].
- Sensitivity $S$ and Speed $V$ multipliers [S3, S4, unofficial].
- Pitch limit $P_{max}$ (typically $89^\circ$) [S2, S4, unofficial].

**Outputs:**
- Forward vector $\mathbf{f}$ [S2, S3, unofficial].
- Right vector $\mathbf{r}$ [S2, S3, unofficial].
- Up vector $\mathbf{u}$ [S2, S3, unofficial].
- View matrix $\mathbf{M}_{view}$ [S2, unofficial].

**Data Structures:**
- Vectors are 3-component floating-point tuples $(x, y, z)$ [S2, S3, S4, unofficial].
- Angles are stored in degrees or radians depending on implementation; conversion factor $RAD = \pi/180$ is used when necessary [S4, unofficial].

**Steps:**

1. **Clamp Pitch:** Ensure $\theta_p \in [-P_{max}, P_{max}]$ to prevent gimbal lock or view inversion [S2, S4, unofficial]. If $\theta_p$ exceeds bounds, clamp it to the nearest limit [S4, unofficial].

2. **Convert to Radians:** If angles are in degrees, convert:
   $$ \theta_y^{rad} = \theta_y \cdot RAD $$
   $$ \theta_p^{rad} = \theta_p \cdot RAD $$
   [S3, S4, unofficial].

3. **Compute Forward Vector:**
   The forward vector is derived from spherical coordinates constrained to the XZ plane for yaw and vertical for pitch [S3, unofficial]:
   $$ f_x = \cos(\theta_y^{rad}) \cos(\theta_p^{rad}) $$
   $$ f_y = \sin(\theta_p^{rad}) $$
   $$ f_z = \sin(\theta_y^{rad}) \cos(\theta_p^{rad}) $$
   [S2, S3, unofficial].
   Normalize $\mathbf{f}$:
   $$ \mathbf{f} = \frac{(f_x, f_y, f_z)}{\sqrt{f_x^2 + f_y^2 + f_z^2}} $$
   [S2, S3, unofficial]. Note: Since $\cos^2 + \sin^2 = 1$, the vector is already unit length if inputs are valid, but normalization is applied for robustness [S2, S3, unofficial].

4. **Compute Right Vector:**
   Compute the cross product of the forward vector and the world up vector:
   $$ \mathbf{r}_{raw} = \mathbf{f} \times \mathbf{u}_{world} $$
   [S2, S3, unofficial].
   Normalize:
   $$ \mathbf{r} = \frac{\mathbf{r}_{raw}}{\|\mathbf{r}_{raw}\|} $$
   [S2, S3, unofficial].

5. **Compute Up Vector:**
   Compute the cross product of the right vector and the forward vector to ensure orthogonality:
   $$ \mathbf{u} = \mathbf{r} \times \mathbf{f} $$
   [S2, S3, unofficial].
   Normalize:
   $$ \mathbf{u} = \frac{\mathbf{u}}{\|\mathbf{u}\|} $$
   [S2, S3, unofficial].

6. **Construct View Matrix:**
   Use the `lookAt` function with the camera position, look-at point ($\mathbf{p} + \mathbf{f}$), and the computed up vector [S2, unofficial]:
   $$ \mathbf{M}_{view} = \text{lookAt}(\mathbf{p}, \mathbf{p} + \mathbf{f}, \mathbf{u}) $$
   [S2, unofficial].

**Alternative Scene Rotation Method:**
For rotating a point $\mathbf{P}$ around a center $\mathbf{C}$ by yaw ($\theta_z$) and pitch ($\theta_x$) without roll [S4, unofficial]:
1. Translate point relative to center: $\mathbf{P}' = \mathbf{P} - \mathbf{C}$ [S4, unofficial].
2. Apply combined rotation:
   $$ x' = \cos(\theta_x)\cos(\theta_z)P'_x - \sin(\theta_x)P'_y + \cos(\theta_x)\sin(\theta_z)P'_z $$
   $$ y' = \sin(\theta_x)\cos(\theta_z)P'_x + \cos(\theta_x)P'_y - \sin(\theta_x)\sin(\theta_z)P'_z $$
   $$ z' = -\sin(\theta_z)P'_x + \cos(\theta_z)P'_z $$
   [S4, unofficial].
3. Translate back: $\mathbf{P}_{new} = \mathbf{P}' + \mathbf{C}$ [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def update_camera_vectors(position, yaw_deg, pitch_deg, pitch_max_deg=89.0):
    # Clamp pitch to prevent gimbal lock
    pitch_deg = max(-pitch_max_deg, min(pitch_max_deg, pitch_deg))
    
    # Convert to radians
    yaw_rad = math.radians(yaw_deg)
    pitch_rad = math.radians(pitch_deg)
    
    # Compute forward vector
    cos_pitch = math.cos(pitch_rad)
    sin_pitch = math.sin(pitch_rad)
    cos_yaw = math.cos(yaw_rad)
    sin_yaw = math.sin(yaw_rad)
    
    forward_x = cos_yaw * cos_pitch
    forward_y = sin_pitch
    forward_z = sin_yaw * cos_pitch
    
    # Normalize forward (redundant if math is exact, but safe)
    forward_len = math.sqrt(forward_x**2 + forward_y**2 + forward_z**2)
    forward = (forward_x / forward_len, forward_y / forward_len, forward_z / forward_len)
    
    # Compute right vector
    # World up is (0, 1, 0)
    # cross(forward, up) = (f_y*0 - f_z*1, f_z*0 - f_x*0, f_x*1 - f_y*0) = (-f_z, 0, f_x)
    right_x = -forward[2]
    right_y = 0.0
    right_z = forward[0]
    
    right_len = math.sqrt(right_x**2 + right_y**2 + right_z**2)
    # Handle degenerate case where forward is parallel to up (pitch = +/- 90)
    if right_len < 1e-6:
        right = (1.0, 0.0, 0.0) # Default right if looking straight up/down
    else:
        right = (right_x / right_len, right_y / right_len, right_z / right_len)
        
    # Compute up vector
    # cross(right, forward)
    up_x = right[1]*forward[2] - right[2]*forward[1]
    up_y = right[2]*forward[0] - right[0]*forward[2]
    up_z = right[0]*forward[1] - right[1]*forward[0]
    
    up_len = math.sqrt(up_x**2 + up_y**2 + up_z**2)
    if up_len < 1e-6:
        up = (0.0, 1.0, 0.0) # Default up if right is degenerate
    else:
        up = (up_x / up_len, up_y / up_len, up_z / up_len)
        
    return forward, right, up

def look_at(position, forward, up):
    # Simplified lookAt matrix construction
    # Forward is -Z in camera space
    f = forward
    r = (
        up[1]*f[2] - up[2]*f[1],
        up[2]*f[0] - up[0]*f[2],
        up[0]*f[1] - up[1]*f[0]
    )
    # Normalize right
    r_len = math.sqrt(r[0]**2 + r[1]**2 + r[2]**2)
    r = (r[0]/r_len, r[1]/r_len, r[2]/r_len)
    
    # Recompute up for orthogonality
    u = (
        r[1]*f[2] - r[2]*f[1],
        r[2]*f[0] - r[0]*f[2],
        r[0]*f[1] - r[1]*f[0]
    )
    
    # View matrix elements (row-major for simplicity, assuming OpenGL-style)
    # [ r.x  r.y  r.z  -dot(r, pos) ]
    # [ u.x  u.y  u.z  -dot(u, pos) ]
    # [-f.x -f.y -f.z  dot(f, pos) ]
    # [  0    0    0       1        ]
    
    return [
        [r[0], r[1], r[2], -sum(r[i]*position[i] for i in range(3))],
        [u[0], u[1], u[2], -sum(u[i]*position[i] for i in range(3))],
        [-f[0], -f[1], -f[2], sum(f[i]*position[i] for i in range(3))],
        [0.0, 0.0, 0.0, 1.0]
    ]
```

**Edge Cases and Pitfalls:**
- **Gimbal Lock:** When pitch approaches $\pm 90^\circ$, the right vector becomes degenerate (zero length) because forward is parallel to world up [S2, S4, unofficial]. Clamping pitch to $\pm 89^\circ$ avoids this [S2, S4, unofficial].
- **Pitch Normalization Bug:** A known implementation error sets `pitch = 360 - abs(yaw)` instead of `abs(pitch)`, causing pitch to mirror yaw modulo 360 [S3, unofficial].
- **Controller Axis Offset:** Controller trigger axes (e.g., L2/R2) often range from $[-1, 1]$, requiring offset/scale to $[0, 2]$ for proper elevation control [S4, unofficial].
- **Precision:** Floating-point errors in cross products may require re-normalization of basis vectors [S2, S3, unofficial].

## Subtopics

### [Camera Orientation Setup with Gimbal Lock Prevention](6974-camera-orientation-setup-with-gimbal-lock-prevention.md)
This method computes a camera's position, look-at target, and up-vector from spherical coordinates, explicitly handling the singularity where the camera points downwards or backwards to prevent gimbal lock and inverted views. It constructs a 3x3 rotation matrix representing the camera's orientation using up, right, and forward vectors.

### [First-Person Camera Movement and Orientation Update](21085-first-person-camera-movement-and-orientation-update.md)
This method updates a first-person camera's position and orientation in a 3D scene based on keyboard movement and mouse rotation input. It calculates the view direction and projection plane vectors using Euler angles for rotation and vector addition for translation. It differs from the parent [Camera Control via Euler Angles (Pitch/Yaw)](3431-camera-control-via-euler-angles-pitch-yaw.md) by explicitly handling frame-time dependent movement and mouse delta accumulation to drive the orientation angles, rather than assuming the angles are already provided.

### Camera Control via Quaternions (Pitch/Yaw)
This variant updates camera orientation vectors (_forward, _right, _up) using quaternion rotation for yaw and pitch, avoiding gimbal lock [S5, unofficial].
- **Yaw Rotation:** Create yaw quaternion: `glm::quat yaw = glm::angleAxis(glm::radians(deltaTheta / 2), glm::vec3(0, 1, 0))`. Update _forward: `_forward = glm::conjugate(yaw) * _forward * yaw`. Update _right: `_right = glm::conjugate(yaw) * _right * yaw` [S5, unofficial].
- **Pitch Rotation:** Create pitch quaternion: `glm::quat pitch = glm::angleAxis(glm::radians(deltaPhi / 2), _right)`. Update _forward: `_forward = glm::conjugate(pitch) * _forward * pitch` [S5, unofficial].
- **Recompute Up Vector:** `_up = glm::normalize(glm::cross(_forward, _right))` [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per frame for vector updates, as it involves a fixed number of trigonometric and arithmetic operations [S2, S4, unofficial].
- **Memory Complexity:** $O(1)$, storing only position, angles, and basis vectors [S2, S3, unofficial].
- **Performance:** In a Lua/Luajit implementation (LÖVE), this method achieved ~25 FPS at 256×224 resolution for a single object on a single thread [S4, unofficial]. The reduction to two axes (pitch/yaw) instead of three reduces computation count compared to full 3-axis rotation [S4, unofficial].
- **Strengths:** Simple to implement, computationally inexpensive, intuitive for orbit and first-person controls [S2, S4, unofficial].
- **Limitations:** Susceptible to gimbal lock at extreme pitch angles if not clamped [S2, S4, unofficial]. Not suitable for smooth interpolation compared to quaternions [S5, unofficial].
- **When to Use:** Ideal for orbit cameras, first-person shooters, and simple raymarching navigations where roll is not required [S2, S4, unofficial].
- **When Not to Use:** When smooth, singularity-free rotation over full spherical ranges is needed (use quaternions) [S5, unofficial].

## Background
This method originates from early 3D visualization tools like Smokeview, which used elevation and azimuth angles to rotate scenes about vertical and horizontal axes passing through the scene center [S1, unofficial]. It has been widely adopted in game development and raymarching implementations, such as those in LÖVE with Fennel/Lua, for its simplicity and efficiency in controlling camera orientation without roll [S4, unofficial]. The aircraft principal axes model (pitch/yaw) is a common abstraction for camera control in 3D environments [S4, unofficial].

## Sources
[S1] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S2] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S3] anb2473/Python-Voxel-Rendering-Engine, https://github.com/anb2473/Python-Voxel-Rendering-Engine, fetched 2026-10-27 (unofficial)
[S4] Raymarching with Fennel and LÖVE · Andrey Listopadov, https://andreyor.st/posts/2020-10-15-raymarching-with-fennel-and-love/, fetched 2026-10-30 (unofficial)
[S5] Onlinerocker/SVO, https://github.com/Onlinerocker/SVO, fetched 2026-10-24 (unofficial)
