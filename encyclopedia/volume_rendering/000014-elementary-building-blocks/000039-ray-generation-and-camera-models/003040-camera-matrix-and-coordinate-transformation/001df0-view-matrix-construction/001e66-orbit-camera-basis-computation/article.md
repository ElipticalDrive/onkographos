# Orbit Camera Basis Computation

Also called: Camera Pan via View Space Vectors, Orbit Camera, Orbit Camera Control, Orbit Camera Position Calculation, Spinny Camera, pan command

## Overview
Orbit Camera Basis Computation computes the orthonormal camera basis (eye, forward, right, up) and position for a camera orbiting a fixed target point, driven by spherical coordinates (yaw/pitch or azimuth/polar) or by interactive pan deltas [S1, S2, S4, unofficial]. It solves the problem of maintaining a stable, view-direction-preserving orientation while allowing the camera to rotate around a center or shift its focal point laterally [S1, S2, unofficial].

## How it works
**Inputs:**
- `target`: 3D vector $(t_x, t_y, t_z)$ representing the focal point or center of orbit [S1, S2, S4, unofficial].
- `yaw` (or `azimuth` $a$): Rotation angle around the vertical axis [S2, S4, unofficial].
- `pitch` (or `polar` $p$): Elevation angle from the horizontal plane [S2, S4, unofficial].
- `radius` (or `distance` $d$): Distance from the camera to the target [S2, S4, unofficial].
- `view_up` (optional): Initial up vector, typically $(0, 1, 0)$ [S1, S2, unofficial].
- `dx`, `dy` (optional): Mouse deltas for panning [S1, unofficial].

**Outputs:**
- `eye`: Camera position vector [S2, S4, unofficial].
- `forward`: Normalized vector from eye to target [S2, unofficial].
- `right`: Right vector, normalized by dividing by its magnitude `mag = \sqrt{\sum_{i \in \{x,y,z\}} r_i^2}` [S1, S2, unofficial].
- `up`: Normalized up vector [S1, S2, unofficial].

**Data Structures:**
- Vectors are 3-component floating-point arrays or tuples $(x, y, z)$ [G].
- Angles are in radians [G].

**Parameters:**
- `PITCH_LIMIT`: Clamping limit for pitch to prevent gimbal lock or inversion. Value: $1.5533430342749535$ radians ($\approx 89^\circ$) [S2, unofficial].
- `MIN_RIGHT_MAG`: Threshold for right vector magnitude to detect parallelism with up vector. Value: $1 \times 10^{-6}$ [S2, unofficial].
- `ROTATE_SPEED`: Sensitivity for mouse drag rotation. Value: $0.005$ [S4, unofficial].
- `ZOOM_SPEED`: Sensitivity for mouse wheel zoom. Value: $0.001$ [S4, unofficial].

**Steps:**

1. **Clamp Pitch:**
   Clamp the pitch angle $p$ to the range $[-\text{PITCH\_LIMIT}, \text{PITCH\_LIMIT}]$ to prevent the camera from flipping upside down [S2, unofficial].

2. **Compute Eye Position:**
   Calculate the camera position (`eye`) using spherical coordinates. [S2, unofficial] computes it relative to a dynamic `target`:
   $$
   \begin{aligned}
   \cos P &= \cos(p) \\
   \text{offset}_x &= \text{radius} \cdot \cos P \cdot \sin(\text{yaw}) \\
   \text{offset}_y &= \text{radius} \cdot \sin(p) \\
   \text{offset}_z &= \text{radius} \cdot \cos P \cdot \cos(\text{yaw}) \\
   \text{eye} &= \text{target} + (\text{offset}_x, \text{offset}_y, \text{offset}_z)
   \end{aligned}
   $$
   [S4, unofficial] uses a fixed center at $(0,0,0)$ instead:
   $$
   \begin{aligned}
   \text{eye}_x &= d \cdot \sin(p) \cdot \cos(a) \\
   \text{eye}_y &= d \cdot \cos(p) \\
   \text{eye}_z &= d \cdot \sin(p) \cdot \sin(a)
   \end{aligned}
   $$

3. **Compute Forward Vector:**
   Calculate the direction from the eye to the target and normalize it [S2, unofficial].
   $$
   \text{forward} = \text{normalize}(\text{target} - \text{eye})
   $$

4. **Compute Right Vector:**
   Compute the right vector using the cross product of the forward vector and the world up vector $(0, 1, 0)$ [S2, unofficial].
   $$
   \text{right}_{\text{raw}} = \text{cross}(\text{forward}, (0, 1, 0))
   $$
   *Alternative (Pan Mode):* If panning based on deltas `dx`, `dy` and an existing basis, compute `right` from the current `view_up` and `view_normal` (where `view_normal = position - focal_point`) [S1, unofficial].
   $$
   \text{right}_{\text{raw}} = \text{cross}(\text{view\_up}, \text{view\_normal})
   $$

5. **Handle Degeneracy (Gimbal Lock):**
   Calculate the magnitude of the right vector [S1, unofficial].
   $$
   \text{mag} = \sqrt{\sum_{i \in \{x,y,z\}} \text{right}_{\text{raw},i}^2}
   $$
   If $\text{mag} < \text{MIN\_RIGHT\_MAG}$ (i.e., forward is parallel to world up), set `right_raw` to a stable arbitrary vector, typically $(1, 0, 0)$ [S2, unofficial]. Otherwise, normalize it:
   $$
   \text{right} = \frac{\text{right}_{\text{raw}}}{\text{mag}}
   $$
   [S1, S2, unofficial]

6. **Compute Up Vector:**
   Compute the final up vector using the cross product of the right and forward vectors [S2, unofficial].
   $$
   \text{up} = \text{normalize}(\text{cross}(\text{right}, \text{forward}))
   $$

7. **Update Camera State (Pan Mode):**
   If the input is pan deltas `dx`, `dy`:
   - Compute new focal point:
     $$
     \text{new\_focal} = \text{target} + (\text{dx} \cdot \text{right} - \text{dy} \cdot \text{view\_up})
     $$
     [S1, unofficial]
   - Compute new position (identical offset):
     $$
     \text{new\_position} = \text{eye} + (\text{dx} \cdot \text{right} - \text{dy} \cdot \text{view\_up})
     $$
     [S1, unofficial]
   - Update camera position and focal point, then reset clipping ranges [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_orbit_basis(target, yaw, pitch, radius, world_up=(0, 1, 0)):
    """
    Computes the orthonormal basis for an orbit camera using yaw/pitch convention [S2, unofficial].
    
    Args:
        target: (float, float, float) The focal point.
        yaw: float Azimuth angle in radians.
        pitch: float Elevation angle in radians.
        radius: float Distance from target to camera.
        world_up: (float, float, float) The global up vector.
        
    Returns:
        dict: Contains 'eye', 'forward', 'right', 'up'.
    """
    # 1. Clamp pitch
    PITCH_LIMIT = 1.5533430342749535  # ~89 degrees [S2, unofficial]
    pitch = max(-PITCH_LIMIT, min(PITCH_LIMIT, pitch))
    
    # 2. Compute Eye Position [S2, unofficial]
    cos_p = math.cos(pitch)
    offset_x = radius * cos_p * math.sin(yaw)
    offset_y = radius * math.sin(pitch)
    offset_z = radius * cos_p * math.cos(yaw)
    
    eye = (
        target[0] + offset_x,
        target[1] + offset_y,
        target[2] + offset_z
    )
    
    # 3. Compute Forward Vector [S2, unofficial]
    forward_x = target[0] - eye[0]
    forward_y = target[1] - eye[1]
    forward_z = target[2] - eye[2]
    
    forward_mag = math.sqrt(forward_x**2 + forward_y**2 + forward_z**2)
    if forward_mag == 0:
        forward = (0, 0, -1) # Default forward if eye coincides with target [G]
    else:
        forward = (forward_x / forward_mag, forward_y / forward_mag, forward_z / forward_mag)
        
    # 4. Compute Right Vector [S2, unofficial]
    # cross(forward, world_up)
    right_raw_x = forward[1] * world_up[2] - forward[2] * world_up[1]
    right_raw_y = forward[2] * world_up[0] - forward[0] * world_up[2]
    right_raw_z = forward[0] * world_up[1] - forward[1] * world_up[0]
    
    # 5. Handle Degeneracy [S1, S2, unofficial]
    MIN_RIGHT_MAG = 1e-6
    right_mag = math.sqrt(right_raw_x**2 + right_raw_y**2 + right_raw_z**2)
    
    if right_mag < MIN_RIGHT_MAG:
        # Forward is parallel to world_up. Use arbitrary stable vector [S2, unofficial]
        right = (1, 0, 0)
    else:
        right = (right_raw_x / right_mag, right_raw_y / right_mag, right_raw_z / right_mag)
        
    # 6. Compute Up Vector [S2, unofficial]
    # cross(right, forward)
    up_x = right[1] * forward[2] - right[2] * forward[1]
    up_y = right[2] * forward[0] - right[0] * forward[2]
    up_z = right[0] * forward[1] - right[1] * forward[0]
    
    up = (up_x, up_y, up_z) # Cross product of orthonormal vectors is already normalized [G]
    
    return {
        "eye": eye,
        "forward": forward,
        "right": right,
        "up": up
    }

def pan_camera(target, eye, right, view_up, dx, dy):
    """
    Pans the camera and target by dx, dy in view space [S1, unofficial].
    
    Args:
        target: (float, float, float) Current focal point.
        eye: (float, float, float) Current camera position.
        right: (float, float, float) Current right vector.
        view_up: (float, float, float) Current up vector.
        dx: float Mouse x delta.
        dy: float Mouse y delta.
        
    Returns:
        tuple: (new_target, new_eye)
    """
    new_target = (
        target[0] + dx * right[0] - dy * view_up[0],
        target[1] + dx * right[1] - dy * view_up[1],
        target[2] + dx * right[2] - dy * view_up[2]
    )
    
    new_eye = (
        eye[0] + dx * right[0] - dy * view_up[0],
        eye[1] + dx * right[1] - dy * view_up[1],
        eye[2] + dx * right[2] - dy * view_up[2]
    )
    
    return new_target, new_eye
```

**Edge Cases and Pitfalls:**
- **Gimbal Lock / Parallel Up Vector:** If the forward vector is parallel to the world up vector, the cross product for the right vector becomes zero. This is handled by checking the magnitude and setting the right vector to an arbitrary stable vector like $(1, 0, 0)$ [S2, unofficial].
- **Division by Zero:** Normalization requires checking for zero magnitude [S1, unofficial].
- **Pitch Flipping:** Unclamped pitch angles can cause the camera to invert. Clamping to $\approx \pm 89^\circ$ prevents this [S2, unofficial].

## Subtopics

### [Arcball Camera View & Projection Matrix Computation](2210-arcball-camera-view-projection-matrix-computation.md)
Computes view and projection matrices for an arcball camera, decomposing rotation into sequential yaw and pitch to avoid pitch flip artifacts. It differs from standard look-at methods by using quaternion interpolation or arcball projection logic, ensuring stable orientation during interactive orbiting, unlike [Camera Look-at Computation via Rotation](2696-camera-look-at-computation-via-rotation.md) or [Orbit Camera Basis Computation](1749-orbit-camera-basis-computation.md).

### [Camera Look-at Computation via Rotation](2696-camera-look-at-computation-via-rotation.md)
Computes a view matrix by deriving an orthonormal basis from spherical rotation angles or a position and look direction. It differs from [Arcball Camera View & Projection Matrix Computation](2210-arcball-camera-view-projection-matrix-computation.md) by using explicit Euler angles or direct vector construction rather than quaternion interpolation, and from [Orbit Camera Basis Computation](1749-orbit-camera-basis-computation.md) by providing the concrete implementation details for the basis derivation and matrix assembly.

### [Orbit Camera Controls](3262-orbit-camera-controls.md)
An interactive camera controller supporting orbit, zoom, and pan operations via mouse, touch, and keyboard input. It allows navigating a volume rendering scene by rotating around a fixed target, changing viewing distance, and shifting the target point.

### [Spherical Camera Path Generation](3934-spherical-camera-path-generation.md)
Computes a sequence of equidistant camera poses along a circular or spherical arc around a central target for volume rendering or NeRF training. Unlike general orbit controls that allow interactive yaw/pitch adjustments [Orbit Camera Controls](3262-orbit-camera-controls.md), this method produces a fixed, pre-computed trajectory of camera-to-world matrices, often constrained by specific angular bounds and a fixed radius.

### [Volume Visualization Camera](4116-volume-visualization-camera.md)
A camera controller for volume visualization that computes a view matrix by applying volume scaling, centering, rotation, zoom, and translation transformations. It builds on [Orbit Camera Basis Computation](1749-orbit-camera-basis-computation.md) for basis generation but extends it with specific volume-centric transformation logic [G].

### [Camera Rotation Methods](18298-camera-rotation-methods.md)
Manipulate the orientation of a camera in a right-handed coordinate system by applying specific angular transformations (pitch, yaw, roll, azimuth, elevation) or arbitrary axis rotations, while optionally pivoting around a specified center. What sets them apart from sibling methods like [Arcball Camera View & Projection Matrix Computation](2210-arcball-camera-view-projection-matrix-computation.md) is their direct exposure of elementary rotation primitives (pitch/yaw/roll) rather than high-level quaternion or matrix composition APIs.

### Auto-fit Camera Distance Calculation
Calculates the camera distance based on the stack aspect ratio and Field of View (FOV) to ensure the volume fits within the view frustum [S6, unofficial].
**Step:**
1. Calculate half-max-xy: `half_max_xy = max(aspect[0], aspect[1]) * 0.5` [S6, unofficial].
2. Calculate distance: `self._camera_distance = half_max_xy / tan(radians(self._fov_deg * 0.5)) * 1.25` [S6, unofficial].
**Parameter:**
- `self._fov_deg`: Field of view in degrees [S6, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per frame for basis computation [G]. It involves a constant number of trigonometric functions, vector operations, and normalizations [G].
- **Memory Complexity:** $O(1)$ [G]. Requires storage for a few vectors and scalars [G].
- **Performance:** Extremely fast, suitable for real-time interactive applications [G]. The primary cost is the trigonometric evaluation (`sin`, `cos`), which is hardware-accelerated [G].
- **Strengths:** Simple to implement, numerically stable with proper clamping and degeneracy checks, intuitive for users (yaw/pitch) [G].
- **Limitations:** Susceptible to gimbal lock if not handled (mitigated by clamping and fallback vectors) [G]. Not suitable for complex multi-axis rotations without quaternion interpolation (see [Arcball Camera](2210-arcball-camera-view-projection-matrix-computation.md)) [G].
- **When to Use:** Interactive 3D viewers, volume rendering explorers, and any application requiring a camera to orbit a central point [G].
- **When Not to Use:** When complex, multi-axis rotations are required without gimbal lock issues (use quaternions/arcball), or when generating smooth, pre-defined cinematic paths (use [Spherical Camera Path Generation](3934-spherical-camera-path-generation.md)) [G].

## Background
Orbit cameras are a standard camera model in 3D graphics and visualization, allowing users to inspect 3D data from all angles around a central focus [S3, unofficial]. The method described here, particularly the handling of the orthonormal basis via cross products and the clamping of pitch, is implemented in libraries like VTK, as shown by the use of `SetFocalPoint` and `SetPosition` in [S1, unofficial], and follows similar patterns in Three.js integrations like [S4, unofficial]. The specific pitch limit of $\approx 89^\circ$ is a common heuristic to prevent the north pole flip [S2, unofficial].

## Sources
[S1] nikhilhv317/Remote_Rendering, https://github.com/nikhilhv317/Remote_Rendering, fetched 2026-10-26 (unofficial)
[S2] MohammadHossinzehi/sdf-raymarcher, https://github.com/MohammadHossinzehi/sdf-raymarcher, fetched 2026-10-26 (unofficial)
[S3] marceline-cramer/svo-cpu, https://github.com/marceline-cramer/svo-cpu, fetched 2026-10-27 (unofficial)
[S4] volume-rendering.patch, https://github.com/user-attachments/files/28030354/volume-rendering.patch, fetched 2026-10-28 (unofficial)
[S5] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
[S6] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
