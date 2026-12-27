# First-Person Camera Movement and Orientation Update

Also called: 3D Camera & View Vector Calculation, Camera Movement and Orientation Update, FPS Camera Update, FPS camera setup, View frustum vector math

## Overview
This method updates a first-person camera's position and orientation in a 3D scene based on keyboard movement and mouse rotation input [S2, unofficial]. Source [S2, unofficial] calculates view direction using Euler angles (yaw/pitch) and vector addition for translation, while Source [S1, unofficial] derives the view direction directly from spherical look components [S1, S2, unofficial]. It differs from the parent [Camera Control via Euler Angles (Pitch/Yaw)](3431-camera-control-via-euler-angles-pitch-yaw.md) by explicitly handling frame-time dependent movement and mouse delta accumulation to drive the orientation angles, rather than assuming the angles are already provided [S2, unofficial].

## How it works
### Inputs and Outputs
The method requires `Position`, `Yaw`, `Pitch`, `MouseDeltaX`, `MouseDeltaY`, `DeltaTime`, `Speed`, and boolean key states for movement directions [S2, unofficial]. It outputs the updated `Position`, `Yaw`, `Pitch`, and the recomputed `Front`, `Right`, and `Up` basis vectors [S2, unofficial]. Source [S1, unofficial] additionally tracks `horzLook`, `vertLook`, `viewFrom`, and `viewTo` [S1, unofficial].

### Data Structures
The camera state is stored in a struct or class with `Position` as a `Vector3` containing three floating-point coordinates [S2, unofficial]. `Front`, `Right`, and `Up` are normalized `Vector3` direction vectors [S2, unofficial]. `Yaw` and `Pitch` are `float` values representing horizontal and vertical rotation angles [S2, unofficial]. Source [S1, unofficial] stores `horzLook` and `vertLook` as `float` spherical look components [S1, unofficial].

### Numbered Steps
1. **Update Orientation Angles:** Source [S2, unofficial] computes a sensitivity factor as `0.5 / DeltaTime`, then updates `Yaw += MouseDeltaX * Sensitivity * DeltaTime` and `Pitch -= MouseDeltaY * Sensitivity * DeltaTime`, clamping `Pitch` to $[-89^\circ, 89^\circ]$ [S2, unofficial]. Source [S1, unofficial] instead updates spherical look components: `horzLook += MouseDeltaX / 900`, `vertLook += MouseDeltaY / 2200`, clamping `vertLook` to $[-0.999, 0.999]$ [S1, unofficial].
2. **Recompute Basis Vectors:** Source [S2, unofficial] calculates `Front` components as $(\cos(\text{Pitch})\cos(\text{Yaw}), \sin(\text{Pitch}), \cos(\text{Pitch})\sin(\text{Yaw}))$, normalizes it, computes `Right = normalize(cross(Front, (0, 1, 0)))`, and `Up = cross(Right, Front)` [S2, unofficial]. Source [S1, unofficial] computes `viewTo = viewFrom + (r\cos(\text{horzLook}), r\sin(\text{horzLook}), \text{vertLook})` where $r = \sqrt{1 - \text{vertLook}^2}$, derives `viewVector = normalize(viewTo - viewFrom)`, and computes `horzVector = cross(viewVector, (0, 0, 1))` [S1, unofficial].
3. **Update Position:** Accumulate displacement along the computed direction vectors based on active keyboard flags, scaled by `Speed * DeltaTime`, then add the result to `Position` [S1, S2, unofficial].

### Formulas
All symbols are defined in the inputs, outputs, and steps above. Source [S2, unofficial] defines $\text{Sensitivity} = \frac{0.5}{\text{DeltaTime}}$ [S2, unofficial]. The orientation angles update as $\text{Yaw}_{\text{new}} = \text{Yaw} + \text{MouseDeltaX} \times \text{Sensitivity} \times \text{DeltaTime}$ and $\text{Pitch}_{\text{new}} = \text{Pitch} - \text{MouseDeltaY} \times \text{Sensitivity} \times \text{DeltaTime}$ [S2, unofficial]. The `Front` vector components are $\text{Front}.x = \cos(\text{Pitch}) \cdot \cos(\text{Yaw})$, $\text{Front}.y = \sin(\text{Pitch})$, and $\text{Front}.z = \cos(\text{Pitch}) \cdot \sin(\text{Yaw})$ [S2, unofficial]. The `Right` vector is $\text{Right} = \text{normalize}(\text{cross}(\text{Front}, (0, 1, 0)))$ [S2, unofficial]. The `Up` vector is $\text{Up} = \text{cross}(\text{Right}, \text{Front})$ [S2, unofficial]. The position updates as $\text{Position}_{\text{new}} = \text{Position} + \text{Movement} \times \text{Speed} \times \text{DeltaTime}$ [S2, unofficial]. Source [S1, unofficial] defines $r = \sqrt{1 - \text{vertLook}^2}$ [S1, unofficial]. The target position is $\text{viewTo} = \text{viewFrom} + (r\cos(\text{horzLook}), r\sin(\text{horzLook}), \text{vertLook})$ [S1, unofficial]. The view direction is $\text{viewDirection} = \frac{\text{viewTo} - \text{viewFrom}}{|\text{viewTo} - \text{viewFrom}|}$ [S1, unofficial]. The horizontal vector is $\text{horzVector} = \text{cross}(\text{viewVector}, (0, 0, 1))$ [S1, unofficial].

### Parameters and Typical Values
Source [S2, unofficial] uses `Speed` = $10.0$ [S2, unofficial]. The sensitivity base factor is $0.5$ [S2, unofficial]. The pitch clamp range is $[-89^\circ, 89^\circ]$ [S2, unofficial]. Source [S1, unofficial] uses `movementSpeed` = $0.50$ [S1, unofficial]. `horzLookSpeed` = $900$ [S1, unofficial]. `vertLookSpeed` = $2200$ [S1, unofficial]. `vertLook` range = $[-0.999, 0.999]$ [S1, unofficial]. `minZoom` = $500$, `maxZoom` = $2500$, `aimSight` = $4$ [S1, unofficial].

### Edge Cases and Pitfalls
**Gimbal Lock / Parallel Vectors:** When the camera looks straight up or down, the `Front` vector becomes parallel to the world up vector $(0, 1, 0)$, causing the cross product for `Right` to yield a zero-length vector [S2, unofficial]. Clamping `Pitch` to $\pm 89^\circ$ prevents this condition in practice [S2, unofficial]. **Coordinate System Mismatch:** Source [S1, unofficial] computes a horizontal vector using `cross(viewVector, (0, 0, 1))`, which implies a Z-up coordinate system [S1, unofficial]. Source [S2, unofficial] uses `cross(front, (0, 1, 0))`, implying a Y-up system [S2, unofficial]. Implementers must align the cross product reference vector with their scene's up axis [G]. **Frame Rate Dependency:** Movement and rotation must be scaled by `DeltaTime` (or `e.Time`) to ensure consistent behavior across different frame rates [S1, S2, unofficial]. **Mouse Delta Accumulation:** Mouse input must be processed as deltas rather than absolute screen coordinates to allow continuous rotation without boundary restrictions [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def update_first_person_camera(
    position: tuple,
    yaw: float,
    pitch: float,
    mouse_delta_x: float,
    mouse_delta_y: float,
    delta_time: float,
    keys: dict,
    speed: float = 10.0
) -> tuple:
    # 1. Update Orientation Angles [S2, unofficial]
    sensitivity = 0.5 / delta_time
    yaw += mouse_delta_x * sensitivity * delta_time
    pitch -= mouse_delta_y * sensitivity * delta_time

    # Clamp pitch to [-89, 89] degrees [S2, unofficial]
    pitch_deg = math.degrees(pitch)
    pitch_deg = max(-89.0, min(89.0, pitch_deg))
    pitch = math.radians(pitch_deg)

    # 2. Recompute Basis Vectors [S2, unofficial]
    front_x = math.cos(pitch) * math.cos(yaw)
    front_y = math.sin(pitch)
    front_z = math.cos(pitch) * math.sin(yaw)

    # Normalize front vector [S2, unofficial]
    front_len = math.sqrt(front_x**2 + front_y**2 + front_z**2)
    if front_len > 1e-6:
        front_x /= front_len
        front_y /= front_len
        front_z /= front_len

    # Right vector: cross(Front, WorldUp) where WorldUp is (0, 1, 0) [S2, unofficial]
    right_x = front_y * 0.0 - front_z * 1.0
    right_y = front_z * 0.0 - front_x * 0.0
    right_z = front_x * 1.0 - front_y * 0.0

    right_len = math.sqrt(right_x**2 + right_y**2 + right_z**2)
    if right_len > 1e-6:
        right_x /= right_len
        right_y /= right_len
        right_z /= right_len
    else:
        # Fallback if front is parallel to world up [G]
        right_x, right_y, right_z = 1.0, 0.0, 0.0

    # Up vector: cross(Right, Front) [S2, unofficial]
    up_x = right_y * front_z - right_z * front_y
    up_y = right_z * front_x - right_x * front_z
    up_z = right_x * front_y - right_y * front_x

    up_len = math.sqrt(up_x**2 + up_y**2 + up_z**2)
    if up_len > 1e-6:
        up_x /= up_len
        up_y /= up_len
        up_z /= up_len

    # 3. Update Position [S2, unofficial]
    move_x, move_y, move_z = 0.0, 0.0, 0.0
    if keys.get('forward', False):
        move_x += front_x * speed * delta_time
        move_y += front_y * speed * delta_time
        move_z += front_z * speed * delta_time
    if keys.get('backward', False):
        move_x -= front_x * speed * delta_time
        move_y -= front_y * speed * delta_time
        move_z -= front_z * speed * delta_time
    if keys.get('right', False):
        move_x += right_x * speed * delta_time
        move_y += right_y * speed * delta_time
        move_z += right_z * speed * delta_time
    if keys.get('left', False):
        move_x -= right_x * speed * delta_time
        move_y -= right_y * speed * delta_time
        move_z -= right_z * speed * delta_time
    if keys.get('up', False):
        move_x += up_x * speed * delta_time
        move_y += up_y * speed * delta_time
        move_z += up_z * speed * delta_time
    if keys.get('down', False):
        move_x -= up_x * speed * delta_time
        move_y -= up_y * speed * delta_time
        move_z -= up_z * speed * delta_time

    new_position = (
        position[0] + move_x,
        position[1] + move_y,
        position[2] + move_z
    )

    return new_position, yaw, pitch, (front_x, front_y, front_z), (right_x, right_y, right_z), (up_x, up_y, up_z)
```

## Operating characteristics
**Time Complexity:** $O(1)$ per frame, as the method performs a fixed number of arithmetic operations and vector calculations [S2, unofficial]. **Memory Complexity:** $O(1)$, requiring only a few temporary vectors and scalars per update cycle [S2, unofficial]. **Strengths:** Provides intuitive first-person controls by directly mapping mouse deltas to orientation angles and keyboard input to translation [S2, unofficial]. **Limitations:** Susceptible to gimbal lock if pitch is not clamped [S2, unofficial]. **When to use:** Not given in the sources. **When not to use:** Third-person cameras requiring offset calculations, orbit cameras requiring spherical coordinate updates relative to a target point, or simulations requiring full six-degree-of-freedom rotation [G].

## Background
This method implements a standard first-person camera controller widely used in voxel engines and FPS games [S1, S2, unofficial]. Source [S1, unofficial] presents a Java-based voxel engine implementation using spherical look components, while Source [S2, unofficial] provides a C#/OpenGL implementation using explicit Euler angle vector reconstruction [S1, S2, unofficial]. The approach builds on the mathematical foundations of Euler angles and vector algebra for camera matrix construction [S2, unofficial].

## Sources
[S1] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
[S2] MProgramingUnityCsharp/VoxelCoreEngine, https://github.com/MProgramingUnityCsharp/VoxelCoreEngine, fetched 2026-10-27 (unofficial)
