# First-Person Camera Movement and Orientation Update

Also called: 3D Camera & View Vector Calculation, Camera Movement and Orientation Update, FPS Camera Update, FPS camera setup, View frustum vector math

## Overview
This method updates a first-person camera's position and orientation in a 3D scene based on keyboard movement and mouse rotation input [S2, unofficial]. It calculates the view direction and projection plane vectors using Euler angles for rotation and vector addition for translation [S1, S2, unofficial]. It differs from the parent [Camera Control via Euler Angles (Pitch/Yaw)](3431-camera-control-via-euler-angles-pitch-yaw.md) by explicitly handling frame-time dependent movement and mouse delta accumulation to drive the orientation angles, rather than assuming the angles are already provided [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   `Position`: Current camera position vector $(x, y, z)$ [S2, unofficial].
*   `Yaw`: Horizontal rotation angle [S2, unofficial].
*   `Pitch`: Vertical rotation angle [S2, unofficial].
*   `MouseDeltaX`, `MouseDeltaY`: Change in mouse position since the last frame [S2, unofficial].
*   `KeyboardInput`: Boolean flags for `Forward`, `Backward`, `Left`, `Right`, `Up`, `Down` [S2, unofficial].
*   `DeltaTime`: Time elapsed since the last frame update in seconds [S2, unofficial].
*   `Speed`: Movement speed multiplier [S2, unofficial].

**Outputs:**
*   Updated `Position` [S2, unofficial].
*   Updated `Yaw`, `Pitch` [S2, unofficial].
*   Updated `Front` (view direction), `Right`, and `Up` vectors [S2, unofficial].

### Data Structures
The camera state is stored in a struct or class with the following fields:
*   `Position`: `Vector3` containing three floating-point coordinates [S2, unofficial].
*   `Front`: `Vector3` normalized direction vector [S2, unofficial].
*   `Right`: `Vector3` normalized direction vector orthogonal to `Front` and `Up` [S2, unofficial].
*   `Up`: `Vector3` normalized direction vector orthogonal to `Right` and `Front` [S2, unofficial].
*   `Yaw`: `float` representing horizontal rotation [S2, unofficial].
*   `Pitch`: `float` representing vertical rotation [S2, unofficial].

### Numbered Steps
1.  **Update Orientation Angles:** Calculate a frame-time normalized sensitivity factor as `0.5 / DeltaTime` [S2, unofficial]. Update `Yaw` by adding `MouseDeltaX * Sensitivity * DeltaTime` [S2, unofficial]. Update `Pitch` by subtracting `MouseDeltaY * Sensitivity * DeltaTime` [S2, unofficial]. Clamp `Pitch` to the range $[-89^\circ, 89^\circ]$ to prevent extreme vertical rotation [S2, unofficial].
2.  **Recompute Basis Vectors:** Calculate the `Front` vector components using `Yaw` and `Pitch` [S2, unofficial]. Normalize the `Front` vector [S2, unofficial]. Compute the `Right` vector by taking the cross product of `Front` and the world up vector $(0, 1, 0)$, then normalize the result [S2, unofficial]. Compute the `Up` vector by taking the cross product of `Right` and `Front` [S2, unofficial].
3.  **Update Position:** Initialize a `Movement` vector to $(0, 0, 0)$ [S2, unofficial]. Add or subtract the `Front`, `Right`, and `Up` vectors from `Movement` based on active keyboard flags [S2, unofficial]. Scale `Movement` by `Speed * DeltaTime` [S2, unofficial]. Add the scaled `Movement` vector to `Position` [S2, unofficial].

### Formulas
All symbols are defined in the inputs, outputs, and steps above.
*   Sensitivity: $\text{Sensitivity} = \frac{0.5}{\text{DeltaTime}}$ [S2, unofficial].
*   Angle Update: $\text{Yaw}_{\text{new}} = \text{Yaw} + \text{MouseDeltaX} \times \text{Sensitivity} \times \text{DeltaTime}$ [S2, unofficial].
*   Angle Update: $\text{Pitch}_{\text{new}} = \text{Pitch} - \text{MouseDeltaY} \times \text{Sensitivity} \times \text{DeltaTime}$ [S2, unofficial].
*   Front Vector:
    $$
    \begin{aligned}
    \text{Front}.x &= \cos(\text{Pitch}) \cdot \cos(\text{Yaw}) \\
    \text{Front}.y &= \sin(\text{Pitch}) \\
    \text{Front}.z &= \cos(\text{Pitch}) \cdot \sin(\text{Yaw})
    \end{aligned}
    $$
    [S2, unofficial].
*   Right Vector: $\text{Right} = \text{normalize}(\text{cross}(\text{Front}, (0, 1, 0)))$ [S2, unofficial].
*   Up Vector: $\text{Up} = \text{cross}(\text{Right}, \text{Front})$ [S2, unofficial].
*   Position Update: $\text{Position}_{\text{new}} = \text{Position} + \text{Movement} \times \text{Speed} \times \text{DeltaTime}$ [S2, unofficial].

### Parameters and Typical Values
*   `Speed`: $10.0$ [S2, unofficial].
*   `Sensitivity` base factor: $0.5$ [S2, unofficial].
*   `Pitch` Clamp: $[-89^\circ, 89^\circ]$ [S2, unofficial].
*   Alternative spherical component parameters from [S1, unofficial]: `horzLookSpeed` $900$, `vertLookSpeed` $2200$, `vertLook` range $[-0.999, 0.999]$, `movementSpeed` $0.50$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Gimbal Lock / Parallel Vectors:** When the camera looks straight up or down, the `Front` vector becomes parallel to the world up vector $(0, 1, 0)$, causing the cross product for `Right` to yield a zero-length vector [S2, unofficial]. Clamping `Pitch` to $\pm 89^\circ$ prevents this condition in practice [S2, unofficial].
*   **Coordinate System Mismatch:** [S1, unofficial] computes a horizontal vector using `cross(viewVector, (0, 0, 1))`, which implies a Z-up coordinate system [S1, unofficial]. The primary method uses `cross(front, (0, 1, 0))`, implying a Y-up system [S2, unofficial]. Implementers must align the cross product reference vector with their scene's up axis [G].
*   **Frame Rate Dependency:** Movement and rotation must be scaled by `DeltaTime` to ensure consistent behavior across different frame rates [S2, unofficial].
*   **Mouse Delta Accumulation:** Mouse input must be processed as deltas rather than absolute screen coordinates to allow continuous rotation without boundary restrictions [S2, unofficial].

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
    # 1. Update Orientation Angles
    sensitivity = 0.5 / delta_time
    yaw += mouse_delta_x * sensitivity * delta_time
    pitch -= mouse_delta_y * sensitivity * delta_time
    
    # Clamp pitch to [-89, 89] degrees [S2, unofficial]
    max_pitch_deg = 89.0
    pitch_deg = math.degrees(pitch)
    pitch_deg = max(-max_pitch_deg, min(max_pitch_deg, pitch_deg))
    pitch = math.radians(pitch_deg)
    
    # 2. Recompute Basis Vectors
    front_x = math.cos(pitch) * math.cos(yaw)
    front_y = math.sin(pitch)
    front_z = math.cos(pitch) * math.sin(yaw)
    
    # Normalize front vector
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
    
    # 3. Update Position
    movement = [0.0, 0.0, 0.0]
    if keys.get('forward', False):
        movement[0] += front_x
        movement[1] += front_y
        movement[2] += front_z
    if keys.get('backward', False):
        movement[0] -= front_x
        movement[1] -= front_y
        movement[2] -= front_z
    if keys.get('right', False):
        movement[0] += right_x
        movement[1] += right_y
        movement[2] += right_z
    if keys.get('left', False):
        movement[0] -= right_x
        movement[1] -= right_y
        movement[2] -= right_z
    if keys.get('up', False):
        movement[0] += up_x
        movement[1] += up_y
        movement[2] += up_z
    if keys.get('down', False):
        movement[0] -= up_x
        movement[1] -= up_y
        movement[2] -= up_z
        
    scale = speed * delta_time
    movement[0] *= scale
    movement[1] *= scale
    movement[2] *= scale
    
    new_position = (
        position[0] + movement[0],
        position[1] + movement[1],
        position[2] + movement[2]
    )
    
    return new_position, yaw, pitch, (front_x, front_y, front_z), (right_x, right_y, right_z), (up_x, up_y, up_z)
```

## Operating characteristics
*   **Time Complexity:** $O(1)$ per frame, as the method performs a fixed number of arithmetic operations and vector calculations [S2, unofficial].
*   **Memory Complexity:** $O(1)$, requiring only a few temporary vectors and scalars per update cycle [S2, unofficial].
*   **Strengths:** Provides intuitive first-person controls by directly mapping mouse deltas to orientation angles and keyboard input to translation [S2, unofficial].
*   **Limitations:** Susceptible to gimbal lock if pitch is not clamped, and relies on a fixed world up vector which can cause basis degeneracy at extreme vertical angles [S2, unofficial].
*   **When to use:** First-person games, VR applications, and direct camera manipulation where roll is unnecessary [S2, unofficial].
*   **When not to use:** Third-person cameras requiring offset calculations, orbit cameras requiring spherical coordinate updates relative to a target point, or simulations requiring full six-degree-of-freedom rotation [G].

## Background
This method implements a standard first-person camera controller widely used in voxel engines and FPS games [S1, S2, unofficial]. The specific implementation details vary between codebases, but the core logic of updating yaw and pitch from mouse deltas and translating along basis vectors from keyboard input remains consistent [S1, S2, unofficial]. [S1, unofficial] presents a Java-based voxel engine implementation using spherical look components, while [S2, unofficial] provides a C#/OpenGL implementation using explicit Euler angle vector reconstruction [S1, S2, unofficial]. The approach builds on the mathematical foundations of Euler angles and vector algebra for camera matrix construction [S2, unofficial].

## Sources
[S1] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
[S2] MProgramingUnityCsharp/VoxelCoreEngine, https://github.com/MProgramingUnityCsharp/VoxelCoreEngine, fetched 2026-10-27 (unofficial)
