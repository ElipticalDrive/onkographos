# First-Person Camera Control

Also called: 3D Camera with Mouse/Keyboard Input, Camera Control, Camera Controller, Camera State & GPU Data Packing, First-Person Camera Class, Input Handler, Mouse and Keyboard Input Controller

## Overview
First-Person Camera Control manages a virtual camera's position, orientation (yaw/pitch), and projection parameters, mapping user input from mouse and keyboard to camera transformations for interactive volume rendering [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial]. It maintains camera state on the CPU and packs it into a GPU-friendly structure for rendering passes [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Mouse deltas, mouse button states, active keyboard key states, and frame time delta ($\Delta t$) [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Outputs:** Updated camera position $\mathbf{p}$, orientation vectors ($\mathbf{f}, \mathbf{r}, \mathbf{u}$), and a GPU-friendly struct containing these values for rendering passes [S1, unofficial][S3, unofficial].

**Data Structures**
The camera state is maintained in a CPU-side class and packed into a GPU struct for shader access [S1, unofficial][S4, unofficial].

*   **CPU State:**
    *   `_position`: `vec3` (x, y, z) [S4, unofficial].
    *   `_yaw`: `float` (radians) [S3, unofficial][S4, unofficial].
    *   `_pitch`: `float` (radians) [S3, unofficial][S4, unofficial].
    *   `_speed`: `float` [S4, unofficial].
    *   `_sensitivity`: `float` [S4, unofficial].
    *   `_front`, `_right`, `_up`: `vec3` [S3, unofficial][S4, unofficial].
    *   `_worldUp`: `vec3` (default $(0, 1, 0)$) [S4, unofficial].

*   **GPU Struct (`CameraGpuData`):**
    *   `position`: `array[f32; 4]` (x, y, z, padding) [S1, unofficial].
    *   `rot`: `array[array[f32; 4]; 3]` (3 rows of 4 floats representing the rotation matrix) [S1, unofficial].
    *   `sin_half_vfov`: `f32` [S1, unofficial].
    *   `frame_count`: `u32` [S1, unofficial].
    *   `width`: `f32` [S1, unofficial].
    *   `height`: `f32` [S1, unofficial].
    *   `prev_position`: `array[f32; 4]` [S1, unofficial].

**Parameters and Typical Values**
*   `vfov` (Vertical Field of View): $0.5\pi$ radians ($90^\circ$) [S1, unofficial]. Default often $60^\circ$ or $80^\circ$ [S3, unofficial].
*   `moving_speed`: $1.0$ [S1, unofficial]. Default $3.5$ [S3, unofficial].
*   `mouse_speed` / `MouseSensitivity`: $0.01$ [S1, unofficial]. Default $0.15$ [S3, unofficial].
*   `ROTATION_FACTOR`: $0.0025$ [S2, unofficial].
*   `PAN_FACTOR`: $1$ [S2, unofficial].
*   `LIGHT_FACTOR`: $0.0025$ [S2, unofficial].
*   `ZOOM_FACTOR`: $0.0025$ [S2, unofficial].
*   Pitch Clamp: $[-\pi \cdot 0.49, \pi \cdot 0.49]$ [S3, unofficial].

**Algorithm Steps**

1.  **Initialize State:** Set `_yaw` to $0.0$, `_pitch` to $0.0$, `_position` to initial eye position [S4, unofficial]. Calculate initial `_front`, `_right`, `_up` vectors [S3, unofficial].
2.  **Process Input:**
    *   **Mouse Rotation:** Get mouse delta $(dx, dy)$ [S2, unofficial]. Update `_pitch` and `_yaw` based on sensitivity and $\Delta t$ [S4, unofficial].
        *   $\text{pitch}_{new} = \text{pitch}_{old} + dy \cdot \text{MouseSensitivity} \cdot \Delta t$ [S3, unofficial].
        *   $\text{yaw}_{new} = \text{yaw}_{old} + dx \cdot \text{MouseSensitivity} \cdot \Delta t$ [S4, unofficial].
    *   **Clamp Pitch:** Clamp `_pitch` to $[-\pi \cdot 0.49, \pi \cdot 0.49]$ to prevent gimbal lock or inversion [S3, unofficial].
    *   **Wrap Yaw:** Normalize `_yaw` to $[-\pi, \pi]$ using modulo arithmetic [S3, unofficial].
    *   **Keyboard Movement:** Determine movement direction based on active key states and sprint state [S3, unofficial][S4, unofficial].
3.  **Update Vectors:** Recalculate basis vectors from `_yaw` and `_pitch` [S3, unofficial][S4, unofficial].
    *   $\mathbf{f} = \text{normalize}((\cos(\text{pitch})\sin(\text{yaw}), \sin(\text{pitch}), \cos(\text{pitch})\cos(\text{yaw})))$ [S3, unofficial].
    *   $\mathbf{r} = \text{normalize}(\mathbf{f} \times (0, 1, 0))$ [S3, unofficial].
    *   $\mathbf{u} = \mathbf{r} \times \mathbf{f}$ [S3, unofficial].
4.  **Update Position:** Move `_position` along basis vectors [S3, unofficial][S4, unofficial].
    *   $\text{speed} = \text{MoveSpeed} \cdot \Delta t$ [S3, unofficial]. If sprinting, $\text{speed} \cdot= 2.0$ [S3, unofficial].
    *   If Forward: $\mathbf{p} += \mathbf{f} \cdot \text{speed}$ [S3, unofficial].
    *   If Backward: $\mathbf{p} -= \mathbf{f} \cdot \text{speed}$ [S3, unofficial].
    *   If Right: $\mathbf{p} += \mathbf{r} \cdot \text{speed}$ [S3, unofficial].
    *   If Left: $\mathbf{p} -= \mathbf{r} \cdot \text{speed}$ [S3, unofficial].
    *   If Up/Down: $\mathbf{p} += (0, 1, 0) \cdot \text{speed}$ or $\mathbf{p} -= (0, 1, 0) \cdot \text{speed}$ [S3, unofficial].
5.  **Pack for GPU:** Populate `CameraGpuData` struct with `_position`, rotation matrix derived from $\mathbf{f}, \mathbf{r}, \mathbf{u}$, `sin_half_vfov`, and screen dimensions [S1, unofficial].
6.  **Generate Rays (Optional/Integrated):** For each pixel $(x, y)$, compute ray direction [S3, unofficial]:
    *   $\text{ndc}_x = \frac{2x}{\text{width}} - 1$ [S3, unofficial].
    *   $\text{ndc}_y = 1 - \frac{2y}{\text{height}}$ [S3, unofficial].
    *   $\text{aspect} = \frac{\text{width}}{\text{height}}$ [S3, unofficial].
    *   $\text{fovScale} = \tan(\frac{\text{FieldOfView}}{2} \cdot \frac{\pi}{180})$ [S3, unofficial].
    *   $\mathbf{d} = \text{normalize}(\mathbf{r} \cdot (\text{ndc}_x \cdot \text{aspect} \cdot \text{fovScale}) + \mathbf{u} \cdot (\text{ndc}_y \cdot \text{fovScale}) + \mathbf{f})$ [S3, unofficial].
    *   Ray Origin: $\mathbf{o} = \mathbf{p}$ [S3, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if mag == 0.0:
        return [0.0, 0.0, 0.0]
    return [v[0]/mag, v[1]/mag, v[2]/mag]

def cross(a, b):
    return [
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ]

def wrap_angle_pi(a):
    a = a % (2.0 * math.pi)
    if a > math.pi:
        a -= 2.0 * math.pi
    if a < -math.pi:
        a += 2.0 * math.pi
    return a

class FirstPersonCamera:
    def __init__(self, position=(0.0, 0.0, 0.0), fov=60.0, sensitivity=0.15, move_speed=3.5):
        self.position = list(position)
        self.yaw = 0.0
        self.pitch = 0.0
        self.sensitivity = sensitivity
        self.move_speed = move_speed
        self.fov = fov
        self.world_up = [0.0, 1.0, 0.0]
        self.front = [0.0, 0.0, -1.0]
        self.right = [1.0, 0.0, 0.0]
        self.up = [0.0, 0.0, 1.0]
        self._update_vectors()

    def _update_vectors(self):
        pitch_rad = math.radians(self.pitch)
        yaw_rad = math.radians(self.yaw)
        x = math.cos(pitch_rad) * math.sin(yaw_rad)
        y = math.sin(pitch_rad)
        z = math.cos(pitch_rad) * math.cos(yaw_rad)
        self.front = normalize([x, y, z])
        self.right = normalize(cross(self.front, self.world_up))
        self.up = cross(self.right, self.front)

    def process_mouse(self, dx, dy):
        self.yaw += dx * self.sensitivity
        self.pitch += dy * self.sensitivity
        max_pitch = math.pi * 0.49
        if self.pitch > max_pitch:
            self.pitch = max_pitch
        if self.pitch < -max_pitch:
            self.pitch = -max_pitch
        self.yaw = wrap_angle_pi(self.yaw)
        self._update_vectors()

    def process_keyboard(self, direction, sprint, delta_time):
        speed = self.move_speed * delta_time
        if sprint:
            speed *= 2.0
        if direction == 'FORWARD':
            self.position[0] += self.front[0] * speed
            self.position[1] += self.front[1] * speed
            self.position[2] += self.front[2] * speed
        elif direction == 'BACKWARD':
            self.position[0] -= self.front[0] * speed
            self.position[1] -= self.front[1] * speed
            self.position[2] -= self.front[2] * speed
        elif direction == 'RIGHT':
            self.position[0] += self.right[0] * speed
            self.position[1] += self.right[1] * speed
            self.position[2] += self.right[2] * speed
        elif direction == 'LEFT':
            self.position[0] -= self.right[0] * speed
            self.position[1] -= self.right[1] * speed
            self.position[2] -= self.right[2] * speed
        elif direction == 'UP':
            self.position[1] += speed
        elif direction == 'DOWN':
            self.position[1] -= speed

    def get_gpu_data(self, width, height):
        rot = [
            [self.right[0], self.right[1], self.right[2], 0.0],
            [self.up[0], self.up[1], self.up[2], 0.0],
            [self.front[0], self.front[1], self.front[2], 0.0]
        ]
        sin_half_vfov = math.sin(math.radians(self.fov) * 0.5)
        return {
            'position': self.position + [0.0],
            'rot': rot,
            'sin_half_vfov': sin_half_vfov,
            'width': float(width),
            'height': float(height)
        }

    def get_ray(self, x, y, width, height):
        ndc_x = (2.0 * x / width) - 1.0
        ndc_y = 1.0 - (2.0 * y / height)
        aspect = width / height
        fov_scale = math.tan(math.radians(self.fov) * 0.5 * math.pi / 180.0)
        ray_dir = normalize(
            [self.right[0] * (ndc_x * aspect * fov_scale) + self.up[0] * (ndc_y * fov_scale) + self.front[0],
             self.right[1] * (ndc_x * aspect * fov_scale) + self.up[1] * (ndc_y * fov_scale) + self.front[1],
             self.right[2] * (ndc_x * aspect * fov_scale) + self.up[2] * (ndc_y * fov_scale) + self.front[2]]
        )
        return {'origin': self.position, 'direction': ray_dir}
```

**Edge Cases and Pitfalls**
*   **Pitch Clamping:** Failing to clamp pitch leads to gimbal lock or inverted camera orientation when looking straight up or down [S3, unofficial].
*   **Yaw Wrapping:** Angles must be normalized to a consistent range (e.g., $[-\pi, \pi]$) to prevent discontinuities in rotation calculations [S3, unofficial].
*   **Precision:** Using `f32` for GPU data is standard, but accumulation of position errors over long sessions may require periodic resetting or higher precision on CPU side [S1, unofficial].
*   **Input State:** Keyboard input must be handled via state flags (key down/up) rather than events to ensure smooth movement independent of OS key repeat rates [S2, unofficial][S3, unofficial].

## Subtopics

### [Cinematic Camera Metaphor](7134-cinematic-camera-metaphor.md)
The Cinematic Camera Metaphor is a navigation technique for non-immersive 3D environments where user input manipulates the position of a virtual camera to control the user's viewpoint. It enables standard camera operations such as tumbling, tracking, and dollying. It is distinguished from the Scene-in-Hand Metaphor by moving the camera rather than the world, and from the Flying Vehicle Metaphor by mapping input directly to camera state rather than vehicle velocity.

### setCamera
A specialized control method for managing camera state in rendering pipelines, particularly in VR/XR contexts [S5, unofficial].
*   **Steps:**
    1.  Check if in XR mode; if true, return immediately to let headset pose drive the view [S5, unofficial].
    2.  Check if camera or value is null; if true, return early [S5, unofficial].
    3.  Check if current request matches last requested camera using `JSON.stringify`; if true, return [S5, unofficial].
    4.  Store a deep copy of value into `lastRequestedCamera` [S5, unofficial].
    5.  Convert value to renderer camera state via `toRendererCamera` and store in `appliedCameraState` [S5, unofficial].
    6.  Call `renderer.resetCamera()` [S5, unofficial].
    7.  Store `camera.getParallelScale()` into `cameraBaseScale` [S5, unofficial].
    8.  If `appliedCameraState.position` exists, call `camera.setPosition(...appliedCameraState.position)` [S5, unofficial].
    9.  If `appliedCameraState.focal_point` exists, call `camera.setFocalPoint(...appliedCameraState.focal_point)` [S5, unofficial].
    10. If `appliedCameraState.view_up` exists, call `camera.setViewUp(...appliedCameraState.view_up)` [S5, unofficial].
    11. If `appliedCameraState.zoom` exists, call `camera.setParallelScale(cameraBaseScale / appliedCameraState.zoom)` [S5, unofficial].
    12. Call `renderWindow.render()` [S5, unofficial].
*   **Pitfalls:** In XR, `resetCamera()` resets vtk.js's physical scale and fights headset pose; handled by early return in `inXR()` [S5, unofficial]. Unchanged camera steps must leave camera exactly where user dragged it to avoid re-framing; handled by `sameCameraRequest` check [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per frame for camera update, independent of scene complexity [G]. Ray generation is $O(N)$ where $N$ is the number of pixels [G].
*   **Memory Complexity:** $O(1)$ for camera state storage [G].
*   **Strengths:** Low computational overhead for camera updates [G].
*   **Limitations:** Requires user interaction; not suitable for automated, reproducible visualization sequences without recording input [G]. Performance depends on input handling latency [G].
*   **When to Use:** Interactive volume rendering applications, medical imaging viewers, scientific visualization tools requiring user exploration [S1, unofficial][S2, unofficial].
*   **When Not to Use:** Automated batch rendering, cinematic sequences, or scenarios requiring precise, repeatable camera paths [G].

## Background
First-person camera control is a fundamental technique in 3D graphics, originating from early first-person shooters and interactive 3D applications [G]. It has been widely adopted in volume rendering for interactive exploration of 3D datasets, such as medical images and scientific simulations [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial]. The specific implementations cited here are from various open-source projects demonstrating different aspects of camera control, from basic mouse/keyboard input to GPU data packing and XR integration [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].

## Sources
[S1] newDINO/voxel_ray_demo, https://github.com/newDINO/voxel_ray_demo, fetched 2026-10-24 (unofficial)
[S2] fraserlove/ossium, https://github.com/fraserlove/ossium, fetched 2026-10-27 (unofficial)
[S3] 0gecco/csRaymarching, https://github.com/0gecco/csRaymarching, fetched 2026-10-27 (unofficial)
[S4] Justinj68/OM3D_PROJECT, https://github.com/Justinj68/OM3D_PROJECT, fetched 2026-10-27 (unofficial)
[S5] kevinkunkel98/reinforcement-learning-volume-rendering-transfer-function, https://github.com/kevinkunkel98/reinforcement-learning-volume-rendering-transfer-function, fetched 2026-10-27 (unofficial)
