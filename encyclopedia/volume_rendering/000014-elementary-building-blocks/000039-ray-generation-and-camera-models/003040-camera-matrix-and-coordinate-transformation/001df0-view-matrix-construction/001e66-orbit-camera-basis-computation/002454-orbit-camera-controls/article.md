# Orbit Camera Controls

Also called: Orbit Camera, Orbit Camera Controller, Orbit Navigation, OrbitControls, Spherical Orbit Camera, Spherical camera rotation

## Overview
An interactive camera controller for 3D viewers that supports orbit, zoom, and pan operations via mouse, touch, and keyboard input [S3, S4, unofficial]. It allows the user to navigate a volume rendering scene by rotating around a fixed target (orbit), changing the viewing distance (zoom/dolly), and shifting the target point (pan) [S3, S4, unofficial].

## How it works
The method maintains the camera state in spherical coordinates relative to a target center [S4, unofficial]. It converts user input (mouse/touch deltas) into changes in polar angle, azimuthal angle, and radius, then updates the camera position and orientation [S3, unofficial].

### Inputs and Outputs
**Inputs:**
- Mouse/Touch events: `mousedown`, `mousemove`, `mouseup`, `wheel`/`touchmove` [S3, S4, unofficial].
- Event properties: `clientX`, `clientY`, `deltaY` (scroll), `button` [S3, S4, unofficial].
- Configuration parameters: `rotateSpeed`, `zoomSpeed`, `panSpeed`, `minDistance`, `maxDistance` [S3, S4, unofficial].

**Outputs:**
- Updated camera `position` (world space) [S3, S4, unofficial].
- Updated camera `target` (world space, the orbit center) [S3, S4, unofficial].
- Updated camera `quaternion` (orientation) [S3, unofficial].
- Change event dispatched if state change exceeds threshold [S3, unofficial].

### Data Structures
The controller maintains the following state variables:
- `target`: `vec3` representing the center of orbit. Default `(0, 0, 0)` [S4, unofficial].
- `offset`: `vec3` representing the vector from `target` to `position`.
- `spherical`: Struct or variables for spherical coordinates:
  - `radius` (`float`): Distance from target to camera. Default `5.0` [S4, unofficial].
  - `theta` (`float`): Azimuthal angle (rotation around Y axis). Range `[0, 2π]`.
  - `phi` (`float`): Polar angle (angle from Y axis). Range `[0, π]`.
- `state`: Enum `STATE.NONE`, `STATE.ROTATE`, `STATE.DOLLY`, `STATE.PAN` [S3, unofficial].
- `rotateStart`, `rotateEnd`, `panStart`, `panEnd`, `dollyStart`, `dollyEnd`: `vec2` for tracking input deltas [S3, unofficial].
- `lastPosition`: `vec3` for change detection [S3, unofficial].
- `lastQuaternion`: `quat` for change detection [S3, unofficial].

### Parameters
- `rotateSpeed`: Speed of orbit rotation. Default `0.8` [S1, unofficial]. In [S3, unofficial], this is a multiplier $S_{rot}$.
- `zoomSpeed`: Speed of zooming. Default `1.0` [S3, unofficial]. In [S3, unofficial], this is an exponent base $S_{zoom}$ for the factor $0.95^{S_{zoom}}$.
- `panSpeed`: Speed of panning. Default `0.8` [S4, unofficial].
- `minDistance`: Minimum allowed radius. Default `0.1` [S4, unofficial].
- `maxDistance`: Maximum allowed radius. Default `100.0` [S4, unofficial].
- `phiClampMin`: Minimum polar angle. Default `0.01` [S4, unofficial] or `0.1` [S2, unofficial].
- `phiClampMax`: Maximum polar angle. Default `π - 0.01` [S4, unofficial] or `π - 0.1` [S2, unofficial].

### Steps

1. **Initialization**:
   - Set `target` to `(0, 0, 0)` [S4, unofficial].
   - Set `radius` to `5.0` [S4, unofficial].
   - Set `theta` to `0.0` [S4, unofficial].
   - Set `phi` to `π / 4.0` [S4, unofficial].
   - Calculate initial `offset` from spherical coordinates. Sources differ on axis conventions: [S4, unofficial] uses $x = r \sin\phi \cos\theta$, $y = r \cos\phi$, $z = r \sin\phi \sin\theta$, while [S3, unofficial] uses $x = r \sin\phi \sin\theta$, $y = r \cos\phi$, $z = r \sin\phi \cos\theta$ [S3, S4, unofficial].
   - Set `position = target + offset`.
   - Update camera orientation to look at `target` from `position`.
   - Store `lastPosition = position` and `lastQuaternion = camera.quaternion` [S3, unofficial].

2. **Input Handling (MouseDown/TouchStart)**:
   - Determine `state` based on input button/touch count [S3, unofficial].
   - Record start coordinates in `rotateStart`, `dollyStart`, or `panStart` [S3, unofficial].

3. **Input Handling (MouseMove/TouchMove)**:
   - Calculate delta: `delta = current_pos - start_pos` [S3, unofficial].
   - If `state == STATE.ROTATE`:
     - Compute angular deltas. Using screen dimensions $W, H$ [S3, unofficial]:
       $$
       \Delta \theta = 2\pi \frac{\Delta x}{W} \cdot S_{rot}
       $$
       $$
       \Delta \phi = 2\pi \frac{\Delta y}{H} \cdot S_{rot}
       $$
       [S3, unofficial] Alternatively, using a fixed speed factor $k$ [S4, unofficial]:
       $$
       \theta_{new} = \theta_{old} - \Delta x \cdot k
       $$
       $$
       \phi_{new} = \phi_{old} - \Delta y \cdot k
       $$
     - Update angles: $\theta \leftarrow \theta + \Delta \theta$, $\phi \leftarrow \phi + \Delta \phi$ [S3, unofficial].
     - Clamp $\phi$ to `[phiClampMin, phiClampMax]` to prevent gimbal lock at poles [S2, S4, unofficial].
     - Clamp $\theta$ to `[0, 2π]` [S3, unofficial].
   - If `state == STATE.DOLLY`:
     - Compute dolly factor. If $\Delta y > 0$ (scroll up), zoom in; else zoom out [S3, unofficial].
     - Update radius:
       $$
       radius_{new} = radius_{old} \cdot 0.95^{S_{zoom} \cdot \Delta y}
       $$
       [S3, unofficial] Or using exponential base 1.1 for pixel delta [S1, unofficial]:
       $$
       radius_{new} = radius_{old} \cdot 1.1^{-\Delta y}
       $$
       [S1, unofficial] Or linear scaling [S4, unofficial]:
       $$
       distance_{new} = distance_{old} - \Delta y \cdot zoomSpeed \cdot distance_{old}
       $$
     - Clamp `radius` to `[minDistance, maxDistance]` [S3, unofficial].
   - If `state == STATE.PAN`:
     - Compute camera-space basis vectors:
       $$
       \mathbf{f} = \text{normalize}(\mathbf{target} - \mathbf{position})
       $$
       $$
       \mathbf{r} = \text{normalize}(\mathbf{f} \times \mathbf{up})
       $$
       $$
       \mathbf{u} = \text{normalize}(\mathbf{r} \times \mathbf{f})
       $$
       [S4, unofficial] Note: `up` is typically `(0, 1, 0)` in world space, but for panning, it's often better to use the camera's local up or a world-up projected onto the view plane. [S4, unofficial] uses `cross(right, forward)` to recompute up, ensuring orthogonality.
     - Compute pan vector in world space:
       $$
       \mathbf{pan} = \mathbf{r} \cdot (-\Delta x \cdot \text{panSpeed} \cdot \text{distance}) + \mathbf{u} \cdot (\Delta y \cdot \text{panSpeed} \cdot \text{distance})
       $$
       [S4, unofficial] Note: [S1, unofficial] uses a fixed scale factor `1e-4` and applies rotation matrix to delta [S1, unofficial].
     - Update target:
       $$
       \mathbf{target}_{new} = \mathbf{target}_{old} + \mathbf{pan}
       $$
       [S3, unofficial]

4. **Position Update**:
   - Recalculate `offset` from updated `radius`, `theta`, `phi` [S3, S4, unofficial].
   - Update `position`:
     $$
     \mathbf{position} = \mathbf{target} + \mathbf{offset}
     $$
     [S4, unofficial]
   - Update camera orientation to look at `target` from `position` [S3, unofficial].

5. **Change Detection**:
   - Check if significant change occurred [S3, unofficial]:
     $$
     \Delta = \max(\|\mathbf{p}_{new} - \mathbf{p}_{old}\|^2, 8(1 - \mathbf{q}_{new} \cdot \mathbf{q}_{old})) > \epsilon
     $$
     [S3, unofficial] Where $\epsilon$ is a small value (e.g., `1e-6`). The term $8(1 - \mathbf{q}_{new} \cdot \mathbf{q}_{old})$ approximates the squared rotation angle for small angles using $\cos(x/2) \approx 1 - x^2/8$ [S3, unofficial].
   - If $\Delta > \epsilon$, dispatch a change event [S3, unofficial].
   - Update `lastPosition` and `lastQuaternion` [S3, unofficial].

6. **Input End (MouseUp/TouchEnd)**:
   - Reset `state` to `STATE.NONE` [S3, unofficial].
   - Dispatch end event [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

class OrbitControls:
    def __init__(self, camera, dom_element):
        self.camera = camera
        self.dom_element = dom_element
        
        # State
        self.target = np.array([0.0, 0.0, 0.0])
        self.radius = 5.0
        self.theta = 0.0
        self.phi = math.pi / 4.0
        
        # Parameters
        self.rotate_speed = 0.8
        self.zoom_speed = 1.0
        self.pan_speed = 0.8
        self.min_distance = 0.1
        self.max_distance = 100.0
        self.phi_min = 0.01
        self.phi_max = math.pi - 0.01
        
        # Input tracking
        self.state = 'NONE'
        self.rotate_start = np.array([0.0, 0.0])
        self.pan_start = np.array([0.0, 0.0])
        self.dolly_start = np.array([0.0, 0.0])
        
        # Change detection
        self.last_position = self._get_position()
        self.last_quaternion = self.camera.quaternion.copy()
        self.EPS = 1e-6

    def _get_position(self):
        # Spherical to Cartesian [S4, unofficial]
        x = self.radius * math.sin(self.phi) * math.cos(self.theta)
        y = self.radius * math.cos(self.phi)
        z = self.radius * math.sin(self.phi) * math.sin(self.theta)
        return self.target + np.array([x, y, z])

    def update(self):
        position = self._get_position()
        self.camera.position = position
        self.camera.look_at(self.target)
        
        # Change detection [S3, unofficial]
        pos_diff_sq = np.sum((position - self.last_position) ** 2)
        quat_dot = np.dot(self.camera.quaternion, self.last_quaternion)
        rot_diff_sq = 8 * (1 - quat_dot)
        
        if pos_diff_sq > self.EPS or rot_diff_sq > self.EPS:
            # Dispatch change event [S3, unofficial]
            self.last_position = position.copy()
            self.last_quaternion = self.camera.quaternion.copy()

    def on_mousedown(self, event):
        if event.button == 0:
            self.state = 'ROTATE'
            self.rotate_start = np.array([event.clientX, event.clientY])
        elif event.button == 1:
            self.state = 'DOLLY'
            self.dolly_start = np.array([event.clientX, event.clientY])
        elif event.button == 2:
            self.state = 'PAN'
            self.pan_start = np.array([event.clientX, event.clientY])

    def on_mousemove(self, event):
        if self.state == 'ROTATE':
            delta = np.array([event.clientX, event.clientY]) - self.rotate_start
            width = self.dom_element.clientWidth
            height = self.dom_element.clientHeight
            
            delta_theta = 2 * math.pi * (delta[0] / width) * self.rotate_speed
            delta_phi = 2 * math.pi * (delta[1] / height) * self.rotate_speed
            
            self.theta += delta_theta
            self.phi += delta_phi
            
            # Clamp phi to prevent gimbal lock [S2, S4, unofficial]
            self.phi = max(self.phi_min, min(self.phi_max, self.phi))
            
            self.rotate_start = np.array([event.clientX, event.clientY])
            
        elif self.state == 'DOLLY':
            delta = np.array([event.clientX, event.clientY]) - self.dolly_start
            if delta[1] > 0:
                # Zoom in [S3, unofficial]
                self.radius *= 0.95 ** self.zoom_speed
            else:
                # Zoom out [S3, unofficial]
                self.radius *= (1.0 / 0.95) ** self.zoom_speed
            
            self.radius = max(self.min_distance, min(self.max_distance, self.radius))
            self.dolly_start = np.array([event.clientX, event.clientY])
            
        elif self.state == 'PAN':
            delta = np.array([event.clientX, event.clientY]) - self.pan_start
            
            # Compute camera basis [S4, unofficial]
            forward = self.target - self.camera.position
            forward = forward / np.linalg.norm(forward)
            world_up = np.array([0.0, 1.0, 0.0])
            right = np.cross(forward, world_up)
            right = right / np.linalg.norm(right)
            up = np.cross(right, forward)
            up = up / np.linalg.norm(up)
            
            # Pan vector [S4, unofficial]
            pan_x = -delta[0] * self.pan_speed * self.radius
            pan_y = delta[1] * self.pan_speed * self.radius
            
            pan_vector = right * pan_x + up * pan_y
            self.target += pan_vector
            
            self.pan_start = np.array([event.clientX, event.clientY])

    def on_mouseup(self, event):
        self.state = 'NONE'
        # Dispatch end event [S3, unofficial]

    def _bind_events(self):
        # Standard DOM event binding not specified in sources
        pass
```

### Edge Cases and Pitfalls
- **Gimbal Lock**: Clamping `phi` to `[0.01, π - 0.01]` prevents the camera from reaching the exact poles where the azimuthal angle becomes undefined and rotation matrices degenerate [S2, S4, unofficial].
- **Division by Zero**: At the poles, `sin(phi)` approaches zero, which can cause issues in coordinate conversions if not clamped [S2, unofficial].
- **Pan Speed Scaling**: Panning speed should scale with distance to maintain consistent user experience at different zoom levels. [S4, unofficial] scales pan by `distance`, while [S1, unofficial] uses a fixed small factor. Scaling by distance is generally preferred for volume rendering [S4, unofficial].
- **Coordinate System**: Ensure consistency between the spherical coordinate convention (which axis is up, how theta/phi are defined) and the camera's look-at function. [S3, unofficial] and [S4, unofficial] use different conventions for x/z in spherical conversion [S3, S4, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per frame for state updates. Event handling is $O(1)$ [G].
- **Memory Complexity**: $O(1)$ for state variables [G].
- **Performance**: Highly efficient as it involves only basic arithmetic and vector operations. Suitable for real-time interaction [G].
- **Strengths**: Intuitive for users familiar with 3D modeling software. Simple to implement. Provides full control over orbit, zoom, and pan [S4, unofficial].
- **Limitations**: Not suitable for camera paths that require complex trajectories beyond spherical orbits. Can suffer from gimbal lock if not clamped [S2, S4, unofficial].
- **When to Use**: Interactive volume rendering viewers where the user needs to inspect the volume from different angles and distances [G].
- **When Not to Use**: Automated camera animations, first-person navigation, or scenes where the camera must follow a specific non-spherical path [G].

## Background
Not given in the sources.

## Sources
[S1] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S2] jacobstern/volume-viz, https://github.com/jacobstern/volume-viz, fetched 2026-10-27 (unofficial)
[S3] yomotsu/VolumetricFire, https://github.com/yomotsu/VolumetricFire, fetched 2026-10-27 (unofficial)
[S4] liaozhangsheng/gsplat-opengl, https://github.com/liaozhangsheng/gsplat-opengl, fetched 2026-10-28 (unofficial)
