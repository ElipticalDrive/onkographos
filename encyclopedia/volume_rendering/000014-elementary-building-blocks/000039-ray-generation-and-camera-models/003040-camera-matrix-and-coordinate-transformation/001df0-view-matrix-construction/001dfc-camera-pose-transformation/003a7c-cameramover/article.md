# CameraMover

Also called: Incremental Camera Transformation Class

## Overview
CameraMover is a utility class for constructing and incrementally updating a 4x4 camera extrinsic matrix ($M_{ext}$) using discrete translation and rotation operations [S1, unofficial]. It solves the problem of maintaining a consistent camera pose state for ray generation in volume rendering by providing a structured interface for applying incremental transformations [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Incremental translation magnitudes (floats), rotation angles (degrees), and optional target aim positions (`aim_pos`, `cam_pos`, `cam_lookat`) [S1, unofficial].
- **Outputs:** A 4x4 homogeneous transformation matrix $M_{ext}$ representing the camera transformation [S1, unofficial].

**Data Structures:**
- $M_{ext}$: A 4x4 matrix with `dtype=float` [S1, unofficial].
  - Layout: Row-major access $M_{ext}[row, col]$ [S1, unofficial].
  - Fields:
    - $M_{ext}[0:3, 0:3]$: Rotation submatrix [S1, unofficial].
    - $M_{ext}[0:3, 3]$: Translation vector [S1, unofficial].
    - $M_{ext}[3, 0:3]$: Usually $[0, 0, 0]$ [G].
    - $M_{ext}[3, 3]$: Usually $1$ [G].

**Steps:**
1. **Initialization:** Set $M_{ext}$ to the 4x4 identity matrix with `dtype=float` [S1, unofficial].
2. **Incremental Translation:** To move the camera along the local axes by a scalar `size`:
   - Update X-translation: $M_{ext}[0, 3] \leftarrow M_{ext}[0, 3] - \text{size}$ [S1, unofficial].
   - Update Y-translation: $M_{ext}[1, 3] \leftarrow M_{ext}[1, 3] - \text{size}$ [S1, unofficial].
   - Update Z-translation: $M_{ext}[2, 3] \leftarrow M_{ext}[2, 3] - \text{size}$ [S1, unofficial].
3. **Incremental Rotation:** Convert angles to radians, compute the axis rotation matrix $R_{axis}$, and pre-multiply: $M_{ext} \leftarrow R_{axis} @ M_{ext}$ [S1, unofficial].
   - X-Rotation: $M_{ext} \leftarrow R_x(\theta_x) @ M_{ext}$ [S1, unofficial].
   - Y-Rotation: $M_{ext} \leftarrow R_y(\theta_y) @ M_{ext}$ [S1, unofficial]. The source specifies a coordinate convention where the Z-axis points right and the X-axis points bottom [S1, unofficial].
   - Z-Rotation: $M_{ext} \leftarrow R_z(\theta_z) @ M_{ext}$ [S1, unofficial].
4. **Aim at World Position:** To orient the camera to look at `aim_pos` from `cam_pos`:
   - Compute forward vector: $z_{raw} = \text{aim\_pos} - \text{cam\_pos}$ [S1, unofficial].
   - Scale the Z component: $z_{scaled}[2] = z_{raw}[2] \times \text{cam\_lookat}[2]$ [S1, unofficial].
   - Normalize: $z = \text{normalize}(z_{scaled})$ [S1, unofficial].
   - Compute right vector: $x = \text{normalize}(\text{cross}([0, 1, 0], z))$ [S1, unofficial].
   - Recompute up vector: $y = \text{normalize}(\text{cross}(z, x))$ [S1, unofficial].
   - Construct view matrix $R_{view}$ with rows $x, y, z$ and translation $-\text{dot}(\text{axis}, \text{cam\_pos})$ [S1, unofficial].
   - Update: $M_{ext} \leftarrow R_{view} @ M_{ext}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def rotation_matrix_x(angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])

def rotation_matrix_y(angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])

def rotation_matrix_z(angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

def normalize(v):
    norm = np.linalg.norm(v)
    return v / norm if norm != 0 else v

def cross(a, b):
    return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]])

class CameraMover:
    def __init__(self):
        self.M_ext = np.eye(4, dtype=float)

    def update_translation_x(self, size):
        self.M_ext[0, 3] -= size

    def update_translation_y(self, size):
        self.M_ext[1, 3] -= size

    def update_translation_z(self, size):
        self.M_ext[2, 3] -= size

    def rotate_x(self, angle_deg):
        self.M_ext = rotation_matrix_x(np.radians(angle_deg)) @ self.M_ext

    def rotate_y(self, angle_deg):
        self.M_ext = rotation_matrix_y(np.radians(angle_deg)) @ self.M_ext

    def rotate_z(self, angle_deg):
        self.M_ext = rotation_matrix_z(np.radians(angle_deg)) @ self.M_ext

    def rotate_aim_pos_world(self, cam_pos, aim_pos, cam_lookat):
        z_raw = aim_pos - cam_pos
        z_scaled = np.array([z_raw[0], z_raw[1], z_raw[2] * cam_lookat[2]])
        z = normalize(z_scaled)
        y_temp = np.array([0.0, 1.0, 0.0])
        x = normalize(cross(y_temp, z))
        y = normalize(cross(z, x))
        R_view = np.zeros((4, 4))
        R_view[0, :3] = x
        R_view[0, 3] = -np.dot(x, cam_pos)
        R_view[1, :3] = y
        R_view[1, 3] = -np.dot(y, cam_pos)
        R_view[2, :3] = z
        R_view[2, 3] = -np.dot(z, cam_pos)
        self.M_ext = R_view @ self.M_ext
```

**Parameters and Typical Values:**
- `size`: Translation magnitude. Value depends on scene scale [S1, unofficial].
- `angle_deg`: Rotation angle in degrees [S1, unofficial].
- `cam_lookat`: A vector used to scale the Z component of the aim direction. Typical value might be $[0, 0, -1]$ or similar, but the source does not specify a default [S1, unofficial].

**Edge Cases and Pitfalls:**
1. **Affine Breakage:** The `rotate_aim_pos_world` method constructs a view matrix with a last row of $[0, 0, 0, 0]$ instead of $[0, 0, 0, 1]$ [S1, unofficial].
2. **Direction Distortion:** The forward vector $z$ is scaled by `cam_lookat[2]` before normalization, modifying the viewing direction based on the Z-component of the lookat vector [S1, unofficial].
3. **Coordinate Convention:** The Y-rotation documentation specifies a non-standard axis convention (Z right, X bottom) [S1, unofficial].

## Subtopics

### Relative Camera Pose Transformation
A transformation process that treats a moving target object (e.g., a car) as static by setting its center as the coordinate system origin, allowing relative camera poses for the ego vehicle's cameras to be computed [S2, unofficial]. It is chosen when training NeRFs on dynamic scenes where the background is static but the ego-camera and target objects are moving, stabilizing the training by fixing the target [S2, unofficial]. The relative position $\hat{P}_i$ is computed as $\hat{P}_i = P_b P_i^{-1}$, where $P_b$ is the target object's pose and $P_i$ is the camera's pose [S2, unofficial]. The inverse of a pose matrix $P = \begin{bmatrix} R & T \\ 0^T & 1 \end{bmatrix}$ is calculated as $P^{-1} = \begin{bmatrix} -R^T & R^T T \\ 0^T & 1 \end{bmatrix}$ [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(1)$ per transformation step (matrix multiplication of 4x4 matrices) [G].
- Memory: $O(1)$, storing a single 4x4 matrix [G].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Linear scaling with the number of incremental updates [G].

**Strengths and Limitations:**
- **Strengths:** Simple interface for incremental updates; integrates with 3D object detection pipelines for relative pose estimation [S2, unofficial].
- **Limitations:** Contains implementation bugs (affine breakage, non-standard axis scaling) that may require correction for production use [S1, unofficial].

**When to use it and when not:**
- Use when implementing incremental camera updates for volume rendering ray generation as described in the source code [S1, unofficial].
- Do not use if strict adherence to standard affine transformation properties is required without post-processing the last row [S1, unofficial].
- Do not use if standard right-handed coordinate systems are required without modification [S1, unofficial].

## Background
CameraMover originates from an unofficial GitHub repository `Rintarooo/volume_rendering_plot` [S1, unofficial]. It is used in the context of volume rendering ray casting, specifically for generating ray directions and camera positions for plotting or rendering [S1, unofficial]. The relative camera pose transformation variant is described in the paper "S-NeRF: Neural Radiance Fields for Street Views" [S2, unofficial], which applies these transformations to street view data for training NeRFs.

## Sources
[S1] Rintarooo/volume_rendering_plot, https://github.com/Rintarooo/volume_rendering_plot, fetched 2026-10-26 (unofficial)
[S2] S-NeRF: Neural Radiance Fields for Street Views, https://doi.org/10.48550/arxiv.2303.00749, fetched 2026-10-29 (unofficial)
