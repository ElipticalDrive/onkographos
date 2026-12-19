# Orbit Camera Path Generation

Also called: Camera Orbit Animation, Camera Orbit Generation, Circular Camera Path, Orbit Camera Trajectory Generation, Rotating Mesh Video Rendering, Rotation animation camera setup, Turntable Mode

## Overview
Orbit Camera Path Generation creates a sequence of camera poses by rotating a viewpoint around a fixed focal point (center) along a circular trajectory, maintaining a constant look-at direction toward that center [S2, S4, S5, unofficial]. It solves the problem of generating consistent, smooth turntable visualizations for 3D objects or volumetric data, commonly used for inspection, animation, and training data generation for 3D reconstruction [S2, S4, unofficial]. It is distinguished from [Spiral Camera Path Generation](1635-spiral-camera-path-generation.md) by its constant radius and from [Elliptical Camera Path Generation](7627-elliptical-camera-path-generation.md) by its uniform circular cross-section, offering the simplest parametric trajectory with minimal parameter tuning [G].

## How it works
**Inputs:**
- `center`: 3D vector $(C_x, C_y, C_z)$ defining the focal point [S4, S5, unofficial].
- `radius`: Scalar distance from `center` to the camera [S4, S5, unofficial].
- `num_frames`: Integer count of frames to generate [S2, S4, S5, unofficial].
- `elevation`: Fixed vertical height offset or sinusoidal height range determining the camera's vertical position relative to the orbital plane [S4, S5, unofficial].
- `intrinsics`: Camera intrinsic parameters (focal length $f_x, f_y$, principal point $c_x, c_y$) [S4, unofficial].
- `up_vector`: 3D vector defining the camera's local up direction (default $(0,0,1)$ or $(0,1,0)$ depending on coordinate system) [S1, S4, unofficial].

**Outputs:**
- A list of $N$ camera poses, each defined by position $P_i$, orientation (rotation matrix $R_i$), and intrinsics [S4, unofficial].
- Optionally, a sequence of rendered images corresponding to these poses [S2, unofficial][S3].

**Data Structures:**
- `CameraPose`: Struct containing:
  - `position`: `float[3]`
  - `look_at`: `float[3]` (constant, equal to `center`)
  - `up`: `float[3]`
  - `intrinsics`: `float[3]` ($f_x, f_y, \text{aspect}$ or full $3\times3$ matrix)

**Steps:**

1. **Initialize Parameters:** Set `center`, `radius`, `num_frames`, and `elevation` [S5, unofficial].
2. **Iterate Frames:** For each frame index $i$ from $0$ to $num\_frames - 1$:
   a. **Calculate Azimuth Angle:** Compute the angular position in the orbital plane:
      $$ \theta_i = \frac{2\pi \cdot i}{num\_frames} $$
      [S4, S5, unofficial]
   b. **Calculate Elevation:** If sinusoidal height variation is desired, compute:
      $$ \phi_i = \phi_{min} + (\phi_{max} - \phi_{min}) \cdot \left( \frac{1}{2} + \frac{1}{2} \sin\left( \frac{2\pi \cdot i}{num\_frames} \right) \right) $$
      Otherwise, use a constant elevation height $h$ [S4, S5, unofficial].
   c. **Compute Camera Position:**
      Using spherical coordinates centered at `center`:
      $$ x_i = C_x + \text{radius} \cdot \cos(\theta_i) $$
      $$ y_i = C_y + \text{radius} \cdot \sin(\theta_i) $$
      $$ z_i = C_z + \phi_i $$
      [S4, S5, unofficial]
      *Note: Coordinate system assumptions vary. Source [S5, unofficial] uses $z$ as the vertical axis for elevation, while [S4, unofficial] uses $y$ as vertical. The implementer must align with the scene's coordinate system [S4, S5, unofficial].*
   d. **Compute Orientation:**
      The camera looks at `center`. The view direction vector is:
      $$ \vec{v} = \text{center} - P_i $$
      Normalize $\vec{v}$ to get the camera's local axis [G].
      Construct the rotation matrix $R_i$ using the `up_vector` to resolve ambiguity:
      $$ \vec{z}_{cam} = \frac{\vec{v}}{\|\vec{v}\|} $$
      $$ \vec{x}_{cam} = \frac{\text{up\_vector} \times \vec{z}_{cam}}{\|\text{up\_vector} \times \vec{z}_{cam}\|} $$
      $$ \vec{y}_{cam} = \vec{z}_{cam} \times \vec{x}_{cam} $$
      $$ R_i = \begin{bmatrix} \vec{x}_{cam} & \vec{y}_{cam} & \vec{z}_{cam} \end{bmatrix}^T $$
      [S4, unofficial]
   e. **Store Pose:** Save $(P_i, R_i, \text{intrinsics})$ [S4, unofficial].
3. **Render (Optional):** For each pose, render the scene and save the image [S2, unofficial][S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_orbit_camera_path(center, radius, num_frames, elevation_height=0.0, 
                               up_vector=np.array([0.0, 0.0, 1.0]), 
                               intrinsics=None):
    """
    Generate a list of camera poses for an orbit around a center point.
    Assumes Z-up coordinate system (matches [S5, unofficial]). Swap Y/Z for Y-up.
    """
    poses = []
    center = np.asarray(center, dtype=np.float64)
    up_vector = np.asarray(up_vector, dtype=np.float64)
    
    for i in range(num_frames):
        # 1. Azimuth
        theta = 2.0 * np.pi * i / num_frames
        
        # 2. Elevation (constant height for this implementation)
        phi = elevation_height
        
        # 3. Position (Spherical to Cartesian, Z-up)
        pos = np.array([
            center[0] + radius * np.cos(theta),
            center[1] + radius * np.sin(theta),
            center[2] + phi
        ])
        
        # 4. Orientation
        # View direction: from camera to center
        view_dir = center - pos
        view_dir = view_dir / np.linalg.norm(view_dir)
        
        # Right vector (X axis of camera)
        right = np.cross(up_vector, view_dir)
        right_norm = np.linalg.norm(right)
        
        # Guard against pole singularities where up_vector is parallel to view_dir [G]
        if right_norm < 1e-8:
            if abs(view_dir[0]) < 0.9:
                right = np.array([1.0, 0.0, 0.0])
            else:
                right = np.array([0.0, 1.0, 0.0])
            right = right / np.linalg.norm(right)
        else:
            right = right / right_norm
            
        # Up vector of camera (Y axis)
        cam_up = np.cross(view_dir, right)
        
        # Rotation matrix: rows are right, up, -view (standard OpenGL convention)
        R = np.vstack([right, cam_up, -view_dir])
        
        poses.append({
            'position': pos,
            'rotation': R,
            'intrinsics': intrinsics
        })
        
    return poses
```

**Parameters with Typical Values:**
- `num_frames`: 36 to 360 [S2, S4, S5, unofficial].
- `radius`: 3.0 units (scene-dependent) [S4, unofficial].
- `elevation_angle`: 0.0 rad (equatorial) or 0.3 rad [S5, unofficial].
- `frame_resolution`: 1000x800 [S2, unofficial].
- `rotate_axis`: 0 (Elevation), 1 (Roll), 2 (Azimuth) in some VTK-based implementations [S6, unofficial].

**Edge Cases and Pitfalls:**
- **Pole Singularities:** If `elevation_angle` approaches $\pm \pi/2$, the `up_vector` may become parallel to the `view_dir`, causing the cross product for the right vector to vanish [G]. Guard against this by checking the norm of the cross product and falling back to a default basis [G].
- **Empty Scene:** If the scene data is empty, return early to prevent invalid camera setup or division by zero [S5, unofficial].
- **Coordinate System Mismatch:** Sources differ on which axis is "up" (Y vs Z) [S4, S5, unofficial]. The implementer must ensure the spherical coordinate mapping matches the scene's coordinate system [S4, S5, unofficial].
- **Motion Blur:** When rendering, motion blur may be enabled, requiring sub-frame sampling or specific renderer settings (e.g., MagicaVoxel Turntable Mode) [S3].

## Subtopics

### [IM-3D](8092-im-3d.md)
A method that generates turntable-style videos using a learned image-to-video model (Emu) instead of explicit geometric sampling, used for 3D Gaussian Splatting input. Choose when data-driven consistency is preferred over geometric precision.

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of frames, as each pose is computed in constant time [G].
- **Memory Complexity:** $O(N)$ to store the sequence of poses or rendered images [G].
- **Performance:** Not given in the sources.
- **Strengths:** Simple to implement, produces smooth and predictable rotation, ideal for symmetric objects or inspection [S2, S4, unofficial].
- **Limitations:** Does not account for occlusions or dynamic lighting changes due to camera position (unless lighting is static or pre-baked) [G]. Not suitable for scenes where the camera must avoid obstacles or maintain a specific distance from varying surface depths (use Spiral or Elliptical instead) [S4, S5, unofficial].
- **When to Use:** Turntable animations, product visualization, training data for rotation-invariant models [S2, S4, unofficial].
- **When Not to Use:** Scenes with significant depth variation where a fixed radius would clip through geometry or lose detail [G].

## Background
Orbit camera paths are widely used in scientific visualization (e.g., ParaView, VTK) for inspecting volumetric data and vector fields [S2, S6, unofficial], and in 3D reconstruction pipelines (e.g., NeRF, 3DGS) to generate training views [S1, S4, unofficial]. The term "Turntable Mode" is often used in voxel editors like MagicaVoxel to describe this specific animation style [S3].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] cjcamp16/sciviz-paraview, https://github.com/cjcamp16/sciviz-paraview, fetched 2026-10-26 (unofficial)
[S3] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
[S4] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
[S5] nath54/NaxelEditor, https://github.com/nath54/NaxelEditor, fetched 2026-10-27 (unofficial)
[S6] Volume Renderer with VTK - yuta-hi, https://github.com/yuta-hi/volume-renderer, fetched 2026-10-29 (unofficial)
