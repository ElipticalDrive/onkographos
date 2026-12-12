# Orbit Camera Path Generation

Also called: Camera Orbit Animation, Camera Orbit Generation, Circular Camera Path, Orbit Camera Trajectory Generation, Rotating Mesh Video Rendering, Rotation animation camera setup, Turntable Mode

## Overview
Orbit Camera Path Generation creates a sequence of camera poses by rotating the camera position around a fixed focal point (center) along a circular or spherical trajectory, maintaining a constant look-at direction toward the center [S2, S4, S5, unofficial]. It solves the problem of generating smooth, continuous turntable animations for 3D scene visualization and 3D reconstruction data collection [S1, S2, unofficial]. It is distinguished from [Spiral Camera Path Generation](1635-spiral-camera-path-generation.md) by its constant radius and lack of vertical translation, and from [Elliptical Camera Path Generation](7627-elliptical-camera-path-generation.md) by its uniform circular geometry rather than varying axes [S4, S5, unofficial].

## How it works
**Inputs:**
- `center`: 3D vector $\mathbf{c} \in \mathbb{R}^3$, the focal point of the orbit [S4, S5, unofficial].
- `radius`: float $r > 0$, the distance from the center to the camera [S4, S5, unofficial].
- `num_frames`: int $N$, the number of poses to generate [S2, S4, S5, unofficial].
- `elevation`: float $h$ or range $[h_{min}, h_{max}]$, the vertical offset or sinusoidal height variation [S4, S5, unofficial].
- `up_vector`: 3D vector $\mathbf{u}$, typically $(0,0,1)$ or $(0,1,0)$, defining the vertical axis of the camera orientation [S1, S4, unofficial].
- `intrinsics`: Camera intrinsic parameters (focal lengths $f_x, f_y$, principal point $c_x, c_y$) [S4, S5, unofficial].

**Outputs:**
- A list of $N$ camera poses, each consisting of a position $\mathbf{p}_i$, orientation matrix $\mathbf{R}_i$, and translation $\mathbf{t}_i$, or a sequence of rendered images [S2, S4, unofficial].

**Data Structures:**
- `Pose`: A structure containing:
  - `position`: `float[3]`
  - `rotation`: `float[3][3]` (3x3 matrix)
  - `intrinsics`: `float[3][3]` (3x3 matrix) [S4, unofficial]

**Steps:**

1. **Initialize Parameters**: Set $\theta_{step} = \frac{2\pi}{N}$ [S4, S5, unofficial].
2. **Loop over Frames**: For $i$ from $0$ to $N-1$:
   a. **Calculate Angle**: Compute the azimuth angle $\theta_i = i \cdot \theta_{step}$ [S4, S5, unofficial].
   b. **Calculate Height**:
      - If constant elevation $h$: $y_i = h$ [S5, unofficial].
      - If sinusoidal height range $[h_{min}, h_{max}]$:
        $$ \phi_i = h_{min} + \frac{h_{max} - h_{min}}{2} \left( 1 + \sin\left( \frac{i}{N} \cdot 2\pi \right) \right) $$
        [S4, unofficial]
   c. **Calculate Position**:
      - In the XY plane (Z-up):
        $$ x_i = center_x + r \cdot \cos(\theta_i) $$
        $$ y_i = \phi_i $$
        $$ z_i = center_z + r \cdot \sin(\theta_i) $$
        [S4, unofficial]
      - Or in XY plane with fixed Z elevation:
        $$ cam\_x = center.x + r \cdot \cos(\theta_i) $$
        $$ cam\_y = center.y + r \cdot \sin(\theta_i) $$
        $$ cam\_z = center.z + h $$
        [S5, unofficial]
   d. **Compute Look-At Direction**:
      $$ \mathbf{z}_{dir} = \mathbf{center} - \mathbf{p}_i $$
      [S4, S5, unofficial]
   e. **Construct Orientation**:
      - Normalize $\mathbf{z}_{dir}$: $\mathbf{z} = \frac{\mathbf{z}_{dir}}{\|\mathbf{z}_{dir}\|}$ [S4, unofficial].
      - Compute right vector $\mathbf{x}$: $\mathbf{x} = \frac{\mathbf{u} \times \mathbf{z}}{\|\mathbf{u} \times \mathbf{z}\|}$ [S4, unofficial].
      - Compute up vector $\mathbf{y}$: $\mathbf{y} = \mathbf{z} \times \mathbf{x}$ [S4, unofficial].
      - Form rotation matrix $\mathbf{R}_i = [\mathbf{x} | \mathbf{y} | \mathbf{z}]^T$ (rows are basis vectors) [S4, unofficial].
   f. **Compute Translation**:
      $$ \mathbf{t}_i = -\mathbf{R}_i \mathbf{p}_i $$
      [S4, unofficial]
   g. **Store Pose**: Save $(\mathbf{p}_i, \mathbf{R}_i, \mathbf{t}_i)$ [S4, unofficial].

3. **Render (Optional)**: For each pose, render the scene and save the image [S2, S6, unofficial].
4. **Post-process (Optional)**: Concatenate frames into a video using tools like ffmpeg [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_orbit_path(center, radius, num_frames, height_range=None, up_vector=None):
    """
    Generate an orbit camera path.
    
    Args:
        center: np.ndarray, shape (3,), focal point.
        radius: float, distance from center.
        num_frames: int, number of poses.
        height_range: tuple (min, max) for sinusoidal height, or None for constant.
        up_vector: np.ndarray, shape (3,), camera up vector.
        
    Returns:
        poses: list of dicts with 'position', 'rotation', 'translation'.
    """
    if up_vector is None:
        up_vector = np.array([0.0, 0.0, 1.0])
    
    poses = []
    step = 2.0 * np.pi / num_frames
    
    for i in range(num_frames):
        theta = i * step
        
        # Calculate height
        if height_range is not None:
            h_min, h_max = height_range
            # Sinusoidal variation as per [S4, unofficial]
            # Note: [S4, unofficial] uses sin(i/num_views * pi * 2) which is sin(theta)
            phi = h_min + (h_max - h_min) * 0.5 * (1.0 + np.sin(theta))
        else:
            # Default constant elevation if not specified, assume 0 or center.z
            phi = 0.0
            
        # Calculate position
        # Assuming orbit in XZ plane with Y as vertical axis if up is (0,1,0)
        # Or XZ plane with Z as vertical if up is (0,0,1). 
        # [S4, unofficial] uses X, Y, Z mapping: x=cos, y=height, z=sin. This implies orbit in XZ plane, Y is up.
        # [S5, unofficial] uses x=cos, y=sin, z=elevation. This implies orbit in XY plane, Z is up.
        # We follow [S4, unofficial] structure for general 3D:
        pos_x = center[0] + radius * np.cos(theta)
        pos_y = center[1] + phi
        pos_z = center[2] + radius * np.sin(theta)
        
        position = np.array([pos_x, pos_y, pos_z])
        
        # Calculate look-at direction
        z_dir = center - position
        z_dir = z_dir / (np.linalg.norm(z_dir) + 1e-8)
        
        # Calculate right vector (x_axis)
        # Cross product of up and z_dir
        x_dir = np.cross(up_vector, z_dir)
        x_dir = x_dir / (np.linalg.norm(x_dir) + 1e-8)
        
        # Calculate true up vector (y_axis)
        y_dir = np.cross(z_dir, x_dir)
        
        # Construct rotation matrix (R transforms world to camera)
        # R = [x_dir, y_dir, z_dir]^T
        rotation = np.stack([x_dir, y_dir, z_dir], axis=0)
        
        # Calculate translation
        translation = -rotation @ position
        
        poses.append({
            'position': position,
            'rotation': rotation,
            'translation': translation
        })
        
    return poses
```

**Parameters with Typical Values:**
- `num_frames`: 36 [S2, S5, unofficial], 360 [S1, S2, unofficial].
- `radius`: 3.0 [S4, unofficial].
- `height_range`: (-1.5, 1.5) [S4, unofficial].
- `elevation_angle`: 0.3 rad [S5, unofficial].
- `frame_resolution`: [1000, 800] [S2, unofficial], [1280, 720] [S4, unofficial].

**Edge Cases and Pitfalls:**
- If the scene is empty or the center is undefined, the function should return early to prevent division by zero or invalid camera setup [S5, unofficial].
- Precision issues may arise if the camera is exactly at the center (radius=0), causing undefined orientation [G].
- When using sinusoidal height, ensure the range is symmetric or handled correctly to avoid discontinuities at the loop closure [S4, unofficial].

## Subtopics

### [IM-3D](8092-im-3d.md)
IM-3D is a 3D reconstruction method that fine-tunes an image-to-video model based on Emu to generate a turn-table style video rotating around an object, which is subsequently used as input for 3D Gaussian Splatting (3DGS) reconstruction. It builds on [Orbit Camera Path Generation](7811-orbit-camera-path-generation.md) by generating the orbiting frames via a learned video model rather than explicit camera trajectory sampling.

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of frames, as each frame requires constant-time trigonometric calculations and matrix operations [S4, S5, unofficial].
- **Memory Complexity**: $O(N)$ to store the sequence of poses or rendered images [S2, S4, unofficial].
- **Performance**: Rendering time depends on the scene complexity and resolution. For simple scenes, 36 frames can be rendered in seconds [S2, unofficial]. For high-resolution (1920x1080) or complex volume rendering, it may take minutes [S1, unofficial].
- **Strengths**: Simple to implement, produces smooth and predictable rotations, ideal for object-centric visualization and turntable animations [S2, S5, unofficial].
- **Limitations**: Does not account for scene geometry or occlusions, which may result in views where the object is partially obscured or not visible [G]. Not suitable for large-scale scene exploration where camera distance needs to vary [S5, unofficial].
- **When to Use**: Object visualization, 3D reconstruction data collection for single-object scenes, turntable animations [S1, S2, S5, unofficial].
- **When Not to Use**: Large-scale scenes, scenes with significant depth variation requiring dynamic focal length adjustments, or when non-circular trajectories are needed [S5, S6, unofficial].

## Background
Orbit camera paths are a fundamental technique in 3D visualization, originating from early computer graphics applications for rotating objects for inspection [S2, unofficial]. They are widely used in scientific visualization (e.g., ParaView) for animating vector fields and isosurfaces [S2, unofficial], in voxel art viewers (e.g., MagicaVoxel) for turntable animations [S3], and in modern 3D reconstruction pipelines (e.g., IM-3D, Stable Diffusion Fusion) for generating training data for neural radiance fields or 3D Gaussian Splatting [S1, S4, unofficial]. The method is often implemented using standard graphics APIs (VTK, OpenGL) or Python libraries (NumPy, PyTorch) [S2, S4, S6, unofficial].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] cjcamp16/sciviz-paraview, https://github.com/cjcamp16/sciviz-paraview, fetched 2026-10-26 (unofficial)
[S3] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
[S4] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
[S5] nath54/NaxelEditor, https://github.com/nath54/NaxelEditor, fetched 2026-10-27 (unofficial)
[S6] Volume Renderer with VTK - yuta-hi, https://github.com/yuta-hi/volume-renderer, fetched 2026-10-29 (unofficial)
