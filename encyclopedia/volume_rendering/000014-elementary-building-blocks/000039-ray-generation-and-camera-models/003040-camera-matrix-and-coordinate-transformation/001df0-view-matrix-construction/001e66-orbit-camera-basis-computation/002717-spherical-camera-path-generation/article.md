# Spherical Camera Path Generation

Also called: 360° Orbit Path, Circular Orbit Camera, Circular Camera Path Setup, Spherical Camera Pose Generation

## Overview
Spherical Camera Path Generation computes a sequence of equidistant camera poses along a circular or spherical arc around a central target (typically the origin) for volume rendering or NeRF training [S1, unofficial][S4, unofficial][S5, unofficial]. It solves the problem of generating consistent, smooth orbital viewpoints for 360° video rendering or multi-view projection sampling [S1, unofficial][S4, unofficial]. Unlike general orbit controls that allow interactive yaw/pitch adjustments [Orbit Camera Controls](3262-orbit-camera-controls.md), this method produces a fixed, pre-computed trajectory of camera-to-world matrices, often constrained by specific angular bounds and a fixed radius [S1, unofficial][S5, unofficial]. It builds on [Orbit Camera Basis Computation](1749-orbit-camera-basis-computation.md) for basis vector derivation, and differs from [Arcball Camera View & Projection Matrix Computation](2210-arcball-camera-view-projection-matrix-computation.md) and [Camera Look-at Computation via Rotation](2696-camera-look-at-computation-via-rotation.md) by explicitly parameterizing a full orbital sweep rather than a single view or arcball interaction.

## How it works
**Inputs:**
- `radius`: Distance from the camera origin to the target center (default 4.0) [S4, unofficial][S5, unofficial].
- `n_frames`: Number of poses to generate (default 120) [S4, unofficial].
- `angle_range`: Tuple `(phi_min, phi_max)` defining the azimuthal sweep in degrees (default `(0, 360)`) [S1, unofficial].
- `theta`: Polar angle (inclination) in radians or degrees, often fixed or derived from data bounds (e.g., `theta_mean`) [S1, unofficial][S5, unofficial].
- `phi`: Polar angle offset, often fixed (e.g., -30° or -36°) [S5, unofficial].
- `center`: Optional center of the orbit (default `[0, 0, 0]`) [S6, unofficial].
- `swap_angles`: Boolean flag to swap angle and theta in coordinate conversion (default `False`) [S1, unofficial].

**Outputs:**
- A tensor or list of $N$ camera-to-world (c2w) matrices, typically shape $[N, 4, 4]$ [S1, unofficial][S4, unofficial][S6, unofficial].

**Data Structures:**
- **Pose Matrix (c2w):** A 4x4 homogeneous transformation matrix [S4, unofficial].
  - Columns 0-2: Right, Up, and -Forward vectors (basis vectors) [S4, unofficial].
  - Column 3: Camera position (origin) [S4, unofficial].
  - Row 3: Implicitly `[0, 0, 0, 1]` for homogeneous coordinates [G].

**Steps:**
1. **Initialize Parameters:** Determine `radius`, `n_frames`, and angular bounds [S4, unofficial][S5, unofficial]. If `theta` is not provided, derive it from data volume bounds (`vmin`, `vmax`) converted to radians via `to_theta`/`to_phi` [S1, unofficial]. Compute `theta_mean` as the midpoint of the theta range. Clamp `theta` and angular steps to a minimum of 0.1 to avoid degenerate polar configurations [S1, unofficial].
2. **Compute Angles:** For each frame $i$ from $0$ to $n\_frames - 1$, calculate the azimuthal angle $\alpha_i$ within `angle_range` (e.g., $\alpha_i = \text{angle\_range}[0] + \frac{2\pi i}{n\_frames}$) [S4, unofficial]. Fix the polar angle $\theta$ (or $\phi$) as specified [S1, unofficial][S5, unofficial].
3. **Calculate Camera Position:** Convert spherical coordinates to Cartesian location using `polar_to_cartesian(radius, angle, theta, deg=True)` [S1, unofficial]. For a standard orbit in the XZ plane with Y up: $x = \text{radius} \cdot \cos(\alpha_i)$, $z = \text{radius} \cdot \sin(\alpha_i)$, and $y$ is fixed or tilted (e.g., $y = \text{radius} \cdot 0.3$) [S4, unofficial]. Alternatively, compose transformations: $\text{c2w} = \text{rot}_\theta(\theta) \cdot \text{rot}_\phi(\phi) \cdot \text{trans}_t(\text{radius})$ [G].
4. **Compute Camera Basis:** Calculate the forward vector pointing to the fixed target (origin): $\mathbf{f} = -\text{origin} / \|\text{origin}\|$ [S4, unofficial]. Calculate the right vector: $\mathbf{r} = \text{normalize}(\text{cross}(\mathbf{f}, [0, 1, 0]))$ [S4, unofficial]. Calculate the up vector: $\mathbf{u} = \text{cross}(\mathbf{r}, \mathbf{f})$ [S4, unofficial].
5. **Construct c2w Matrix:** Assemble the 4x4 matrix: $\text{c2w}[:3, 0] = \mathbf{r}$, $\text{c2w}[:3, 1] = \mathbf{u}$, $\text{c2w}[:3, 2] = -\mathbf{f}$, $\text{c2w}[:3, 3] = \text{origin}$ [S4, unofficial]. If the rendering engine uses a different convention, apply a coordinate system flip matrix: $\text{c2w} = \begin{bmatrix} -1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix} \cdot \text{c2w}$ [G].
6. **Store Pose:** Append the final $\text{c2w}$ matrix to the output list [G].
7. **Return:** Stack all poses into a tensor of shape $[n\_frames, 4, 4]$ [S1, unofficial][S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def generate_spherical_camera_path(
    n_frames: int = 120,
    radius: float = 4.0,
    center: list = [0.0, 0.0, 0.0],
    phi: float = 0.0,
    angle_range: tuple = (0.0, 2 * math.pi),
    flip_coords: bool = False
) -> np.ndarray:
    """
    Generate a sequence of camera-to-world matrices for a spherical orbit.
    
    Args:
        n_frames: Number of poses.
        radius: Distance from center.
        center: Orbit center [x, y, z].
        phi: Fixed polar angle offset (radians).
        angle_range: (start_azimuth, end_azimuth) in radians.
        flip_coords: If True, apply coordinate system flip matrix.
        
    Returns:
        np.ndarray of shape (n_frames, 4, 4)
    """
    poses = []
    start_az, end_az = angle_range
    angles = np.linspace(start_az, end_az, n_frames, endpoint=False)
    
    # Coordinate flip matrix for aligning Y-up/Z-back to other conventions [G]
    flip_matrix = np.array([
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])

    for az in angles:
        # 1. Calculate Position [S4, unofficial]
        x = radius * math.cos(az)
        z = radius * math.sin(az)
        y = 0.0
        
        # Apply polar tilt (phi) if needed [S5, unofficial]
        if phi != 0.0:
            y = radius * math.sin(phi)
            r_xy = radius * math.cos(phi)
            x = r_xy * math.cos(az)
            z = r_xy * math.sin(az)
        
        cam_pos = np.array([x, y, z]) + np.array(center)
        
        # 2. Compute Basis [S4, unofficial]
        target = np.array(center)
        target_norm = np.linalg.norm(target)
        if target_norm < 1e-6:
            forward = np.array([0.0, 0.0, -1.0]) # Fallback for degenerate target [G]
        else:
            forward = -target / target_norm
            
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, world_up)
        right_norm = np.linalg.norm(right)
        if right_norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0]) # Fallback for parallel vectors [G]
        else:
            right = right / right_norm
            
        up = np.cross(right, forward)
        
        # 3. Construct c2w [S4, unofficial]
        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -forward
        c2w[:3, 3] = cam_pos
        
        # 4. Apply Flip if needed [G]
        if flip_coords:
            c2w = flip_matrix @ c2w
            
        poses.append(c2w)
        
    return np.stack(poses, axis=0)
```

**Edge Cases and Pitfalls:**
- **Polar Singularity:** If the camera looks directly up or down (Forward parallel to World Up), the Right vector calculation via cross product becomes zero [G].
- **Coordinate Conventions:** Rendering engines differ (OpenGL vs. DirectX, Y-up vs. Z-up) [G].
- **Degenerate Angles:** Clamping minimum angular steps to 0.1 prevents numerical instability in polar configurations [S1, unofficial].

## Subtopics

### Circular Sensor Array Initialization
Generates a set of perspective camera sensors arranged uniformly in a circle for Mitsuba 3 rendering [S6, unofficial]. It differs from standard pose generation by instantiating full sensor objects (with film, FOV, and filters) rather than just matrices [S6, unofficial].
- **Definition:** Programmatically creates `num_sensors` perspective sensors in a circle around a center point [S6, unofficial].
- **Steps:**
  1. Initialize empty sensor list [S6, unofficial].
  2. Loop $i$ from $0$ to $num\_sensors - 1$ [S6, unofficial].
  3. Calculate angle $\theta_i = \frac{360.0}{num\_sensors} \cdot i$ [S6, unofficial].
  4. Construct 4x4 transform: Translate by `center`, Rotate Y by $\theta_i$, Look-at target `[0,0,0]` from `[0,0,radius]` with Up `[0,1,0]` [S6, unofficial].
  5. Instantiate `perspective` sensor with transform, FOV, and `hdrfilm` (resolution `render_res`, box filter, `rgba` format) [S6, unofficial].
  6. Append to list and return [S6, unofficial].
- **Parameters:** `num_sensors` (int), `render_res` (int, default 256), `fov` (float, default 45.0), `center` (list, default `[0,0,0]`), `radius` (float, default 1.3) [S6, unofficial].

### Inverse-Sphere Warping
A space-warping technique for omnidirectional scenes that maps an infinitely large space to a bounded sphere by sphere inversion transformation [S7]. It assumes special camera trajectory patterns and cannot handle arbitrary ones [S7].

## Operating characteristics
Time and memory complexity: Not given in the sources.
Measured performance with hardware, resolution and scene: Not given in the sources.
Scaling: Not given in the sources.
Strengths and limitations: Not given in the sources.
When to use it and when not: Not given in the sources.

## Background
The method originates from the need to generate training data for Neural Radiance Fields (NeRF) and other volume rendering techniques, which require multiple views of a scene [S1, unofficial][S4, unofficial]. Early implementations used simple circular orbits around the origin [S4, unofficial]. Variants emerged to support specific rendering engines (e.g., Mitsuba 3 sensor arrays) [S6, unofficial] and to handle coordinate system conversions between different graphics APIs [G].

## Sources
[S1] sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, https://github.com/sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, fetched 2026-10-26 (unofficial)
[S2] Rintarooo/volume_rendering_plot, https://github.com/Rintarooo/volume_rendering_plot, fetched 2026-10-26 (unofficial)
[S3] kwea123/nerf_pl, https://github.com/kwea123/nerf_pl, fetched 2026-10-26 (unofficial)
[S4] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S5] jibo27/3DGS_Hierarchical_Training, https://github.com/jibo27/3DGS_Hierarchical_Training, fetched 2026-10-27 (unofficial)
[S6] JackZhouSz/tlir, https://github.com/JackZhouSz/tlir, fetched 2026-10-27 (unofficial)
[S7] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
