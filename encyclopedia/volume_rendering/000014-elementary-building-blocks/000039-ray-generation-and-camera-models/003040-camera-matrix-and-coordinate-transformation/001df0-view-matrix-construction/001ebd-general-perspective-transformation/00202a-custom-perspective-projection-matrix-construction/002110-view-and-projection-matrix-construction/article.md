# View and Projection Matrix Construction

Also called: Camera Projection Setup, Camera Uniform and Matrix Setup, Camera and View-Projection Matrix Uniform, View-Projection Matrix Setup, View/Projection Matrix Construction

## Overview
This method constructs the view and projection matrices required to transform world-space coordinates into clip space for volume rendering and 3D Gaussian Splatting. It solves the problem of defining the camera's position, orientation, and field of view, and combining them into a single view-projection matrix for GPU consumption. It differs from simpler camera models by explicitly deriving the view matrix from a camera-to-world transformation and computing a perspective projection matrix that accounts for aspect ratio and field of view [S1, S2, unofficial]. It builds on [Custom Perspective Projection Matrix Construction](2175-custom-perspective-projection-matrix-construction.md).

## How it works
**Inputs:**
- Camera position (eye), target point, and up vector.
- Viewport width and height.
- Field of view (FOV) in degrees.
- Near and far clipping plane distances.

**Outputs:**
- View matrix ($V$).
- Projection matrix ($P$).
- View-projection matrix ($VP = P \times V$).
- Inverse view-projection matrix ($VP^{-1}$).
- Camera position in world space.
- Focal lengths ($f_x, f_y$) for shader use.

**Data Structures:**
The `CameraUniform` struct is used to pass data to the GPU. Its layout is defined as `#[repr(C)]` (C-compatible layout) [S2, unofficial].
- `view_proj`: 4x4 matrix of `f32` (16 floats).
- `inv_view_proj`: 4x4 matrix of `f32` (16 floats).
- `position`: 3 `f32` values (x, y, z).
- `_pad`: 1 `f32` for alignment.
Total size: 34 floats. Depending on alignment requirements (e.g., 16-byte alignment for buffers), the struct may be padded to 36 or 40 bytes [S2, unofficial].

**Steps:**

1. **Initialize Parameters:**
   Set default values if not provided:
   - Position: $(0, 5, 5)$ or $(16, 90, 90)$ depending on implementation [S4, S2, unofficial].
   - Target: $(0, 0, 0)$ or $(0, 25, 0)$ [S4, S2, unofficial].
   - Up: $(0, -1, 0)$ or $(0, 1, 0)$ [S4, S2, unofficial].
   - Near plane: $0.1$ [S4, S2, unofficial].
   - Far plane: $100.0$ or $2000.0$ [S4, S2, unofficial].
   - FOV: $45.0^\circ$ or $60^\circ$ [S4, S2, unofficial].

2. **Compute Aspect Ratio:**
   $$ \text{aspect} = \frac{\text{width}}{\text{height}} $$
   [S4, unofficial]

3. **Compute Tangents of Half-FOV:**
   Convert FOV from degrees to radians:
   $$ \text{fovRad} = \text{radians}(\text{fov}) $$
   [S4, unofficial]
   Compute horizontal tangent:
   $$ \tan(\text{fov}_x) = \tan\left(\frac{\text{fovRad}}{2.0}\right) $$
   [S1, unofficial]
   Compute vertical tangent:
   $$ \tan(\text{fov}_y) = \tan(\text{fov}_x) \times \text{aspect} $$
   [S1, unofficial]

4. **Construct View Matrix:**
   The view matrix transforms world coordinates to camera coordinates. It is typically constructed using `lookAt` or by inverting the camera's world transformation.
   Using `lookAt`:
   $$ V = \text{lookAt}(\text{eye}, \text{target}, \text{up}) $$
   [S4, unofficial]
   Alternatively, if the camera has a rotation matrix $R$ and position $\mathbf{p}$:
   $$ V = (T(\mathbf{p}) \times R)^{-1} = R^{-1} \times T(-\mathbf{p}) $$
   [S1, S5, unofficial]
   Note: Some implementations flip the Y and Z axes of the view and projection matrices by multiplying columns 1 and 2 by $-1.0$ to handle coordinate system differences (e.g., OpenGL to WGPU) [S1, unofficial].

5. **Construct Projection Matrix:**
   Using the computed tangents or FOV directly:
   $$ P = \text{perspective}(\text{fovRad}, \text{aspect}, \text{near}, \text{far}) $$
   [S4, unofficial]
   Or using the tangent values explicitly (if the library supports it):
   $$ P = \text{perspective}(\text{atan}(\tan(\text{fov}_y)) \times 2.0, \text{aspect}, \text{near}, \text{far}) $$
   [S1, unofficial]

6. **Compute View-Projection Matrix:**
   $$ VP = P \times V $$
   [S4, unofficial]

7. **Compute Inverse View-Projection Matrix:**
   $$ VP^{-1} = (P \times V)^{-1} $$
   [S2, unofficial]

8. **Compute Focal Lengths (for shaders):**
   $$ f_y = \frac{\text{height}}{2.0 \times \tan(\text{fovRad} / 2.0)} $$
   $$ f_x = f_y $$
   [S4, unofficial]

9. **Update Camera Uniform:**
   Populate the `CameraUniform` struct with $VP$, $VP^{-1}$, and the camera position.
   [S2, unofficial]

10. **Upload to GPU:**
    Write the `CameraUniform` to a uniform buffer bound to the shader.
    [S2, S3, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def construct_camera_matrices(eye, target, up, width, height, fov_deg, near, far):
    """
    Constructs view, projection, and view-projection matrices.
    
    Args:
        eye: (x, y, z) camera position.
        target: (x, y, z) camera target.
        up: (x, y, z) up vector.
        width: int, viewport width.
        height: int, viewport height.
        fov_deg: float, field of view in degrees.
        near: float, near clipping plane.
        far: float, far clipping plane.
        
    Returns:
        view: 4x4 numpy array.
        proj: 4x4 numpy array.
        view_proj: 4x4 numpy array.
        inv_view_proj: 4x4 numpy array.
        fx: float, focal length x.
        fy: float, focal length y.
    """
    # 1. Aspect Ratio
    aspect = width / height
    
    # 2. FOV in radians
    fov_rad = math.radians(fov_deg)
    
    # 3. Tangents
    tan_fov_x = math.tan(fov_rad / 2.0)
    tan_fov_y = tan_fov_x * aspect
    
    # 4. View Matrix (LookAt)
    # Compute forward, right, and up vectors for camera basis
    forward = np.array(target) - np.array(eye)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array(up))
    right = right / np.linalg.norm(right)
    up_vec = np.cross(right, forward)
    
    # View matrix is the inverse of the camera's world transform
    # World transform columns are right, up, -forward, position
    # Inverse is transpose of rotation part and translation of -R^T * t
    view = np.eye(4)
    view[0, 0] = right[0]
    view[0, 1] = right[1]
    view[0, 2] = right[2]
    view[1, 0] = up_vec[0]
    view[1, 1] = up_vec[1]
    view[1, 2] = up_vec[2]
    view[2, 0] = -forward[0]
    view[2, 1] = -forward[1]
    view[2, 2] = -forward[2]
    
    view[3, 0] = -np.dot(right, eye)
    view[3, 1] = -np.dot(up_vec, eye)
    view[3, 2] = np.dot(forward, eye)
    
    # 5. Projection Matrix
    # Using standard perspective formula derived from tan_fov_y
    # P[1,1] = 1 / tan(fov_y/2) = cot(fov_y/2)
    # P[0,0] = 1 / (tan(fov_x/2) * aspect) = cot(fov_x/2) / aspect
    # However, standard glm::perspective uses fov_y and aspect.
    # P[1,1] = 1.0 / tan(fov_rad / 2.0)
    # P[0,0] = 1.0 / (tan(fov_rad / 2.0) * aspect)
    
    proj = np.zeros((4, 4))
    proj[0, 0] = 1.0 / (tan_fov_x * aspect)
    proj[1, 1] = 1.0 / tan_fov_x
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -1.0
    proj[3, 2] = -(2.0 * far * near) / (far - near)
    proj[3, 3] = 0.0
    
    # 6. View-Projection Matrix
    view_proj = np.dot(proj, view)
    
    # 7. Inverse View-Projection Matrix
    inv_view_proj = np.linalg.inv(view_proj)
    
    # 8. Focal Lengths
    fy = height / (2.0 * math.tan(fov_rad / 2.0))
    fx = fy
    
    return view, proj, view_proj, inv_view_proj, fx, fy
```

## Subtopics

### Lazy Camera Matrix Update
This variant computes view and projection matrices only when camera state changes, using dirty flags to avoid redundant matrix multiplications [S5, unofficial]. It differs from the standard approach by tracking `view_dirty` and `projection_dirty` flags. When the camera position or orientation changes, `view_dirty` is set. When the viewport resizes, `projection_dirty` is set. The matrices are computed only when requested and the respective flag is true [S5, unofficial]. The view matrix is computed as $V = R(\text{elevation}, \text{azimuth}) \cdot T(-\mathbf{p})$ [S5, unofficial]. A pitfall is that `fmodf` can return negative azimuth values, so $360.0$ is added if the azimuth is negative to keep it in $[0, 360)$ [S5, unofficial]. The maximum elevation is clamped to $85.0^\circ$ to prevent gimbal lock [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for matrix construction. Lazy update reduces this to $O(1)$ only when dirty, otherwise $O(1)$ for flag check.
- **Memory Complexity:** $O(1)$ for the `CameraUniform` struct (34-40 floats) [S2, unofficial].
- **Performance:** Minimal CPU cost. The main cost is the GPU buffer update, which is negligible if done every frame [S2, S3, unofficial]. Lazy update saves CPU cycles if the camera is static.
- **Strengths:** Simple to implement. Provides necessary matrices for standard rasterization and ray marching. Lazy update is efficient for static scenes.
- **Limitations:** Standard update every frame may be wasteful in static scenes. Coordinate system flips (Y/Z) are implementation-specific and can cause issues if not handled consistently [S1, unofficial].
- **When to use:** Standard for most real-time rendering. Lazy update for scenes with infrequent camera movement.

## Background
This method is fundamental to computer graphics, originating from the standard graphics pipeline. It is widely used in volume rendering, 3D Gaussian Splatting, and general 3D rendering. Implementations vary by graphics API (OpenGL, Vulkan, WGPU) and coordinate system conventions [S1, S2, S3, S4, S5, unofficial].

## Sources
[S1] Show HN: 3DGS.cpp – performant, cross platform Gaussian Splatting with Vulkan, https://github.com/shg8/3DGS.cpp, fetched 2026-10-26 (unofficial)
[S2] scarlyle0/voxel-compare, https://github.com/scarlyle0/voxel-compare, fetched 2026-10-27 (unofficial)
[S3] statusfailed/wgpu-voxel-terrain, https://github.com/statusfailed/wgpu-voxel-terrain, fetched 2026-10-27 (unofficial)
[S4] liaozhangsheng/gsplat-opengl, https://github.com/liaozhangsheng/gsplat-opengl, fetched 2026-10-28 (unofficial)
[S5] jshrake/lexov, https://github.com/jshrake/lexov, fetched 2026-10-27 (unofficial)
