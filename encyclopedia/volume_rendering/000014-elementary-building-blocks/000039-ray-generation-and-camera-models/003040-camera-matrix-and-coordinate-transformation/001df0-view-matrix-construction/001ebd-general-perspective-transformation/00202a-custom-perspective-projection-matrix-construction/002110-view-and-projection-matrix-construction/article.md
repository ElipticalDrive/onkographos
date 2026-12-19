# View and Projection Matrix Construction

Also called: Camera Projection Setup, Camera Uniform and Matrix Setup, Camera and View-Projection Matrix Uniform, View-Projection Matrix Setup, View/Projection Matrix Construction

## Overview
This method constructs the view and projection matrices required to transform world-space coordinates into clip space for volume rendering and 3D Gaussian Splatting [S4, S1, unofficial]. It solves the problem of defining the camera's position, orientation, and field of view, and combining them into a single view-projection matrix for GPU consumption [S4, S2, unofficial]. It differs from simpler camera models by explicitly deriving the view matrix from a camera-to-world transformation and computing a perspective projection matrix that accounts for aspect ratio and field of view [S1, S2, unofficial]. It builds on [Custom Perspective Projection Matrix Construction](2175-custom-perspective-projection-matrix-construction.md) [S4, unofficial].

## How it works
**Inputs:**
- Camera position (eye), target point, and up vector [S4, S2, unofficial].
- Viewport width and height [S4, unofficial].
- Field of view (FOV) in degrees [S4, S2, unofficial].
- Near and far clipping plane distances [S4, S2, unofficial].

**Outputs:**
- View matrix ($V$) [S4, S1, unofficial].
- Projection matrix ($P$) [S4, S1, unofficial].
- View-projection matrix ($VP = P \times V$) [S4, S2, unofficial].
- Inverse view-projection matrix ($VP^{-1}$) [S2, unofficial].
- Camera position in world space [S2, unofficial].
- Focal lengths ($f_x, f_y$) for shader use [S4, unofficial].

**Data Structures:**
The `CameraUniform` struct is used to pass data to the GPU [S2, unofficial]. Its layout is defined as `#[repr(C)]` (C-compatible layout) [S2, unofficial].
- `view_proj`: 4x4 matrix of `f32` (16 floats) [S2, unofficial].
- `inv_view_proj`: 4x4 matrix of `f32` (16 floats) [S2, unofficial].
- `position`: 3 `f32` values (x, y, z) [S2, unofficial].
- `_pad`: 1 `f32` for alignment [S2, unofficial].
Total size: 34 floats. Depending on alignment requirements, the struct may be padded to 36 or 40 bytes [S2, unofficial].

**Steps:**

1. **Initialize Parameters:**
   Set default values if not provided:
   - Position: $(0, 5, 5)$ [S4, unofficial] or $(16, 90, 90)$ [S2, unofficial].
   - Target: $(0, 0, 0)$ [S4, unofficial] or $(0, 25, 0)$ [S2, unofficial].
   - Up: $(0, -1, 0)$ [S4, unofficial] or $(0, 1, 0)$ [S2, unofficial].
   - Near plane: $0.1$ [S4, S2, unofficial].
   - Far plane: $100.0$ [S4, unofficial] or $2000.0$ [S2, unofficial].
   - FOV: $45.0^\circ$ [S4, unofficial] or $60^\circ$ [S2, unofficial].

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
   $$ \tan(\text{fov}_y) = \tan(\text{fov}_x) \times \frac{\text{height}}{\text{width}} $$
   [S1, unofficial]

4. **Construct View Matrix:**
   The view matrix transforms world coordinates to camera coordinates [G]. It is constructed using `lookAt(eye, target, up)` [S4, unofficial] or by inverting the camera's world transformation: $V = (T(\mathbf{p}) \times R)^{-1}$ [S1, unofficial]. Some implementations flip the Y and Z axes of the view and projection matrices by multiplying columns 1 and 2 by $-1.0$ to handle coordinate system differences (e.g., OpenGL to WGPU) [S1, unofficial].

5. **Construct Projection Matrix:**
   Using the FOV directly:
   $$ P = \text{perspective}(\text{fovRad}, \text{aspect}, \text{near}, \text{far}) $$
   [S4, unofficial]
   Or using the tangent values explicitly:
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
   Populate the `CameraUniform` struct with $VP$, $VP^{-1}$, and the camera position [S2, unofficial].

10. **Upload to GPU:**
    Write the `CameraUniform` to a uniform buffer bound to the shader [S2, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def construct_camera_matrices(eye, target, up, width, height, fov_deg, near, far):
    # 1. Aspect ratio
    aspect = width / height

    # 2. FOV in radians
    fov_rad = math.radians(fov_deg)

    # 3. Tangents
    tan_fov_x = math.tan(fov_rad / 2.0)
    tan_fov_y = tan_fov_x * (height / width)

    # 4. View Matrix (LookAt)
    forward = [target[i] - eye[i] for i in range(3)]
    f_len = math.sqrt(sum(v*v for v in forward))
    forward = [v/f_len for v in forward]
    right = [forward[1]*up[2] - forward[2]*up[1],
             forward[2]*up[0] - forward[0]*up[2],
             forward[0]*up[1] - forward[1]*up[0]]
    r_len = math.sqrt(sum(v*v for v in right))
    right = [v/r_len for v in right]
    cam_up = [right[1]*forward[2] - right[2]*forward[1],
              right[2]*forward[0] - right[0]*forward[2],
              right[0]*forward[1] - right[1]*forward[0]]

    view = [[right[0], right[1], right[2], 0],
            [cam_up[0], cam_up[1], cam_up[2], 0],
            [-forward[0], -forward[1], -forward[2], 0],
            [0, 0, 0, 1]]
    view[3][0] = -sum(right[i]*eye[i] for i in range(3))
    view[3][1] = -sum(cam_up[i]*eye[i] for i in range(3))
    view[3][2] = sum(forward[i]*eye[i] for i in range(3))

    # 5. Projection Matrix (Standard OpenGL-style, row-major for Python)
    proj = [[0,0,0,0], [0,0,0,0], [0,0,0,0], [0,0,0,0]]
    proj[0][0] = 1.0 / (tan_fov_x * aspect)
    proj[1][1] = 1.0 / tan_fov_y
    proj[2][2] = -(far + near) / (far - near)
    proj[2][3] = -1.0
    proj[3][2] = -(2.0 * far * near) / (far - near)

    # 6. Coordinate system flip (Y and Z axes) [S1, unofficial]
    for r in range(4):
        view[r][1] *= -1.0
        view[r][2] *= -1.0
        proj[r][1] *= -1.0
        proj[r][2] *= -1.0

    # 7. View-Projection Matrix
    def mat_mul(A, B):
        C = [[0]*4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    C[i][j] += A[i][k] * B[k][j]
        return C
    view_proj = mat_mul(proj, view)

    # 8. Inverse View-Projection Matrix [G]
    inv_view_proj = invert_4x4(view_proj)

    # 9. Focal Lengths
    fy = height / (2.0 * math.tan(fov_rad / 2.0))
    fx = fy

    return view, proj, view_proj, inv_view_proj, fx, fy

def invert_4x4(m):
    # Standard 4x4 matrix inversion [G]
    inv = [[0]*4 for _ in range(4)]
    inv[0][0] = m[1][1]*m[2][2]*m[3][3] - m[1][1]*m[2][3]*m[3][2] - m[1][2]*m[2][1]*m[3][3] + m[1][2]*m[2][3]*m[3][1] + m[1][3]*m[2][1]*m[3][2] - m[1][3]*m[2][2]*m[3][1]
    inv[0][1] = -m[0][1]*m[2][2]*m[3][3] + m[0][1]*m[2][3]*m[3][2] + m[0][2]*m[2][1]*m[3][3] - m[0][2]*m[2][3]*m[3][1] - m[0][3]*m[2][1]*m[3][2] + m[0][3]*m[2][2]*m[3][1]
    inv[0][2] = m[0][1]*m[1][2]*m[3][3] - m[0][1]*m[1][3]*m[3][2] - m[0][2]*m[1][1]*m[3][3] + m[0][2]*m[1][3]*m[3][1] + m[0][3]*m[1][1]*m[3][2] - m[0][3]*m[1][2]*m[3][1]
    inv[0][3] = -m[0][1]*m[1][2]*m[2][3] + m[0][1]*m[1][3]*m[2][2] + m[0][2]*m[1][1]*m[2][3] - m[0][2]*m[1][3]*m[2][1] - m[0][3]*m[1][1]*m[2][2] + m[0][3]*m[1][2]*m[2][1]
    inv[1][0] = -m[1][0]*m[2][2]*m[3][3] + m[1][0]*m[2][3]*m[3][2] + m[1][2]*m[2][0]*m[3][3] - m[1][2]*m[2][3]*m[3][0] - m[1][3]*m[2][0]*m[3][2] + m[1][3]*m[2][2]*m[3][0]
    inv[1][1] = m[0][0]*m[2][2]*m[3][3] - m[0][0]*m[2][3]*m[3][2] - m[0][2]*m[2][0]*m[3][3] + m[0][2]*m[2][3]*m[3][0] + m[0][3]*m[2][0]*m[3][2] - m[0][3]*m[2][2]*m[3][0]
    inv[1][2] = -m[0][0]*m[1][2]*m[3][3] + m[0][0]*m[1][3]*m[3][2] + m[0][2]*m[1][0]*m[3][3] - m[0][2]*m[1][3]*m[3][0] - m[0][3]*m[1][0]*m[3][2] + m[0][3]*m[1][2]*m[3][0]
    inv[1][3] = m[0][0]*m[1][2]*m[2][3] - m[0][0]*m[1][3]*m[2][2] - m[0][2]*m[1][0]*m[2][3] + m[0][2]*m[1][3]*m[2][0] + m[0][3]*m[1][0]*m[2][2] - m[0][3]*m[1][2]*m[2][0]
    inv[2][0] = m[1][0]*m[2][1]*m[3][3] - m[1][0]*m[2][3]*m[3][1] - m[1][1]*m[2][0]*m[3][3] + m[1][1]*m[2][3]*m[3][0] + m[1][3]*m[2][0]*m[3][1] - m[1][3]*m[2][1]*m[3][0]
    inv[2][1] = -m[0][0]*m[2][1]*m[3][3] + m[0][0]*m[2][3]*m[3][1] + m[0][1]*m[2][0]*m[3][3] - m[0][1]*m[2][3]*m[3][0] - m[0][3]*m[2][0]*m[3][1] + m[0][3]*m[2][1]*m[3][0]
    inv[2][2] = m[0][0]*m[1][1]*m[3][3] - m[0][0]*m[1][3]*m[3][1] - m[0][1]*m[1][0]*m[3][3] + m[0][1]*m[1][3]*m[3][0] + m[0][3]*m[1][0]*m[3][1] - m[0][3]*m[1][1]*m[3][0]
    inv[2][3] = -m[0][0]*m[1][1]*m[2][3] + m[0][0]*m[1][3]*m[2][1] + m[0][1]*m[1][0]*m[2][3] - m[0][1]*m[1][3]*m[2][0] - m[0][3]*m[1][0]*m[2][1] + m[0][3]*m[1][1]*m[2][0]
    inv[3][0] = -m[1][0]*m[2][1]*m[3][2] + m[1][0]*m[2][2]*m[3][1] + m[1][1]*m[2][0]*m[3][2] - m[1][1]*m[2][2]*m[3][0] - m[1][2]*m[2][0]*m[3][1] + m[1][2]*m[2][1]*m[3][0]
    inv[3][1] = m[0][0]*m[2][1]*m[3][2] - m[0][0]*m[2][2]*m[3][1] - m[0][1]*m[2][0]*m[3][2] + m[0][1]*m[2][2]*m[3][0] + m[0][2]*m[2][0]*m[3][1] - m[0][2]*m[2][1]*m[3][0]
    inv[3][2] = -m[0][0]*m[1][1]*m[3][2] + m[0][0]*m[1][2]*m[3][1] + m[0][1]*m[1][0]*m[3][2] - m[0][1]*m[1][2]*m[3][0] - m[0][2]*m[1][0]*m[3][1] + m[0][2]*m[1][1]*m[3][0]
    inv[3][3] = m[0][0]*m[1][1]*m[2][2] - m[0][0]*m[1][2]*m[2][1] - m[0][1]*m[1][0]*m[2][2] + m[0][1]*m[1][2]*m[2][0] + m[0][2]*m[1][0]*m[2][1] - m[0][2]*m[1][1]*m[2][0]
    det = m[0][0]*inv[0][0] + m[0][1]*inv[1][0] + m[0][2]*inv[2][0] + m[0][3]*inv[3][0]
    if det == 0: return None
    inv_det = 1.0 / det
    return [[inv[i][j]*inv_det for j in range(4)] for i in range(4)]
```

## Subtopics

### Lazy Camera Matrix Update
This variant computes view and projection matrices only when camera state changes, using dirty flags to avoid redundant matrix multiplications [S5, unofficial]. It differs from the standard approach by tracking `view_dirty` and `projection_dirty` flags [S5, unofficial]. When the camera position or orientation changes, `view_dirty` is set [S5, unofficial]. When the viewport resizes, `projection_dirty` is set [S5, unofficial]. The matrices are computed only when requested and the respective flag is true [S5, unofficial]. The view matrix is computed as $V = R(\text{elevation}, \text{azimuth}) \cdot T(-\mathbf{p})$ [S5, unofficial]. A pitfall is that `fmodf` can return negative azimuth values, so $360.0$ is added if the azimuth is negative to keep it in $[0, 360)$ [S5, unofficial]. The maximum elevation is clamped to $85.0^\circ$ to prevent gimbal lock [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for matrix construction [G].
- **Memory Complexity:** $O(1)$ for the `CameraUniform` struct (34-40 floats) [S2, unofficial].
- **Performance:** Not given in the sources.
- **Strengths:** Simple to implement. Provides necessary matrices for standard rasterization and ray marching [G].
- **Limitations:** Standard update every frame may be wasteful in static scenes. Coordinate system flips (Y/Z) are implementation-specific and can cause issues if not handled consistently [S1, unofficial].
- **When to use:** Standard for most real-time rendering. Lazy update for scenes with infrequent camera movement [S5, unofficial].

## Background
This method is fundamental to computer graphics, originating from the standard graphics pipeline [G]. It is widely used in volume rendering, 3D Gaussian Splatting, and general 3D rendering [S4, S5, unofficial].

## Sources
[S1] Show HN: 3DGS.cpp – performant, cross platform Gaussian Splatting with Vulkan, https://github.com/shg8/3DGS.cpp, fetched 2026-10-26 (unofficial)
[S2] scarlyle0/voxel-compare, https://github.com/scarlyle0/voxel-compare, fetched 2026-10-27 (unofficial)
[S3] statusfailed/wgpu-voxel-terrain, https://github.com/statusfailed/wgpu-voxel-terrain, fetched 2026-10-27 (unofficial)
[S4] liaozhangsheng/gsplat-opengl, https://github.com/liaozhangsheng/gsplat-opengl, fetched 2026-10-28 (unofficial)
[S5] jshrake/lexov, https://github.com/jshrake/lexov, fetched 2026-10-27 (unofficial)
