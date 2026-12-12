# Camera Setup and Projection Matrix Construction

Also called: CamSetup, Camera View and Projection Matrix generation, Camera View and Projection Setup

## Overview
This method initializes camera parameters for volume rendering and 3D Gaussian Splatting training, handling resolution downscaling, view matrix construction, and perspective projection matrix calculation [S2, S3, unofficial]. It differs from simpler camera models by explicitly deriving the view matrix from a camera-to-world transformation and computing a perspective projection matrix that accounts for aspect ratio and field of view [S1, S2, unofficial].

## How it works
**Inputs:**
- Camera position in world space [S3, unofficial].
- Camera center (look-at target, typically the origin) [S1, S3, unofficial].
- Up vector [S1, S3, unofficial].
- Vertical field of view (fovy) in radians [S1, unofficial].
- Viewport width and height [S2, unofficial].
- Camera intrinsics: focal lengths $f_x, f_y$ and principal points $c_x, c_y$ [S2, unofficial].
- Camera-to-world transformation matrix (4x4 row-major) [S2, unofficial].
- Downscale factor $sf$ for multi-resolution training [S2, unofficial].
- Spherical harmonic degree interval and feature size for progressive training [S2, unofficial].

**Outputs:**
- View matrix $V$ (4x4) [S1, S2, S3, unofficial].
- Projection matrix $P$ (4x4) [S1, S2, unofficial].
- Combined projection-view matrix $PV = P \times V$ [S2, unofficial].
- Camera position vector [S1, S2, unofficial].
- Cached horizontal and vertical field of view values [S2, unofficial].

**Data Structures:**
- `Camera` struct containing:
  - `width`, `height`: integer viewport dimensions [S2, unofficial].
  - `fx`, `fy`, `cx`, `cy`: float focal lengths and principal points [S2, unofficial].
  - `camToWorld`: float array of 16 elements representing a 4x4 row-major matrix [S2, unofficial].
  - `cachedViewMat`, `cachedProjViewMat`: GPU tensor handles for cached matrices [S2, unofficial].
  - `cachedCamPos`: float array of 3 elements for the camera position [S2, unofficial].
  - `cachedFovX`, `cachedFovY`: float cached field of view values [S2, unofficial].

**Steps:**

1.  **Initialize Default State:**
    Set default camera position to $(0, 0, 1)$, center to $(0, 0, 0)$, up vector to $(0, 1, 0)$, vertical field of view to 45 degrees, and aspect ratio to 1.0 [S1, unofficial].

2.  **Handle Downscaling:**
    If a downscale factor $sf > 1$ is provided, divide the original width $W$ and height $H$ by $sf$ to obtain new dimensions [S2, unofficial]. Divide the intrinsics $f_x, f_y, c_x, c_y$ by $sf$ accordingly [S2, unofficial].

3.  **Calculate Field of View:**
    Derive the horizontal field of view from the vertical field of view and aspect ratio using $f_{ovX} = 2.0 \cdot \arctan(\tan(f_{ovY} / 2.0) \cdot \frac{W}{H})$ [S1, unofficial]. Alternatively, calculate both axes from intrinsics and dimensions: $f_{ovX} = 2.0 \cdot \arctan(\frac{W}{2.0 \cdot f_x})$ and $f_{ovY} = 2.0 \cdot \arctan(\frac{H}{2.0 \cdot f_y})$ [S2, unofficial].

4.  **Construct View Matrix:**
    Extract the rotation submatrix $R$ and translation vector $T$ from the `camToWorld` matrix (row-major indices $i \times 4 + j$) [S2, unofficial]. Compute the inverse rotation as the transpose $R^{-1} = R^T$ and the inverse translation as $T^{-1} = -R^T T$ [S2, unofficial]. Assemble the view matrix $V$ using $R^{-1}$ and $T^{-1}$ [S2, unofficial]. As an alternative, compute $V$ directly using a standard look-at function with the camera position, center, and up vector [S1, S3, unofficial].

5.  **Construct Projection Matrix:**
    Define the near plane $n = 0.001$ and far plane $f = 1000.0$ [S2, unofficial] or $f = 10000.0$ [S1, unofficial]. Calculate the right and top bounds of the near plane: $r_p = n \cdot \tan(f_{ovX} / 2.0)$ and $t_p = n \cdot \tan(f_{ovY} / 2.0)$ [S2, unofficial]. Construct the perspective projection matrix $P$ (row-major 4x4) with elements $P[0] = n/r_p$, $P[5] = n/t_p$, $P[10] = (f+n)/(f-n)$, and $P[14] = -f \cdot n / (f-n)$ [S2, unofficial].

6.  **Compute Combined Matrix and Cache:**
    Calculate $PV = P \times V$ [S2, unofficial]. Cache the view matrix, combined matrix, camera position, and FOV values [S2, unofficial]. Invalidate the cache if the view matrix is missing or the FOV has changed [S2, unofficial].

7.  **Calculate Spherical Harmonic Degree and Tile Bounds:**
    Determine the active SH degree using $\text{degreesToUse} = \min(\frac{\text{step}}{\text{shDegreeInterval}}, \text{shDegree})$ [S2, unofficial]. Compute tile bounds based on the viewport dimensions and block sizes $BLOCK\_X, BLOCK\_Y$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def setup_camera_and_projection(camera, downscale_factor=1.0):
    """
    camera: object with attributes:
        width, height: int
        fx, fy: float
        camToWorld: list of 16 floats (row-major 4x4)
        fovy: float (radians)
    downscale_factor: float >= 1.0
    """
    sf = downscale_factor
    W = camera.width
    H = camera.height
    
    # 1. Handle downscaling
    W_new = int(W / sf)
    H_new = int(H / sf)
    fx_new = camera.fx / sf
    fy_new = camera.fy / sf

    # 2. Calculate FOV from intrinsics
    fov_x = 2.0 * math.atan(W_new / (2.0 * fx_new))
    fov_y = 2.0 * math.atan(H_new / (2.0 * fy_new))

    # 3. Construct View Matrix from camToWorld
    M = camera.camToWorld
    # Extract 3x3 rotation (row-major)
    R = [
        [M[0], M[1], M[2]],
        [M[4], M[5], M[6]],
        [M[8], M[9], M[10]]
    ]
    # Extract translation
    T = [M[3], M[7], M[11]]
    
    # Inverse rotation (transpose)
    R_inv = [
        [R[0][0], R[1][0], R[2][0]],
        [R[0][1], R[1][1], R[2][1]],
        [R[0][2], R[1][2], R[2][2]]
    ]
    
    # Inverse translation: -R^T * T
    T_inv = [
        -(R_inv[0][0]*T[0] + R_inv[0][1]*T[1] + R_inv[0][2]*T[2]),
        -(R_inv[1][0]*T[0] + R_inv[1][1]*T[1] + R_inv[1][2]*T[2]),
        -(R_inv[2][0]*T[0] + R_inv[2][1]*T[1] + R_inv[2][2]*T[2])
    ]
    
    # Assemble view matrix V (row-major 4x4)
    V = [
        R_inv[0][0], R_inv[0][1], R_inv[0][2], T_inv[0],
        R_inv[1][0], R_inv[1][1], R_inv[1][2], T_inv[1],
        R_inv[2][0], R_inv[2][1], R_inv[2][2], T_inv[2],
        0.0, 0.0, 0.0, 1.0
    ]

    # 4. Construct Projection Matrix
    n = 0.001
    f = 1000.0  # Use 10000.0 if following [S1, unofficial]
    
    r_p = n * math.tan(fov_x / 2.0)
    t_p = n * math.tan(fov_y / 2.0)
    
    # Projection matrix P (row-major 4x4)
    # Indices follow row-major layout: row*4 + col
    P = [
        n/r_p, 0.0, 0.0, 0.0,
        0.0, n/t_p, 0.0, 0.0,
        0.0, 0.0, (f+n)/(f-n), -1.0,
        0.0, 0.0, -f*n/(f-n), 0.0
    ]

    # 5. Compute Combined Matrix PV = P * V
    PV = [0.0] * 16
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += P[i*4 + k] * V[k*4 + j]
            PV[i*4 + j] = s

    # 6. Cache Results
    cached_cam_pos = [M[3], M[7], M[11]]
    cached_fov_x = fov_x
    cached_fov_y = fov_y

    return {
        'view_mat': V,
        'proj_view_mat': PV,
        'cam_pos': cached_cam_pos,
        'fov_x': cached_fov_x,
        'fov_y': cached_fov_y
    }
```

**Edge Cases and Pitfalls:**
-   **Precision:** The near plane is set to $0.001$, which requires careful depth buffer configuration to avoid z-fighting [S1, S2, unofficial].
-   **Matrix Layout:** All matrices are stored in row-major order; multiplication order must be $P \times V$ [S2, unofficial].
-   **FOV Derivation:** If intrinsics are unavailable, horizontal FOV must be derived from vertical FOV and aspect ratio [S1, unofficial].
-   **Downscaling:** Intrinsics and resolution must be scaled by the identical factor to maintain correct projection geometry [S2, unofficial].

## Operating characteristics
-   **Time Complexity:** $O(1)$ for matrix construction and caching [S2, unofficial].
-   **Memory Complexity:** $O(1)$ per camera for storing matrices and cached parameters [S2, unofficial].
-   **Performance:** Computationally lightweight, relying on basic linear algebra; caching prevents redundant recalculations during training steps [S2, unofficial].
-   **Strengths:** Supports multi-resolution downscaling, integrates progressive spherical harmonic degree activation, and caches transformation matrices for GPU transfer [S2, unofficial].
-   **Limitations:** Restricted to perspective projection; distortion parameters are stored but not applied in the core setup routine [S2, unofficial].
-   **When to Use:** Standard for differentiable volume rendering and 3D Gaussian Splatting pipelines requiring explicit view/projection matrix generation [S1, S2, unofficial].
-   **When Not to Use:** Orthographic rendering or fixed-function pipeline graphics where matrix construction is handled by the API [S2, unofficial].

## Background
This method originates from standard computer graphics camera models and has been adapted for differentiable rendering and 3D Gaussian Splatting training pipelines [S1, S2, unofficial]. It is implemented in native Metal-based training frameworks and general graphics repositories to manage camera state, resolution scaling, and projection geometry explicitly [S1, S2, S3, unofficial].

## Sources
[S1] DBauer15/gscache, https://github.com/DBauer15/gscache, fetched 2026-10-26 (unofficial)
[S2] Show HN: Msplat – 3D Gaussian Splatting training in ~90s on M4 Max, native Metal, https://github.com/rayanht/msplat, fetched 2026-10-26 (unofficial)
[S3] Conradyen/Slice-Base-Volume-Rendering, https://github.com/Conradyen/Slice-Base-Volume-Rendering, fetched 2026-10-27 (unofficial)
