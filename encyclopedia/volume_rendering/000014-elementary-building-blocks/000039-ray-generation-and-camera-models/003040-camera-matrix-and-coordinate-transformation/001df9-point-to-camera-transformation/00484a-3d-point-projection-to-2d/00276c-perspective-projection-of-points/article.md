# Perspective Projection of Points

Also called: Camera Class, Camera Transformation, Perspective Division, Pinhole Camera Model, Point Projection, Point Projection to 2D, Point to Camera Transformation with Perspective Division

## Overview
Perspective projection maps 3D world points to 2D image coordinates using a pinhole camera model, where a line joining the 3D point to the center of projection intersects the image plane [S1, unofficial]. It solves the problem of determining the 2D pixel location of 3D geometry for a specific camera view [S1, S2, unofficial].

## How it works
**Inputs:**
- A set of 3D points $M$ with world coordinates $[X, Y, Z]^T$ [S1, unofficial].
- A projective camera matrix $P$ of size $3 \times 4$, decomposed into intrinsic matrix $K$ ($3 \times 3$) and extrinsic matrix $[R|t]$ ($3 \times 4$) [S1, unofficial].

**Outputs:**
- 2D image coordinates $[x, y]^T$ for each point [S1, unofficial].
- Homogeneous 2D coordinates $[x, y, 1]^T$ scaled by depth $\lambda$ [S1, unofficial].

**Data Structures:**
- **World Points:** Array containing $(X, Y, Z)$ coordinates [S1, unofficial].
- **Camera Matrix $P$:** $3 \times 4$ matrix [S1, unofficial].
- **Intrinsic Matrix $K$:** $3 \times 3$ matrix:
  $$K = \begin{pmatrix} f_x & s & u_0 \\ 0 & \alpha f_y & v_0 \\ 0 & 0 & 1 \end{pmatrix}$$
  Where:
  - $f_x, f_y$: Focal lengths in pixels ($f_x = f/k_x, f_y = f/k_y$) [S1, unofficial].
  - $s$: Skew parameter (typically 0) [S1, unofficial].
  - $\alpha$: Aspect ratio (typically 1) [S1, unofficial].
  - $(u_0, v_0)$: Principal point coordinates [S1, unofficial].
- **Extrinsic Matrix $[R|t]$:** $3 \times 4$ matrix composed of rotation $R$ ($3 \times 3$) and translation $t$ ($3 \times 1$) [S1, unofficial].

**Steps:**
1. **Homogenize:** Convert 3D world point $M=[X, Y, Z]^T$ to homogeneous coordinates $[X, Y, Z, 1]^T$ [S1, unofficial].
2. **Transform to Camera Space:** Multiply the homogeneous point by the extrinsic matrix $[R|t]$ to obtain camera-space coordinates $[X_c, Y_c, Z_c, 1]^T$ [S1, unofficial].
   $$\begin{bmatrix} X_c \\ Y_c \\ Z_c \\ 1 \end{bmatrix} = [R|t] \begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix}$$
3. **Project to Image Plane:** Multiply the camera-space coordinates by the intrinsic matrix $K$ to obtain homogeneous image coordinates $[u, v, w]^T$ [S1, unofficial].
   $$\begin{bmatrix} u \\ v \\ w \end{bmatrix} = K \begin{bmatrix} X_c \\ Y_c \\ Z_c \end{bmatrix}$$
   Note: $w$ corresponds to the depth $Z_c$ in the camera frame.
4. **Perspective Division:** Divide $u$ and $v$ by $w$ to get the final 2D pixel coordinates $[x, y]^T$ [S1, S2, unofficial].
   $$x = u / w, \quad y = v / w$$
   This is equivalent to the formula:
   $$\lambda \begin{bmatrix} x \\ y \\ 1 \end{bmatrix} = P \begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix}$$
   where $\lambda = w$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def perspective_projection(points_3d, calibs):
    """
    Projects 3D points to 2D using calibration matrices.
    Follows the tensor permutation and matrix multiplication flow from [S2, unofficial].
    
    Args:
        points_3d: Array of shape (B, N, 3) containing [X, Y, Z].
        calibs: Array of shape (B, 3, 4) containing the camera matrix P = [K|R|t].
        
    Returns:
        points_2d: Array of shape (B, N, 3) containing [x, y, z] in camera space after division.
    """
    # Permute from [B, N, 3] to [B, 3, N] for matrix multiplication
    pts = np.transpose(points_3d, (0, 2, 1))
    
    # Extract rotation (3x3) and translation (3x1) from calibs
    rot = calibs[:, :3, :3]
    trans = calibs[:, :3, 3:4]
    
    # Transform to camera space: [B, 3, N] = [B, 3, 3] @ [B, 3, N]
    cam_pts = np.matmul(rot, pts)
    
    # Add translation: broadcasts to [B, 3, N]
    cam_pts = cam_pts + trans
    
    # Extract depth (z)
    z = cam_pts[:, 2, :]
    
    # Perspective division for x and y
    # Guard against division by zero [G]
    z_safe = np.where(z == 0, 1.0, z)
    x = cam_pts[:, 0, :] / z_safe
    y = cam_pts[:, 1, :] / z_safe
    
    # Stack back to [B, 3, N] and permute to [B, N, 3]
    points_2d = np.stack([x, y, z], axis=1)
    points_2d = np.transpose(points_2d, (0, 2, 1))
    
    return points_2d
```

**Parameters:**
- $f_x, f_y$: Focal lengths in pixels [S1, unofficial].
- $s$: Skew parameter, typically 0 [S1, unofficial].
- $\alpha$: Aspect ratio, typically 1 [S1, unofficial].
- $(u_0, v_0)$: Principal point [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Depth:** If $Z_c = 0$ (point on the camera plane), perspective division results in infinity or NaN [G].
- **Precision:** Floating-point precision issues may occur for very large or very small coordinates [G]. Use double precision if necessary for high-resolution scenes.
- **Coordinate Systems:** Ensure consistent coordinate system definitions (e.g., right-handed vs. left-handed) between world, camera, and image spaces [G].

## Subtopics

### [Stereo Projection](5789-stereo-projection.md)
Applies perspective projection twice with adjustments to simulate the viewpoint for an observer's left and right eye, creating a stereo effect. It generates two correlated view frustums rather than one. Choose when creating stereo pairs for 3D perception. Link: [Stereo Projection](5789-stereo-projection.md).

### [MCOP Projection Geometry](6527-mcop-projection-geometry.md)
Uses two distinct viewpoints to map 3D world points to projector screen coordinates: an emitter $E$ for horizontal coordinates and a virtual viewer $V$ for vertical coordinates. It solves the problem of perspective-correct rendering on holographic screens that are sharply transmissive horizontally but scatter widely vertically, ensuring view separation is maintained horizontally while allowing vertical viewing flexibility. It differs from standard perspective projection by decoupling the horizontal and vertical projection centers, and from stereo projection by supporting a continuous light field rather than just two views. Choose for holographic screens with specific transmission properties. Link: [MCOP Projection Geometry](6527-mcop-projection-geometry.md).

### [Eye Projection](12794-eye-projection.md)
Projects 3D vectors onto a surface in a direction parallel to the viewing direction. It produces the most intuitive representation of a constant direction vector field for a single image, making the uniform direction of the field readily apparent. Unlike viewpoint-independent techniques, it introduces visual discontinuities (jumpiness or flashing) when the viewpoint changes in animation. Choose for intuitive visualization of constant direction fields, accepting potential discontinuities during animation. Link: [Eye Projection](12794-eye-projection.md).

### Hypervolume Projection Transformation
A dimension-independent viewing system that provides simple, fully explanatory images of the global structure of scalar fields in any dimension $n$, abandoning hidden surface removal, lighting, or radiosity to focus on real-time display of structural (topological) features [S4]. The projection of a point $P(X_1, ..., X_n)$ is calculated as the sum of the projected basis vectors scaled by the point's coordinates: $\Pi(P) = l_1 X_1 + l_2 X_2 + ... + l_n X_n$ [S4]. For a valid view, the matrix formed by the components of the projection vectors $l_i$ must have rank 2: $\text{rank}(l_1^x ... l_n^x; l_1^y ... l_n^y) = 2$ [S4]. The interface and algorithm scale linearly with $n$ [S4]. Unlike standard techniques based on rotation about Cartesian axes where the number of independent rotation axes grows quadratically with dimension, this scheme scales linearly with the dimension $n$ [S4]. Straightforward generalizations of standard 3D view manipulation interfaces yield exceedingly intricate interfaces due to the quadratic growth of rotation axes in higher dimensions [S4].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Highly efficient on GPUs due to parallelizable matrix operations [S2, S3, unofficial].
- **Strengths:** Simple, fast, and standard for rendering and reconstruction [S1, unofficial].
- **Limitations:** Requires accurate camera calibration; does not handle occlusion or visibility directly (requires additional steps like depth buffering) [S1, unofficial].
- **When to Use:** When 2D pixel locations are needed for 3D points in a known camera frame [S1, S2, unofficial].
- **When Not to Use:** When visibility/occlusion is required without additional depth testing, or for non-perspective camera models (e.g., orthographic) without modification [S1, unofficial].

## Background
The pinhole camera model is one of the most widely used geometric models for the imaging process in computer vision and graphics [S1, unofficial]. It was formalized in the context of projective geometry and epipolar geometry, with foundational reviews by Triggs [S1, unofficial] and Fusiello [S1, unofficial]. The decomposition of the camera matrix into intrinsic and extrinsic parameters is standard in structure-from-motion and multi-view geometry [S1, unofficial].

## Sources
[S1] Accelerated volumetric reconstruction from uncalibrated camera views, http://doras.dcu.ie/157/, fetched 2026-10-26 (unofficial)
[S2] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
[S3] Total Internal Reflection, https://avishek.net/2022/12/05/pytorch-guide-plenoxels-nerf-part-2.html, fetched 2026-10-29 (unofficial)
[S4] Hypervolume visualization: a challenge in simplicity, https://doi.org/10.1145/288126.288173, fetched 2026-10-26
