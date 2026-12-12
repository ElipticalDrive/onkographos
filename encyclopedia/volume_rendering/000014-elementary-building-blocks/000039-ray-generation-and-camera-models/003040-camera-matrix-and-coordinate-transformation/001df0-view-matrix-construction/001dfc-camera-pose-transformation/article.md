# Camera Pose Transformation

Also called: Camera Offset and Rotation, Pose Transformation, RotateX

## Overview
Camera Pose Transformation applies rigid body transformations (rotation and translation) to camera parameters to define the camera's position and orientation in world space [S1][S6, unofficial]. It solves the problem of mapping abstract viewing parameters into a coordinate system suitable for ray generation in volume rendering [G].

## How it works
**Inputs and Outputs:**
- Input: Camera pose parameters, which may be a $3 \times 4$ matrix $P = [R_p \ t_p]$ where $R_p \in SO(3)$ and $t_p \in \mathbb{R}^3$ [S1], or a vector of rotation angles and translation distances [S6, unofficial].
- Output: A transformed camera pose, typically a $4 \times 4$ homogeneous transformation matrix or a $3 \times 4$ extrinsic matrix representing the camera-to-world transformation [S1, S5][S6, unofficial].

**Data Structures:**
- **SE(3) Pose:** Represented as a $4 \times 4$ matrix $\begin{bmatrix} R & t \\ 0^T & 1 \end{bmatrix}$ or compacted to $3 \times 4$ $\begin{bmatrix} R & t \end{bmatrix}$ [S1].
- **Pose Vector:** A vector $\eta$ containing rotation angles $R = (R_x, R_y)$ and translation distance $D_z$ [S6, unofficial].

**Steps:**
1. **Parse Pose Representation:** Determine if the input is a matrix $[R \ t]$ [S1] or a vector $\eta$ [S6, unofficial].
2. **Apply Rotation:**
   - Axis-specific rotations (e.g., RotateX, RotateY, RotateZ) apply a rotation around the specified axis using a given angle input [S2, unofficial].
   - For general rotation, compose the rotation matrix $R$ from Euler angles or quaternions [G].
   - Example: Rotate point $p$ around the Y-axis by angle $\theta$:
     $$
     \begin{aligned}
     p'_y &= \cos(\theta) p_y + \sin(\theta) p_z \\
     p'_z &= -\sin(\theta) p_y + \cos(\theta) p_z
     \end{aligned}
     $$
     [S3, unofficial].
3. **Apply Translation:**
   - Offset the position by a translation vector $t$ [S1][S3, unofficial].
   - Example: Offset point $p$ by $[0, -1, -2.2]$ to position the camera/scene origin [S3, unofficial].
   - If converting from world-to-camera to camera-to-world (e.g., for LLFF format), compute $t' = -R^T \cdot t$ [S5].
4. **Compose Final Pose:** Combine $R$ and $t$ into the final transformation matrix $M = \begin{bmatrix} R & t' \\ 0 & 1 \end{bmatrix}$ [S5].

**Formulas:**
- **SE(3) Definition:** $SE(3) = \left\{ \begin{bmatrix} R & t \\ 0^T & 1 \end{bmatrix} \in \mathbb{R}^{4 \times 4} \mid R \in SO(3), t \in \mathbb{R}^3 \right\}$ [S1].
- **Compact Pose:** $P = [R_p \ t_p] \in \mathbb{R}^{3 \times 4}$ [S1].
- **LLFF Conversion:** $t' = -R^T \cdot t$ [S5].
- **Rotation Matrix (Y-axis):**
  $$
  R_y(\theta) = \begin{bmatrix} \cos\theta & 0 & \sin\theta \\ 0 & 1 & 0 \\ -\sin\theta & 0 & \cos\theta \end{bmatrix}
  $$
  [S3, unofficial].

**Parameters:**
- `angle`: Float representing the rotation angle. Units depend on implementation; S6 specifies degrees [S6, unofficial], while S2 describes a generic float input [S2, unofficial].
- `offset`: Translation vector. Example from sources: `[0, -1, -2.2]` [S3, unofficial].
- `R`: Rotation matrix in $SO(3)$ [S1].
- `t`: Translation vector in $\mathbb{R}^3$ [S1].

**Edge Cases and Pitfalls:**
- **Coordinate System:** Ensure consistency between world-to-camera and camera-to-world conventions. COLMAP outputs world-to-camera, which must be inverted for LLFF [S5].
- **Degenerate Input:** Zero rotation angles or zero translation vectors are valid but may require special handling in interpolation or optimization [S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def transform_camera_pose(pose_matrix, rotation_angles=None, translation_offset=None):
    """
    Applies rotation and translation to a camera pose.
    
    Args:
        pose_matrix: 3x4 matrix [R | t] or 4x4 homogeneous matrix.
        rotation_angles: Optional tuple (rx, ry, rz) in radians.
        translation_offset: Optional vector [tx, ty, tz].
        
    Returns:
        Transformed 4x4 camera-to-world matrix.
    """
    # Initialize 4x4 identity matrix
    M = [[1.0, 0.0, 0.0, 0.0],
         [0.0, 1.0, 0.0, 0.0],
         [0.0, 0.0, 1.0, 0.0],
         [0.0, 0.0, 0.0, 1.0]]
    
    # Extract R and t based on input dimensions
    if len(pose_matrix) == 3:
        R = [row[:] for row in pose_matrix]
        t = [pose_matrix[0][3], pose_matrix[1][3], pose_matrix[2][3]]
    else:
        R = [row[:3] for row in pose_matrix[:3]]
        t = [pose_matrix[0][3], pose_matrix[1][3], pose_matrix[2][3]]
        
    # Apply Rotation
    if rotation_angles is not None:
        rx, ry, rz = rotation_angles
        # Construct rotation matrices (example: Y-axis rotation as per S3)
        cos_y = math.cos(ry)
        sin_y = math.sin(ry)
        R_y = [[cos_y, 0.0, sin_y],
               [0.0, 1.0, 0.0],
               [-sin_y, 0.0, cos_y]]
        
        # Compose R_new = R_y * R_old
        R = multiply_matrices(R_y, R)
        
    # Apply Translation
    if translation_offset is not None:
        tx, ty, tz = translation_offset
        # Update t
        t = [t[0] + tx, t[1] + ty, t[2] + tz]
        
    # Construct final 4x4 matrix
    for i in range(3):
        M[i][:3] = R[i]
        M[i][3] = t[i]
        
    return M

def multiply_matrices(A, B):
    """Multiplies two 3x3 matrices."""
    C = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                C[i][j] += A[i][k] * B[k][j]
    return C
```

## Subtopics

### [Pose Recentering](1786-pose-recentering.md)
Pose Recentering transforms a set of camera-to-world poses so that their average pose becomes the identity transformation, effectively moving the scene center to the origin and aligning the principal axes with the coordinate system. It differs from [PCA Pose Alignment](7626-pca-pose-alignment.md) by using a simple mean-based translation and axis alignment rather than eigenvector decomposition of the translation covariance, and from [Sim(3) Alignment via Procrustes Analysis](8526-sim-3-alignment-via-procrustes-analysis.md) by not optimizing for a global similarity transform against ground truth [G].

### [C-Arm to Camera Parameters Conversion](2589-c-arm-to-camera-parameters-conversion.md)
This method converts C-arm geometric parameters (Source-to-Image Distance, AP angle, lateral angle, center point, and table translation) into a camera pose defined by position, look-at point, and up vector in RAS coordinates.

### [Camera Matrix Decomposition](3164-camera-matrix-decomposition.md)
Decomposes a 3×4 projection matrix into an intrinsic matrix $K$, a rotation matrix $R$, and a translation vector $t$. It separates the camera's internal optical properties from its external physical pose.

### [CameraMover](8734-cameramover.md)
CameraMover is a utility class for constructing and incrementally updating a 4x4 camera extrinsic matrix ($M_{ext}$) using discrete translation and rotation operations. It solves the problem of maintaining a consistent camera pose state for ray generation in volume rendering by providing a structured interface for applying incremental transformations.

### [Rigid Body Transformation (SE3)](11475-rigid-body-transformation-se3.md)
Rigid Body Transformation (SE3) defines the group of orientation-preserving isometries in 3D Euclidean space, combining rotation and translation into a single invertible operation [G]. It solves the problem of moving objects or coordinate systems without altering their internal geometry (scale or shear), which is fundamental for aligning camera poses, voxel data, and Signed Distance Fields (SDFs) in volume rendering pipelines [G]. Unlike [Rotation Transformation](2279-rotation-transformation.md), which isolates orientation, or [Translation Transformation](2281-translation-transformation.md), which isolates position, SE3 combines both into a $4 \times 4$ homogeneous matrix, allowing points and vectors to be transformed via a single linear operation while respecting their distinct geometric properties (position vs. direction) [G].

### [Camera-to-Object Space Transformation & MVP Computation](12391-camera-to-object-space-transformation-mvp-computation.md)
This method precomputes the Model-View-Projection (MVP) matrix and transforms camera direction and position into object space for use in shaders, supporting both perspective and orthographic projections. It distinguishes itself by explicitly synchronizing projection types via shader defines and providing inverse-transformed camera parameters for local-space calculations. It builds on [Camera Pose Transformation](1672-camera-pose-transformation.md) by consuming pose data to construct the final transformation chain [G].

### [Custom Pose Parameterization](18932-custom-pose-parameterization.md)
Custom Pose Parameterization is a differentiable representation for camera pose optimization that avoids orthogonality constraints, rotation-translation dependency, and translation-focal length entanglement. It parameterizes a world-to-camera transformation using a quaternion, scale, 2D translation, and a perspective distortion factor. Unlike standard camera-to-world matrices which require enforcing orthogonality on the rotation matrix and suffer from entanglement between translation and focal length, this method provides more "linear" optimization dynamics while remaining fully differentiable and convertible to standard view matrices.

#### Continuous Camera Motion Modeling
A method to model camera motion as continuous time-dependent angular velocity $\omega(t)$ and linear velocity $v(t)$ instead of discrete camera-to-world poses, enabling the handling of large motions by integrating relative motions over time [S4].
- **Steps:**
  1. Predict angular velocity $\omega(t)$ and linear velocity $v(t)$ at time $t$ using an MLP $\phi_v$: $\omega(t), v(t) = \phi_v(t)$ [S4].
  2. Obtain the camera transformation $P$ between any two frames by integrating the learned continuous camera motion ($\omega$ and $v$) over time [S4].
- **Formula:** The relationship between camera transformation (rotation $R$, position $t$) and velocities is defined by the differential equations: $dR/dt = [\omega(t)]_\times R$ and $dt/dt = v(t)$, where $[\omega(t)]_\times$ is the skew-symmetric matrix of $\omega(t)$ [S4].
- **Parameters:** $\omega(t), v(t) \in \mathbb{R}^3$: The angular velocity and linear velocity vectors at time $t$ [S4].

#### LLFF Camera Pose Conversion
A procedure to convert COLMAP's world-to-camera pose parameters into the camera-to-world transformation matrix required by the LLFF dataset format [S5].
- **Formula:** The translation vector in world-to-camera format $t$ is converted to camera-to-world format $t'$ using the transpose of the rotation matrix $R$: $t' = -R^T \cdot t$ [S5].
- **Layout:** LLFF dataset components: (1) Image sequences, (2) Camera intrinsic parameters, (3) Camera extrinsic parameters (rotation matrix $R^T$ and translation vector $t'$) [S5].

#### Camera Pose Representation
Represents camera position and orientation for volume rendering using a vector of rotation angles and a single translation distance [S6, unofficial].
- **Steps:** Center the camera view on the volume for all captures [S6, unofficial].
- **Parameters:** $\eta$: Camera pose vector. $R = (R_x, R_y)$: Rotation angles in degrees. $D_z$: Translation distance along the z-axis for zooming [S6, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for basic rotation and translation operations on a single pose. $O(N)$ for processing $N$ poses in a dataset [G].
- **Memory Complexity:** $O(1)$ per pose (12 floats for $3 \times 4$ matrix) [G].
- **Performance:** Efficient for real-time applications. Integration of continuous motion (e.g., Euler method) adds $O(K)$ where $K$ is the number of integration steps [S4].
- **Strengths:** Flexible representation (matrix, vector, Lie group). Supports both discrete and continuous motion modeling [S4][S6, unofficial].
- **Limitations:** Requires careful handling of coordinate system conventions (world-to-camera vs. camera-to-world) [S5]. Continuous motion modeling requires additional neural network inference [S4].
- **When to use:** When converting between different pose formats (e.g., COLMAP to LLFF) [S5].

## Background
Camera pose transformation is a fundamental concept in computer graphics and vision, rooted in the mathematical representation of rigid body motions [G]. The use of the Lie group SE(3) to represent camera poses was formalized in works such as CBARF [S1]. The specific application of rotating shapes around axes (RotateX, RotateY, RotateZ) is common in raymarching and SDF rendering [S2, unofficial]. The conversion of COLMAP poses to LLFF format is a standard preprocessing step in NeRF pipelines [S5]. Continuous camera motion modeling extends these concepts to video sequences, using differential equations to model motion [S4].

## Sources
[S1] CBARF: Cascaded Bundle-Adjusting Neural Radiance Fields From Imperfect Camera Poses, https://doi.org/10.1109/tmm.2024.3388929, fetched 2026-10-26
[S2] PDF COS 426 Final Project Writeup Raymarching with Signed Distance Fields, https://jbaum98.github.io/cos426_final_project/writeup.pdf, fetched 2026-10-27 (unofficial)
[S3] Introduction to Raymarching Distance Functions, https://observablehq.com/@gre/introduction-to-raymarching-distance-functions, fetched 2026-10-29 (unofficial)
[S4] Joint Optimization of Neural Radiance Fields and Continuous Camera Motion from a Monocular Video, https://doi.org/10.1109/cvpr52734.2025.01071, fetched 2026-10-26
[S5] High-fidelity 3D Reconstruction of Plants using Neural Radiance Field, https://arxiv.org/abs/2311.04154v1, fetched 2026-10-27
[S6] ENTIRE: Learning-based Volume Rendering Time Prediction, https://doi.org/10.48550/arxiv.2501.12119, fetched 2026-10-26 (unofficial)
