# Average Pose Calculation

Also called: Average Camera Pose, Average Pose, Average Pose Computation, mean pose via SVD

## Overview
Average Pose Calculation computes a representative camera pose from a set of input camera poses, typically used to initialize a new camera trajectory or define a central viewpoint for volume rendering [S1, S2, S4, S5, unofficial]. It aggregates translation vectors and rotation components from a set of input poses [S2, S3, unofficial].

## How it works
The method computes an average camera pose by averaging origins, summing viewing directions and up vectors [S1, unofficial], or by averaging translations and using SVD on the mean rotation matrix to ensure orthogonality [S2, unofficial]. Both approaches preserve intrinsic parameters (focal length, aspect ratio) from the input set [S1, S4, unofficial].

### Inputs and Outputs
- **Inputs**: `poses`: Input poses, either `[N, 3, 4]` or `[N, 4, 4]` [S2, unofficial].
- **Outputs**: `avg_pose`: A single camera-to-world matrix representing the average pose [S2, S4, unofficial]. `hwf`: Intrinsic scaling factors (half-width, half-height, focal) extracted from the first pose, appended to the matrix if required by downstream rendering pipelines [S1, S4, unofficial].

### Data Structures
- **Pose Matrix**: $4 \times 4$ homogeneous transformation matrix [G].
  - Columns 0, 1, 2: Basis vectors (x, y, z) of the camera frame in world coordinates [G].
  - Column 3: Translation vector (origin) [G].
  - Row 3: $[0, 0, 0, 1]$ [G].
- **Intrinsic Vector**: $1 \times 3$ or $1 \times 4$ vector containing `hwf` (half-width, half-height, focal, and optionally aspect ratio) [S1, S4, unofficial].

### Steps

#### Approach 1: Vector Averaging (S1, S3, S4, S5)
This method averages the translation and basis vectors directly [S3, unofficial].

1. **Extract Intrinsics**: Retrieve `hwf` from the first pose `poses[0]` [S1, S4, unofficial].
2. **Average Translation**: Compute the mean of the translation columns (column 3) of all poses [S2, unofficial].
   $$ \mathbf{c} = \frac{1}{N} \sum_{i=0}^{N-1} \mathbf{t}_i $$
   where $\mathbf{t}_i$ is the translation vector of pose $i$ [S2, unofficial].
3. **Average Z-Axis (Look Direction)**: Compute the mean of the z-columns (column 2) of all poses [S3, unofficial].
   $$ \mathbf{z}_{avg} = \frac{1}{N} \sum_{i=0}^{N-1} \mathbf{z}_i $$
   Normalize the result:
   $$ \mathbf{z}_{avg} \leftarrow \frac{\mathbf{z}_{avg}}{\|\mathbf{z}_{avg}\|} $$
4. **Average Up Vector**: Compute the mean of the y-columns (column 1) of all poses [S3, unofficial]. Some implementations sum the x-axes (column 0) instead [S4, unofficial].
   $$ \mathbf{u}_{avg} = \frac{1}{N} \sum_{i=0}^{N-1} \mathbf{u}_i $$
   Normalize the result:
   $$ \mathbf{u}_{avg} \leftarrow \frac{\mathbf{u}_{avg}}{\|\mathbf{u}_{avg}\|} $$
5. **Construct Basis**: Use the averaged vectors to construct a new orthonormal basis [G].
   - $\mathbf{z}_{final} = \mathbf{z}_{avg}$ [G]
   - $\mathbf{x}_{final} = \mathbf{z}_{final} \times \mathbf{u}_{avg}$ (Cross product) [G]
   - $\mathbf{y}_{final} = \mathbf{x}_{final} \times \mathbf{z}_{final}$ [G]
   - Normalize $\mathbf{x}_{final}$ and $\mathbf{y}_{final}$ to ensure orthogonality [G].
6. **Assemble Matrix**: Construct the $3 \times 4$ rotation-translation matrix using $\mathbf{x}_{final}, \mathbf{y}_{final}, \mathbf{z}_{final}, \mathbf{c}$ [S3, unofficial].
7. **Append Intrinsics**: Concatenate `hwf` to the matrix if the output format requires it [S1, S4, unofficial].

#### Approach 2: SVD-Based Averaging (S2)
This method averages the rotation matrices and uses Singular Value Decomposition (SVD) to project the result back onto the Special Orthogonal group $SO(3)$, ensuring a valid rotation matrix [S2, unofficial].

1. **Average Translation**: Compute $\mathbf{c}$ as in Approach 1 [S2, unofficial].
2. **Average Rotation**: Compute the element-wise mean of the $3 \times 3$ rotation submatrices ($R_i$) of all poses [S2, unofficial].
   $$ R_{mean} = \frac{1}{N} \sum_{i=0}^{N-1} R_i $$
3. **SVD Decomposition**: Perform SVD on $R_{mean}$ [S2, unofficial].
   $$ U, \Sigma, V^T = \text{SVD}(R_{mean}) $$
4. **Reconstruct Rotation**: Compute the orthogonal rotation matrix [S2, unofficial].
   $$ R_{avg} = U V^T $$
   *Guard*: If $\det(R_{avg}) = -1$, correct the reflection by negating the last column of $U$ before multiplication [G].
5. **Assemble Matrix**: Construct the $4 \times 4$ matrix with $R_{avg}$ in the top-left $3 \times 3$ and $\mathbf{c}$ in the top-right $3 \times 1$ [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def average_pose_vector(poses):
    """
    Compute average pose using vector averaging.
    Args:
        poses: List of N camera-to-world matrices, shape (N, 4, 4) or (N, 3, 4).
    Returns:
        avg_pose: Average camera-to-world matrix (4, 4).
        hwf: Intrinsic scaling vector (1, 3) or (1, 4).
    """
    N = len(poses)
    
    # Handle 3x4 vs 4x4 input
    if poses[0].shape == (3, 4):
        poses_4x4 = np.zeros((N, 4, 4))
        poses_4x4[:, :3, :] = poses
        poses_4x4[:, 3, 3] = 1.0
        poses = poses_4x4

    # 1. Extract hwf from first pose
    # hwf extraction depends on input format; sources do not specify exact indexing [G].
    hwf = None 
    
    # 2. Average Translation (Column 3)
    translations = poses[:, :3, 3]
    center = np.mean(translations, axis=0)
    
    # 3. Average Z-axis (Look Direction, Column 2)
    z_axes = poses[:, :3, 2]
    z_avg = np.mean(z_axes, axis=0)
    z_avg = z_avg / np.linalg.norm(z_avg)
    
    # 4. Average Up Vector (Column 1)
    up_axes = poses[:, :3, 1]
    up_avg = np.mean(up_axes, axis=0)
    up_avg = up_avg / np.linalg.norm(up_avg)
    
    # 5. Construct Orthonormal Basis
    # Recompute X and Y to ensure orthogonality
    x_avg = np.cross(z_avg, up_avg)
    x_avg = x_avg / np.linalg.norm(x_avg)
    y_avg = np.cross(x_avg, z_avg)
    y_avg = y_avg / np.linalg.norm(y_avg)
    
    # 6. Assemble Matrix
    avg_pose = np.eye(4)
    avg_pose[:3, 0] = x_avg
    avg_pose[:3, 1] = y_avg
    avg_pose[:3, 2] = z_avg
    avg_pose[:3, 3] = center
    
    return avg_pose, hwf

def average_pose_svd(poses):
    """
    Compute average pose using SVD for rotation.
    Args:
        poses: List of N camera-to-world matrices, shape (N, 4, 4).
    Returns:
        avg_pose: Average camera-to-world matrix (4, 4).
    """
    N = len(poses)
    
    # 1. Average Translation
    translations = poses[:, :3, 3]
    center = np.mean(translations, axis=0)
    
    # 2. Average Rotation (Top-left 3x3)
    rotations = poses[:, :3, :3]
    R_mean = np.mean(rotations, axis=0)
    
    # 3. SVD
    U, S, Vt = np.linalg.svd(R_mean)
    
    # 4. Reconstruct Rotation
    R_avg = U @ Vt
    
    # Guard against reflection
    if np.linalg.det(R_avg) < 0:
        U[:, -1] *= -1
        R_avg = U @ Vt
        
    # 5. Assemble Matrix
    avg_pose = np.eye(4)
    avg_pose[:3, :3] = R_avg
    avg_pose[:3, 3] = center
    
    return avg_pose
```

### Parameters and Typical Values
- **poses**: Array of shape $(N, 4, 4)$ or $(N, 3, 4)$. $N$ is the number of input views.
- **hwf**: Half-width, half-height, focal length. Values depend on the input camera intrinsics [S1, S4, unofficial].

### Edge Cases and Pitfalls
- **Degenerate Input**: If all poses are identical, the method returns that pose [G].
- **Non-Orthogonality**: Vector averaging does not guarantee an orthogonal rotation matrix [G].
- **Intrinsic Preservation**: The method assumes intrinsics are constant across all input poses [G].

## Subtopics

### [Bounding Sphere Estimation](7056-bounding-sphere-estimation.md)
Estimates the center and radius of a bounding sphere for a scene based on a set of camera poses. It differs from [Focus Point Calculation](7638-focus-point-calculation.md) by explicitly deriving a scalar radius representing the scene's extent, which is critical for normalizing depth values and initializing volume rendering bounds.

### [Focus Point Calculation](7638-focus-point-calculation.md)
Focus Point Calculation finds the 3D point that minimizes the distance to all camera focal axes in a set of poses. It computes a single central reference point from a camera cluster.

## Operating characteristics
- **Time Complexity**: $O(N)$ for vector averaging, where $N$ is the number of poses [G].
- **Memory Complexity**: $O(N)$ to store the input poses [G].
- **Strengths**: Simple to implement; vector averaging is very fast; SVD ensures mathematical validity of the rotation [G].
- **Limitations**: Vector averaging can produce skewed orientations if the camera cluster is not symmetrically distributed [G].
- **When to Use**: Ideal for initializing a new camera path from a sparse set of keyframes or for creating a "center" view for a scene [G].

## Background
Average Pose Calculation is a fundamental technique in multi-view geometry and computer vision, particularly in NeRF (Neural Radiance Fields) and 3D reconstruction pipelines [G]. It is used to define a canonical coordinate system or a central viewpoint for rendering [G]. The SVD-based approach leverages the mathematical property that the closest orthogonal matrix to a given matrix (in the Frobenius norm) is obtained via SVD, ensuring the result is a valid rotation [S2, unofficial].

## Sources
[S1] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S2] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S3] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)
[S4] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
[S5] pulangk97/VoLoDSplat, https://github.com/pulangk97/VoLoDSplat, fetched 2026-10-27 (unofficial)
