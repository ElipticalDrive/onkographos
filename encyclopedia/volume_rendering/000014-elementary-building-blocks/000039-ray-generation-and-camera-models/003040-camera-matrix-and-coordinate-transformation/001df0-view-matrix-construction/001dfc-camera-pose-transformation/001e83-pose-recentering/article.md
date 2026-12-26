# Pose Recentering

Also called: LLFF Pose Normalization for NDC

## Overview
Pose Recentering transforms a set of camera-to-world poses so that their average pose becomes the identity transformation, effectively moving the scene center to the origin and aligning the principal axes with the coordinate system [S1, unofficial][S3, unofficial][S4, unofficial]. It differs from [PCA Pose Alignment](7626-pca-pose-alignment.md) by using a simple mean-based translation and axis alignment rather than eigenvector decomposition of the translation covariance, and from [Sim(3) Alignment via Procrustes Analysis](8526-sim-3-alignment-via-procrustes-analysis.md) by not optimizing for a global similarity transform against ground truth [G].

## How it works
**Inputs:**
- `poses`: Array of shape $(N, 3, 4)$ representing $N$ camera-to-world transformation matrices, where each pose contains a $3 \times 3$ rotation matrix and a $3 \times 1$ translation vector [S2, unofficial].

**Outputs:**
- `poses_centered`: Array of shape $(N, 3, 4)$ containing the recentered poses [S2, unofficial].
- `transform`: The $4 \times 4$ homogeneous transformation matrix applied to the poses, defined as the inverse of the average pose [S2, unofficial][S4, unofficial].

**Data Structures:**
- Homogeneous pose matrix $P_h \in \mathbb{R}^{4 \times 4}$: Constructed by appending a row $[0, 0, 0, 1]$ to the bottom of the $3 \times 4$ pose matrix [S1, unofficial][S2, unofficial].

**Steps:**
1. **Compute Scene Center:** Calculate the mean of all camera translation vectors to determine the scene center $c$: $c = \frac{1}{N} \sum_{i=0}^{N-1} t_i$ [S2, unofficial].
2. **Compute Principal Axes:** Derive an orthonormal basis $(x, y, z)$ from the average orientation of the cameras to define the new coordinate system [S2, unofficial].
   - Compute the mean z-axis: $z_{\text{raw}} = \frac{1}{N} \sum_{i=0}^{N-1} R_i[:, 2]$ and normalize to $z$ [S2, unofficial].
   - Compute the intermediate y-axis: $y_{\text{raw}} = \frac{1}{N} \sum_{i=0}^{N-1} R_i[:, 1]$ [S2, unofficial].
   - Compute the x-axis as the normalized cross product of $y_{\text{raw}}$ and $z$: $x = \frac{y_{\text{raw}} \times z}{\|y_{\text{raw}} \times z\|}$ [S2, unofficial].
   - Compute the final y-axis as the cross product of $z$ and $x$: $y = z \times x$ [S2, unofficial].
   - Note: Using $y_{\text{raw}}$ directly as the y-axis is incorrect because it is not guaranteed orthogonal to $z$; the cross-product derivation ensures orthonormality [S2, unofficial].
3. **Construct Average Pose Matrix:** Stack the axes and center into a $3 \times 4$ matrix $P_{\text{avg}} = [x, y, z, c]$ [S2, unofficial].
4. **Convert to Homogeneous and Invert:** Convert $P_{\text{avg}}$ to a $4 \times 4$ homogeneous matrix $P_{\text{avg},h}$ by appending $[0, 0, 0, 1]$ as a bottom row, then compute the inverse transformation $T = P_{\text{avg},h}^{-1}$ [S2, unofficial][S4, unofficial]. This matrix transforms world coordinates to the new centered coordinate system [S4, unofficial].
5. **Apply Transformation:** Convert all input poses to homogeneous $4 \times 4$ matrices $P_{i,h}$, apply the transformation via left-multiplication $P_{i,h}^{\text{centered}} = T \times P_{i,h}$, and truncate back to $3 \times 4$ [S1, unofficial][S2, unofficial][S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def recenter_poses(poses: np.ndarray) -> tuple:
    """
    Recenter a set of camera poses so the average pose is identity.
    
    Args:
        poses: (N, 3, 4) array of camera-to-world poses.
        
    Returns:
        poses_centered: (N, 3, 4) array of recentered poses.
        transform: (4, 4) homogeneous transformation matrix applied.
    """
    # 1. Compute scene center (mean of translations)
    center = np.mean(poses[:, :, 3], axis=0)
    
    # 2. Compute principal axes
    # Mean z-axis (optical axis)
    z_raw = np.mean(poses[:, :, 2], axis=0)
    z = z_raw / np.linalg.norm(z_raw)
    
    # Mean y-axis (up vector)
    y_raw = np.mean(poses[:, :, 1], axis=0)
    
    # Compute x-axis from cross product to ensure orthogonality to z
    x = np.cross(y_raw, z)
    x = x / np.linalg.norm(x)
    
    # Compute final y-axis to complete orthonormal basis
    y = np.cross(z, x)
    
    # 3. Construct average pose matrix (3x4)
    pose_avg = np.stack([x, y, z, center], axis=1)
    
    # 4. Convert to 4x4 homogeneous matrix and invert
    pose_avg_homo = np.eye(4)
    pose_avg_homo[:3, :] = pose_avg
    transform = np.linalg.inv(pose_avg_homo)
    
    # 5. Apply transformation to all poses
    # Convert all poses to 4x4 homogeneous matrices
    poses_homo = np.zeros((poses.shape[0], 4, 4))
    poses_homo[:, :3, :] = poses
    poses_homo[:, 3, 3] = 1.0
    
    # Apply transform: T @ P_i
    poses_centered_homo = transform @ poses_homo
    
    # Truncate back to 3x4
    poses_centered = poses_centered_homo[:, :3, :]
    
    return poses_centered, transform
```

**Parameters:**
- None. The method is deterministic based on the input pose distribution [G].

**Edge Cases and Pitfalls:**
- **Degenerate Camera Configurations:** If all cameras are aligned such that $z_{\text{raw}}$ is near zero, normalization fails; a small epsilon should be added to the norm calculation or a default axis used [G].
- **Non-Orthonormality:** Using the mean y-axis directly breaks the orthonormal property of the rotation matrix; the cross-product derivation is required [S2, unofficial].
- **Coordinate System Convention:** Ensure the z-axis corresponds to the optical axis consistent with the rendering engine; the sources index the third column as the z-axis [S2, unofficial].

## Subtopics

### [PCA Pose Alignment](7626-pca-pose-alignment.md)
PCA Pose Alignment transforms a set of camera-to-world poses so that the principal components of their translation vectors lie on the XYZ axes. It re-centers the poses, rotates them based on the eigenvectors of the covariance matrix, ensures a consistent coordinate system orientation, and scales them to fit within the $[-1, 1]^3$ cube. It is distinct from [Sim(3) Alignment via Procrustes Analysis](8526-sim-3-alignment-via-procrustes-analysis.md), which aligns poses using Procrustes analysis rather than PCA on translation vectors [G].

### [Sim(3) Alignment via Procrustes Analysis](8526-sim-3-alignment-via-procrustes-analysis.md)
Sim(3) Alignment via Procrustes Analysis estimates a 7-DoF similarity transformation (scale $s$, rotation $R$, translation $t$) to align predicted camera parameters with ground-truth world coordinates. It solves the problem of coordinate system inconsistency between model predictions and prior ground-truth assumptions by computing the transformation that minimizes the distance between corresponding camera centers.

### Multi-Model Transformation
When more than one model is selected, the center of rotation, translation, and scaling is computed as the average of the centers of all selected models [S5]. The relative positions of the selected models remain unchanged by any transformation [S5]. This allows grouped objects to be recentered as a single unit while preserving their internal structure [S5].

## Operating characteristics
Time and memory complexity are not given in the sources. Strengths, limitations, and performance metrics are not given in the sources.

## Background
Pose Recentering originates from the LLFF dataset preprocessing pipeline and is implemented in NeRF-based volume rendering frameworks [S1, unofficial][S3, unofficial][S4, unofficial]. It normalizes camera poses to a canonical coordinate system to facilitate consistent scene representation [S2, unofficial].

## Sources
[S1] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S2] kwea123/nerf_pl, https://github.com/kwea123/nerf_pl, fetched 2026-10-26 (unofficial)
[S3] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
[S4] pulangk97/VoLoDSplat, https://github.com/pulangk97/VoLoDSplat, fetched 2026-10-27 (unofficial)
[S5] Multi-finger gestural interaction with 3d volumetric displays, https://doi.org/10.1145/1029632.1029644, fetched 2026-10-28
