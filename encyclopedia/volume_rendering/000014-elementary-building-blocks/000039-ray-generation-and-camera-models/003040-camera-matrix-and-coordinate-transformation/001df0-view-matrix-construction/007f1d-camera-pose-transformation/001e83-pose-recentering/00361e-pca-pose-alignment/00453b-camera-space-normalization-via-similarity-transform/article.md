# Camera Space Normalization via Similarity Transform

Also called: Context-based pose normalization, Mean-Center and Max-Dist Radius Normalization, NeRF++ Normalization, Scale-aligned training, Scene Center and Radius Normalization, Scene scale normalization, dataset normalization

## Overview
This method computes a 4×4 similarity transform matrix $T$ and a scalar scale factor to normalize camera poses (c2w) and optionally point clouds, aligning the world up axis to the camera's negative Y axis and centering the scene within a unit volume [S2, unofficial]. It solves the problem of inconsistent scene scales and coordinate frames in neural rendering datasets, ensuring that training inputs are normalized to a canonical range (typically $[-1, 1]^3$) to improve optimization stability and generalization [S3, unofficial]. Unlike [PCA Pose Alignment](7626-pca-pose-alignment.md), which aligns principal components of the data distribution, this method relies on explicit geometric alignment of the camera viewing directions and mean center, often derived solely from context views [S3, unofficial].

## How it works

### Inputs and Outputs
*   **Inputs**: A set of camera-to-world matrices $C \in \mathbb{R}^{N \times 4 \times 4}$ (where $N$ is the number of context/input views), and optionally a point cloud $P$ [S2, unofficial].
*   **Outputs**: A similarity transform matrix $T \in \mathbb{R}^{4 \times 4}$ and a scale scalar $s$. The transformed cameras are $C' = T C$ and points $P' = T P$ [S2, unofficial].

### Data Structures
*   **Camera Matrix**: 4×4 homogeneous matrix [S2, unofficial]. The translation vector is $t = C[:, :3, 3]$ and the rotation matrix is $R = C[:, :3, :3]$ [S2, unofficial].
*   **Transform Matrix**: 4×4 matrix [S2, unofficial]. The upper-left 3×3 block is the rotation $R_{align}$ [S2, unofficial]. The upper-right 3×1 block is the translation $t_{trans}$ [S2, unofficial]. The bottom row is $[0, 0, 0, 1]$ [S2, unofficial].

### Steps

1.  **Extract Translation and Rotation**:
    For each camera $i$, extract $t_i = C_i[:, :3, 3]$ and $R_i = C_i[:, :3, :3]$ [S2, unofficial].

2.  **Estimate World Up Axis**:
    Compute the average camera up vector. The camera up vector in world space is $R_i [0, -1, 0]^\top$ (assuming standard OpenGL/Camera coordinate system where Y is up) [S2, unofficial].
    $$ \text{ups} = \sum_{i=1}^N R_i \begin{bmatrix} 0 \\ -1 \\ 0 \end{bmatrix} $$
    Normalize to get the world up axis:
    $$ \text{world\_up} = \frac{\text{ups}}{\|\text{ups}\|} $$
    [G] If $\|\text{ups}\|$ is near zero, the cameras are degenerate (e.g., all looking straight up/down); handle by defaulting to $[0, 1, 0]$.

3.  **Compute Alignment Rotation ($R_{align}$)**:
    We want to rotate $\text{world\_up}$ to align with the canonical camera up axis $\text{up\_camspace} = [0, -1, 0]^\top$ [S2, unofficial]. Compute the dot product and cross product:
    $$ c = \text{up\_camspace} \cdot \text{world\_up} $$
    $$ \text{cross} = \text{world\_up} \times \text{up\_camspace} $$
    Construct the skew-symmetric matrix $K$ from $\text{cross} = [k_x, k_y, k_z]^\top$:
    $$ K = \begin{bmatrix} 0 & -k_z & k_y \\ k_z & 0 & -k_x \\ -k_y & k_x & 0 \end{bmatrix} $$
    Compute $R_{align}$ using Rodrigues' formula components:
    $$ R_{align} = I + K + K^2 \frac{1}{1 + c} $$
    **Pitfall**: If $c \le -1$ (indicating the original data has a Y+ up axis, opposite to the target), $R_{align}$ is set to a 180-degree rotation about the X axis:
    $$ R_{align} = \begin{bmatrix} -1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix} $$
    [S2, unofficial]

4.  **Compute Translation and Scale**:
    The translation and scale computation follows one of three implementation strategies depending on the dataset and training regime [S2, S3, S4, unofficial].

    **Variant A: Context-based Normalization (FineSplat/ZipSplat style)** [S3, unofficial]
    1.  Compute the mean camera center: $\bar{c} = \frac{1}{N} \sum_{n=1}^N c_n$ [S3, unofficial].
    2.  Compute the mean viewing direction $f$ and mean image-down direction $d$:
        $$ f = \text{normalize}\left(\frac{1}{N} \sum_{n=1}^N R_n e_z\right) $$
        $$ d = \text{normalize}\left(\frac{1}{N} \sum_{n=1}^N R_n e_y\right) $$
        Orthogonalize $d$ against $f$ (e.g., Gram-Schmidt): $d \leftarrow d - (d \cdot f)f$ [S3, unofficial].
    3.  Construct the rotation matrix $\bar{R} = \begin{bmatrix} d \times f & d & f \end{bmatrix}$ [S3, unofficial].
    4.  Compute the scale $s = \max_{m} \| \bar{R}^\top (c_m - \bar{c}) \|_\infty$ [S3, unofficial].
    5.  The final transform $T$ has rotation $\bar{R}^\top$ and translation $-\bar{R}^\top \bar{c}$ [S3, unofficial]. The scale factor is $1/s$. Context centers lie in $[-1, 1]^3$ and rotations become $\bar{R}^\top R_n$ [S3, unofficial].

    **Variant B: Scale-aligned Training (InfiniSplat style)** [S4, unofficial]
    1.  Back-project predicted depth maps using predicted poses and intrinsics to get 3D points $x_j$ for all input pixels $j \in V_{pts}$ [S4, unofficial].
    2.  Compute the Mean Radial Distance Normalization scale:
        $$ s_{norm} = \frac{1}{|V_{pts}|} \sum_{j \in V_{pts}} \frac{1}{\|x_j\|^2} \sum_{i} \bar{D}_i $$
        Where $\bar{D}_i$ is the normalized predicted depth [S4, unofficial].
    3.  Divide predicted depths and camera translations by $s_{norm}$ [S4, unofficial].
    4.  Fit a similarity transform from GT input-camera centers to the normalized predicted camera centers using Umeyama's algorithm [S4, unofficial]. Retain the scale $s_C$ [S4, unofficial].
    5.  Apply $s_C$ to GT translations. The same scale is applied to input and target cameras, with only input cameras contributing to the fit [S4, unofficial].

    **Variant C: General Heuristic (mrGSplat / jibo27 style)** [S2, unofficial]
    1.  Apply $R_{align}$ to all camera centers $t_i$ [S2, unofficial].
    2.  Compute the new centers $t'_i = R_{align} t_i + t_{trans}$ (where $t_{trans}$ centers the mean) [S2, unofficial].
    3.  Compute scale: $\text{scale} = \frac{1.0}{\text{scale\_fn}(\|t'_i\|)}$, where $\text{scale\_fn}$ is `np.max` for strict scaling or `np.median` for robust scaling [S2, unofficial].
    4.  Multiply the transform's rotation and translation by this scale [S2, unofficial].
    5.  Apply a radius multiplier of $1.1$ to the maximum distance from the center to any camera to ensure all cameras fit strictly inside the normalized volume [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def camera_space_normalization(c2w_matrices, strict_scaling=True, radius_multiplier=1.1):
    """
    Normalizes camera poses to a canonical coordinate system.
    
    Args:
        c2w_matrices: np.ndarray of shape (N, 4, 4)
        strict_scaling: bool, if True use max norm, else median.
        radius_multiplier: float, multiplier for the max distance (default 1.1) [S1, unofficial].
        
    Returns:
        T: np.ndarray of shape (4, 4), the similarity transform.
    """
    N = c2w_matrices.shape[0]
    
    # 1. Extract translation and rotation
    t = c2w_matrices[:, :3, 3]  # (N, 3)
    R = c2w_matrices[:, :3, :3] # (N, 3, 3)
    
    # 2. Estimate world up axis
    up_cam = np.array([0.0, -1.0, 0.0])
    # World up vectors for each camera: R @ up_cam
    world_ups = np.einsum('nij,j->ni', R, up_cam)
    ups_sum = np.sum(world_ups, axis=0)
    
    norm_ups = np.linalg.norm(ups_sum)
    if norm_ups < 1e-8:
        world_up = np.array([0.0, 1.0, 0.0]) # Fallback for degenerate case [G]
    else:
        world_up = ups_sum / norm_ups
        
    # 3. Compute R_align to map world_up to [0, -1, 0]
    up_camspace = np.array([0.0, -1.0, 0.0])
    c = np.dot(up_camspace, world_up)
    cross = np.cross(world_up, up_camspace)
    
    # Skew-symmetric matrix K
    K = np.array([
        [0.0, -cross[2], cross[1]],
        [cross[2], 0.0, -cross[0]],
        [-cross[1], cross[0], 0.0]
    ])
    
    if c <= -1.0:
        # 180 degree rotation around X axis [S2, unofficial]
        R_align = np.array([
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])
    else:
        # Rodrigues' formula components [S2, unofficial]
        R_align = np.eye(3) + K + (K @ K) * (1.0 / (1.0 + c))
        
    # 4. Center the scene
    # Apply rotation to centers
    t_aligned = np.einsum('ij,nj->ni', R_align, t)
    
    # Compute mean of aligned centers
    mean_center = np.mean(t_aligned, axis=0)
    
    # Translation component of the transform: -mean_center
    translate = -mean_center
    
    # Construct the base transform (Rotation + Translation)
    T_base = np.eye(4)
    T_base[:3, :3] = R_align
    T_base[:3, 3] = translate
    
    # 5. Compute Scale
    # Calculate distances from origin after alignment and centering
    t_centered = t_aligned + translate  # (N, 3)
    norms = np.linalg.norm(t_centered, axis=1)
    
    if strict_scaling:
        max_norm = np.max(norms)
    else:
        max_norm = np.median(norms)
        
    if max_norm < 1e-8:
        scale = 1.0
    else:
        # Apply radius multiplier to ensure cameras fit strictly inside [-1,1]^3 [S1, unofficial]
        scale = 1.0 / (max_norm * radius_multiplier)
        
    # 6. Final Transform
    # Multiply rotation and translation by scale [S2, unofficial]
    T = T_base.copy()
    T[:3, :3] *= scale
    T[:3, 3] *= scale
    
    return T

def apply_transform(c2w_matrices, T):
    """
    Applies the similarity transform T to a set of camera matrices.
    """
    R_old = c2w_matrices[:, :3, :3]
    t_old = c2w_matrices[:, :3, 3]
    
    R_new = np.einsum('ij,njk->nik', T[:3,:3], R_old)
    t_new = np.einsum('ij,nj->ni', T[:3,:3], t_old) + T[:3,3]
    
    c2w_new = np.zeros_like(c2w_matrices)
    c2w_new[:, :3, :3] = R_new
    c2w_new[:, :3, 3] = t_new
    c2w_new[:, 3, 3] = 1.0
    
    return c2w_new
```

## Subtopics

### Full Normalization Pipeline
Combines camera-based similarity normalization and principal axes alignment [S2, unofficial]. First, a similarity transform $T_1$ is computed from cameras using `similarity_from_cameras` [S2, unofficial]. Cameras and points are transformed by $T_1$ [S2, unofficial]. Then, a principal axes transform $T_2$ is computed from the transformed points (using PCA) [S2, unofficial]. Cameras and points are transformed by $T_2$ [S2, unofficial]. The final transform is $T_2 @ T_1$ [S2, unofficial]. This ensures both camera-centric alignment and data-centric principal axis alignment [S2, unofficial].

## Operating characteristics

*   **Time Complexity**: $O(N)$ for extracting statistics (mean, norms) from $N$ cameras [G]. The matrix operations are constant time ($4 \times 4$) [G].
*   **Memory Complexity**: $O(N)$ to store the camera matrices and intermediate vectors [G].
*   **Strengths**:
    *   Ensures all scenes are normalized to a similar scale, which is critical for neural network training (e.g., Gaussian Splatting) to converge properly [S3, unofficial].
    *   Aligns the coordinate system to a canonical view (Y-up, Z-forward), simplifying downstream processing [S2, unofficial].
    *   Robust to global translation and rotation of the input dataset [G].
*   **Limitations**:
    *   Relies on the quality of the input camera poses. If poses are noisy or inconsistent, the "mean" directions may be skewed [G].
    *   Does not account for the internal structure of the scene (unlike PCA), which might be better for scenes with strong directional biases [G].
    *   The choice of `strict_scaling` vs `median` scaling affects the final volume; strict scaling is sensitive to outliers [G].
*   **When to use**: When training neural rendering models that require normalized input scales, or when preparing datasets for multi-scene training [G].
*   **When not to use**: When the absolute scale of the scene is physically meaningful and must be preserved (e.g., in photogrammetry for measurement) [G].

## Background

This method is a standard preprocessing step in modern neural rendering pipelines, particularly those based on 3D Gaussian Splatting. It addresses the issue that raw SfM (Structure from Motion) outputs have arbitrary scales and coordinate systems. The specific implementation details (Rodrigues' alignment, mean centering) are derived from practical implementations in libraries like `mrGSplat` [S2, unofficial] and research papers like FineSplat [S3, unofficial] and InfiniSplat [S4, unofficial]. The "Scale-aligned training" variant specifically addresses the misalignment between predicted depths and GT cameras in feed-forward models [S4, unofficial].

## Sources

[S1] jibo27/3DGS_Hierarchical_Training, https://github.com/jibo27/3DGS_Hierarchical_Training, fetched 2026-10-27 (unofficial)
[S2] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)
[S3] FineSplat: Fine Patches, Local Groups, Detailed Splats, https://arxiv.org/abs/2610.25011, fetched 2026-10-29 (unofficial)
[S4] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
