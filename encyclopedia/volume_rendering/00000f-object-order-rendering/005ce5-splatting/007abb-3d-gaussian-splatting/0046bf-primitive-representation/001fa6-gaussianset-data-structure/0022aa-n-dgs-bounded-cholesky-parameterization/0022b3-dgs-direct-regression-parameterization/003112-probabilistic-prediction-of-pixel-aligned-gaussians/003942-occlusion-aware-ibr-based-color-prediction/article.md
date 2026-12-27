# Occlusion-Aware IBR-based Color Prediction

Also called: IBR Color Prediction, Occlusion-Aware Color Prediction

## Overview
This method predicts the color of a 3D Gaussian primitive by aggregating information from multiple nearby reference frames, using monocular depth priors to filter out occluded regions [S1]. It addresses the problem of retrieving inaccurate color information from 2D reference images due to occlusions, which degrades rendering quality in generalizable Gaussian Splatting [S1]. It sets itself apart from direct regression methods by leveraging explicit visibility estimation to distinguish visible from invisible features, allowing the model to focus on visible views without manual thresholding [S1].

## How it works
**Inputs:**
*   3D Gaussian primitive $G_i$ with center $\mu_i$ [S1].
*   Set of $K$ nearby reference frames with camera centers $t_k$ [S1].
*   Monocular depth maps $D_r$ for the reference frames [S1].
*   Reference frame images [S1].

**Outputs:**
*   Spherical Harmonics (SH) coefficients representing the color $c_i$ of the Gaussian [S1].

**Data Structures:**
*   Local color window $c_{ik} \in \mathbb{R}^{W \times W \times 3}$: A 3D tensor of size $W \times W \times 3$ containing RGB values sampled from the reference frame $k$ [S1].
*   Visibility map $v_{ik} \in \mathbb{R}^{W \times W}$: A 2D tensor of size $W \times W$ containing visibility weights [S1].
*   Distance scalar $\delta_{ik} \in \mathbb{R}$ [S1].
*   Relative direction vector $\overrightarrow{\mathbf{\theta}}_{ik} \in \mathbb{R}^3$ [S1].

**Parameters:**
*   $K$: Number of nearby reference frames. Not given in the sources.
*   $W$: Window size for local color sampling. Effective choice is $W=3$ [S1].

**Steps:**
1.  **Projection:** For each reference frame $k \in \{1, \dots, K\}$, project the 3D Gaussian center $\mu_i$ to the 2D image plane of the reference frame [S1].
2.  **Local Color Sampling:** Sample a local color window $c_{ik}$ of size $W \times W \times 3$ from the reference frame image $k$, centered at the 2D projection of $\mu_i$ [S1]. This integrates 2D texture information and enhances robustness against noisy 3D Gaussian locations [S1].
3.  **Depth Retrieval:** Bilinearly retrieve the monocular depth map $D_r$ as pseudo ground truth at the 2D projection location [S1].
4.  **Distance Calculation:** Compute the Euclidean distance $\delta_{ik}$ between the Gaussian center $\mu_i$ and the reference camera center $t_k$:
    $$ \delta_{ik} = \|\mu_i - t_k\|_2 $$
    [S1]
5.  **Visibility Estimation:** Estimate the visibility map $v_{ik}$ for the window based on the difference between the projected depth and the retrieved monocular depth [S1]. The formula is:
    $$ v_{ik} = \frac{\delta_{ik} - d_{ik}}{\delta_{ik}} $$
    [S1]
    Here, $d_{ik}$ denotes the depth window corresponding to $c_{ik}$ [S1]. This step eliminates invisibility projections based on depth priors [S1].
6.  **Relative Direction Calculation:** Compute the normalized relative direction vector $\overrightarrow{\mathbf{\theta}}_{ik}$ from the camera to the Gaussian:
    $$ \overrightarrow{\mathbf{\theta}}_{ik} = \frac{\mu_i - t_k}{\|\mu_i - t_k\|_2} $$
    [S1]
7.  **Aggregation:** Pass the collected features from all $K$ frames through an aggregation module $\mathcal{M}$ to derive the final Gaussian color $c_i$ [S1]. The module $\mathcal{M}$ is implemented as a three-layer Multi-Layer Perceptron (MLP) with a width of 64 [S1]. The input to $\mathcal{M}$ is the set of tuples $\{c_{ik}, v_{ik}, \delta_{ik}, \overrightarrow{\mathbf{\theta}}_{ik}\}_{k=1}^{K}$ [S1].
8.  **SH Representation:** The output of $\mathcal{M}$ is represented as Spherical Harmonics (SH) coefficients to model view-dependent color [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def project_2d(point_3d, intrinsics, extrinsics):
    # Standard pinhole projection: uv = K * R * [P|t] * [point; 1]
    # Returns 2D coordinates (u, v)
    pass

def bilinear_sample(tensor, u, v, window_size):
    # Samples window_size x window_size region at (u, v)
    pass

def linear(x, out_dim):
    # Standard linear transformation: y = Wx + b
    pass

def relu(x):
    return np.maximum(0, x)

def occlusion_aware_color_prediction(mu_i, ref_frames, W=3, SH_DIM=45):
    """
    Predicts Gaussian color using occlusion-aware IBR.
    
    Args:
        mu_i: 3D center of the Gaussian (3,)
        ref_frames: List of K reference frame data structures.
                    Each frame contains:
                    - 'image': H x W_img x 3 tensor
                    - 'depth': H x W_img tensor (monocular depth map D_r)
                    - 'camera_center': 3D position t_k (3,)
                    - 'intrinsics': Camera intrinsic matrix
                    - 'extrinsics': Camera extrinsic matrix
        W: Window size for sampling (default 3).
        SH_DIM: Number of SH coefficients (default 45 for degree 2).
        
    Returns:
        sh_coeffs: Spherical Harmonics coefficients for the Gaussian color.
    """
    features = []
    
    for frame in ref_frames:
        t_k = frame['camera_center']
        img_k = frame['image']
        depth_k = frame['depth']
        
        # 1. Project mu_i to 2D
        u_k, v_k = project_2d(mu_i, frame['intrinsics'], frame['extrinsics'])
        
        # 2. Sample local color window c_ik
        c_ik = bilinear_sample(img_k, u_k, v_k, W)  # Shape: (W, W, 3)
        
        # 3. Retrieve monocular depth window d_ik
        d_ik = bilinear_sample(depth_k, u_k, v_k, W)  # Shape: (W, W)
        
        # 4. Calculate distance delta_ik
        delta_ik = np.linalg.norm(mu_i - t_k)
        
        # 5. Estimate visibility map v_ik
        v_ik = (delta_ik - d_ik) / delta_ik  # Shape: (W, W)
        
        # 6. Calculate relative direction theta_ik
        theta_ik = (mu_i - t_k) / np.linalg.norm(mu_i - t_k)
        
        features.append({
            'c_ik': c_ik,
            'v_ik': v_ik,
            'delta_ik': delta_ik,
            'theta_ik': theta_ik
        })
        
    # Flatten and concatenate features from all K frames
    flat_c = np.concatenate([f['c_ik'].flatten() for f in features])
    flat_v = np.concatenate([f['v_ik'].flatten() for f in features])
    flat_delta = np.array([f['delta_ik'] for f in features])
    flat_theta = np.concatenate([f['theta_ik'] for f in features])
    
    input_tensor = np.concatenate([flat_c, flat_v, flat_delta, flat_theta])
    
    # 7. Aggregation via 3-layer MLP of width 64
    x = relu(linear(input_tensor, 64))
    x = relu(linear(x, 64))
    sh_coeffs = linear(x, SH_DIM)
    
    return sh_coeffs
```

**Edge Cases and Pitfalls:**
*   **Precision:** Bilinear retrieval of depth and color requires careful handling of boundary conditions if the projection falls outside the image frame [G].
*   **Visibility Range:** The visibility formula $v_{ik} = (\delta_{ik} - d_{ik})/\delta_{ik}$ yields values in $(-\infty, 1]$ [S1]. If $d_{ik} > \delta_{ik}$, visibility becomes negative, indicating the Gaussian is behind the observed surface [S1]. Implementations typically clamp $v_{ik}$ to $[0, 1]$ or rely on the MLP to learn appropriate weighting [G].
*   **Depth Ambiguity:** The method uses monocular depth as pseudo ground truth to guide visibility estimation [S1]. The aggregation module $\mathcal{M}$ learns to down-weight inconsistent depth signals rather than discarding projections via a fixed threshold [S1].

## Operating characteristics
*   **Time Complexity:** Linear in $K$ and $W^2$, as each Gaussian requires $K$ projections, $2K$ bilinear samples, and a single MLP forward pass [S1].
*   **Memory Complexity:** Stores $K$ local color windows, $K$ visibility maps, and intermediate feature vectors during the forward pass [S1].
*   **Strengths:** Improves robustness against noisy 3D Gaussian locations by integrating 2D texture information. Effectively distinguishes occlusion-caused features using depth priors, enhancing rendering quality without manual thresholding [S1].
*   **Limitations:** Relies on the quality and alignment of monocular depth estimates. Requires access to reference frames and their depth maps [S1].
*   **When to use:** When generalizable Gaussian Splatting suffers from occlusion artifacts and inaccurate color retrieval from 2D references [S1].
*   **When not to use:** If monocular depth priors are unavailable or highly unreliable [G].

## Background
This method is part of the EVolSplat framework, introduced in "EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis" [S1]. It addresses issues in generalizable Gaussian Splatting where occlusions lead to inaccurate color information [S1]. The method extends projection locations into local sample windows and leverages depth priors to eliminate invisibility projections [S1].

## Sources
[S1] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
