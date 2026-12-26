# Spacetime Gaussian Feature Splatting

Also called: Spacetime Gaussians

## Overview
Spacetime Gaussian Feature Splatting (STG) is a dynamic scene representation that extends 3D Gaussian Splatting into the 4D spacetime domain to enable real-time novel view synthesis of dynamic scenes [S2]. It solves the problem of modeling temporal evolution, emerging/vanishing content, and complex motion by parameterizing Gaussian attributes (position, rotation, opacity) as functions of time, while replacing spherical harmonics with a compact neural feature representation [S2]. Unlike sibling methods that rely on deformation fields or linear motion models, STG uses explicit polynomial parameterization for motion and a lightweight MLP for view/time-dependent appearance, offering superior temporal stability and lower memory consumption compared to training independent 3DGS models [S1, S2].

## How it works
### Inputs and Outputs
**Inputs:** Multi-view video sequences (images and camera poses) across multiple timestamps [S2]. Initialization uses Structure-from-Motion (SfM) sparse point clouds from all available timestamps [S2].
**Outputs:** A set of Spacetime Gaussians (STGs) and a small Multi-Layer Perceptron (MLP) $\Phi$, capable of rendering photorealistic images at novel viewpoints and arbitrary timestamps [S2].

### Data Structures
Each Spacetime Gaussian $i$ stores the following parameters:
1.  **Spatial Opacity:** $\sigma_{is} \in \mathbb{R}$ (time-independent base opacity) [S2].
2.  **Temporal Opacity Parameters:** $\mu_{\tau i} \in \mathbb{R}$ (temporal center), $s_{\tau i} \in \mathbb{R}$ (temporal scaling) [S2].
3.  **Position:** $\mu_i \in \mathbb{R}^3$ (initial 3D position) [S2].
4.  **Motion Coefficients:** $\{b_{i,k}\}_{k=0}^{n_p} \subset \mathbb{R}^3$ (polynomial coefficients for position trajectory) [S2].
5.  **Rotation:** $q_i \in \mathbb{R}^4$ (initial quaternion) [S2].
6.  **Rotation Coefficients:** $\{c_{i,k}\}_{k=0}^{n_q} \subset \mathbb{R}$ (scalar polynomial coefficients for rotation trajectory) [S2].
7.  **Scaling:** $s_i \in \mathbb{R}^3$ (3D scaling vector, time-independent) [S2].
8.  **Features:** $f_i(t) \in \mathbb{R}^9$ (time-dependent features, see below) [S2].
    *   $f_{base} \in \mathbb{R}^3$: Base RGB color.
    *   $f_{dir} \in \mathbb{R}^3$: View-direction dependent features.
    *   $f_{time} \in \mathbb{R}^3$: Time-dependent features [S2].
9.  **MLP $\Phi$:** A shallow, narrow network mapping splatted features and view direction to final color [S2].

### Formulas and Definitions
**Temporal Opacity:**
The temporal opacity $\sigma_i(t)$ is modeled using a 1D Gaussian function [S2]:
$$ \sigma_i(t) = \sigma_{is} \exp \left( -s_{\tau i} |t - \mu_{\tau i}|^2 \right) $$
where $\sigma_{is}$ is the spatial opacity, $\mu_{\tau i}$ is the timestamp of maximum visibility, and $s_{\tau i}$ controls the effective duration [S2].

**Position Trajectory:**
The position $\mu_i(t)$ at time $t$ is defined by a polynomial [S2]:
$$ \mu_i(t) = \sum_{k=0}^{n_p} b_{i,k} (t - \mu_{\tau i})^k $$
In implementation, $n_p = 3$ [S2].

**Rotation Trajectory:**
The rotation is parameterized by a quaternion $q_i(t)$ using a polynomial [S2]:
$$ q_i(t) = \sum_{k=0}^{n_q} c_{i,k} (t - \mu_{\tau i})^k $$
where $c_{i,k} \in \mathbb{R}$ are scalar polynomial coefficients [S2]. In implementation, $n_q = 1$ [S2]. The resulting quaternion $q_i(t)$ is normalized and converted to a rotation matrix $R_i(t)$ [S2].

**Covariance:**
The scaling matrix $S_i$ is kept time-independent [S2]. The covariance matrix $\Sigma_i(t)$ is computed as [S2]:
$$ \Sigma_i(t) = R_i(t) S_i S_i^T R_i^T(t) $$
where $S_i$ is a diagonal matrix parameterized by $s_i$ [S2].

**Spacetime Opacity:**
The opacity of an STG at spacetime point $(x, t)$ is [S2]:
$$ \alpha_i(t) = \sigma_i(t) \exp \left( -\frac{1}{2} (x - \mu_i(t))^T \Sigma_i(t)^{-1} (x - \mu_i(t)) \right) $$

**Projection:**
The 3D Gaussian is projected to 2D image space [S2]. Let $W$ be the viewing transformation and $K$ be the projection matrix [S2]. The 2D center $\mu^{2D}_i$ and covariance $\Sigma^{2D}_i$ are [S2]:
$$ \mu^{2D}_i = \left( K \left( \frac{W \mu_i(t)}{(W \mu_i(t))_z} \right) \right)_{1:2} $$
$$ \Sigma^{2D}_i = \left( J W \Sigma_i(t) W^T J^T \right)_{1:2,1:2} $$
where $J$ is the Jacobian of the projective transformation [S2].

**Feature Splatting:**
The feature vector $f_i(t)$ for each STG is constructed as [S2]:
$$ f_i(t) = \left[ f_{base}, f_{dir}, (t - \mu_{\tau i}) f_{time} \right]^T \in \mathbb{R}^9 $$
During rasterization, features are splatted to the image plane [S2]. At each pixel, the splatted features are split into $F_{base}, F_{dir}, F_{time}$ [S2].

**Rendering:**
The final color $I$ is computed by volume rendering the splatted features through the MLP $\Phi$, which takes the view direction $r$ as input [S2]:
$$ I = F_{base} + \Phi(F_{dir}, F_{time}, r) $$
If the "lite-version" is used, $\Phi$ is dropped, and $I = F_{base}$ [S2].

### Numbered Steps
1.  **Initialization:** Initialize STGs using SfM sparse point clouds from all available timestamps [S2].
2.  **Training Loop:**
    a. Sample a timestamp $t$ and camera pose.
    b. Compute time-dependent parameters $\mu_i(t)$, $R_i(t)$, and $\sigma_i(t)$ using the polynomial and Gaussian formulas [S2].
    c. Project STGs to 2D and rasterize features $f_i(t)$ to the image plane using differentiable splatting [S2].
    d. Compute final pixel colors using the MLP $\Phi$ (or directly from $F_{base}$ in lite-version) [S2].
    e. Calculate loss: $L = L_{L1} + L_{D-SSIM}$ between rendered and ground truth images [S2].
    f. Backpropagate gradients to optimize STG parameters and $\Phi$ using Adam optimizer [S2].
3.  **Density Control:** Interleave training with aggressive pruning to reduce Gaussian count and model size [S2].
4.  **Guided Sampling (Optional):**
    a. After training loss stabilizes, identify pixels with large errors [S2].
    b. Aggregate errors patch-wise to prioritize substantial errors [S2].
    c. Use coarse depth maps to determine depth ranges for these patches [S2].
    d. Sample new Gaussians uniformly along rays within these depth ranges, adding small noise to centers [S2].
    e. Repeat this process no more than 3 times [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_stg_parameters(stg, t):
    """Computes time-dependent attributes for a Spacetime Gaussian."""
    # Temporal Opacity
    temporal_opacity = stg.sigma_is * math.exp(-stg.s_tau_i * (t - stg.mu_tau_i)**2)
    
    # Position (n_p = 3)
    pos = [0.0, 0.0, 0.0]
    for k in range(4):
        for dim in range(3):
            pos[dim] += stg.b[k][dim] * (t - stg.mu_tau_i)**k
            
    # Rotation (n_q = 1)
    # q_i(t) = sum_{k=0}^{1} c_{i,k} (t - mu_tau_i)^k, c_{i,k} in R
    quat = [0.0, 0.0, 0.0, 0.0]
    for k in range(2):
        for dim in range(4):
            quat[dim] += stg.c[k][dim] * (t - stg.mu_tau_i)**k
    norm = math.sqrt(sum(q**2 for q in quat))
    quat = [q / norm for q in quat]
    rot_matrix = quaternion_to_rotation_matrix(quat)
    
    # Covariance (S_i is time-independent)
    S_i = [[stg.s_i[0], 0, 0], [0, stg.s_i[1], 0], [0, 0, stg.s_i[2]]]
    Sigma_t = mat_mul(mat_mul(rot_matrix, mat_mul(S_i, transpose(S_i))), transpose(rot_matrix))
    
    return temporal_opacity, pos, Sigma_t

def quaternion_to_rotation_matrix(q):
    """Standard conversion from normalized quaternion to 3x3 rotation matrix."""
    w, x, y, z = q
    return [
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
    ]

def project_2d(mu_3d, W, K):
    """mu_2d = (K((W mu)/(W mu)_z))_{1:2}"""
    w_mu = mat_vec_mul(W, mu_3d + [1.0])
    w_mu_z = w_mu[2]
    w_mu_norm = [v / w_mu_z for v in w_mu[:3]]
    k_w_mu = mat_vec_mul(K, w_mu_norm + [1.0])
    return k_w_mu[:2]

def project_covariance(Sigma_3d, W, J):
    """Sigma_2d = (J W Sigma W^T J^T)_{1:2,1:2}"""
    temp = mat_mul(mat_mul(mat_mul(J, mat_mul(W, Sigma_3d)), transpose(W)), transpose(J))
    return [[temp[0][0], temp[0][1]], [temp[1][0], temp[1][1]]]

def rasterize_gaussian(features_img, alphas_img, mu_2d, Sigma_2d, alpha_2d, f_t):
    """Standard alpha blending for a single Gaussian."""
    std_dev = [math.sqrt(Sigma_2d[0][0]), math.sqrt(Sigma_2d[1][1])]
    bbox = [
        max(0, int(mu_2d[0] - 3*std_dev[0])),
        max(0, int(mu_2d[1] - 3*std_dev[1])),
        min(features_img.shape[0], int(mu_2d[0] + 3*std_dev[0])),
        min(features_img.shape[1], int(mu_2d[1] + 3*std_dev[1]))
    ]
    for y in range(bbox[0], bbox[2]):
        for x in range(bbox[1], bbox[3]):
            dx = x - mu_2d[0]
            dy = y - mu_2d[1]
            pdf = math.exp(-0.5 * (dx**2/Sigma_2d[0][0] + dy**2/Sigma_2d[1][1]))
            alpha = alpha_2d * pdf
            alpha = min(alpha, 0.999)
            alpha_prev = alphas_img[y][x]
            weight = alpha * (1 - alpha_prev)
            alphas_img[y][x] = alpha_prev + weight
            for c in range(9):
                features_img[y][x][c] = features_img[y][x][c] * (1 - weight) + f_t[c] * weight
    return features_img, alphas_img

def feature_splatting(stgs, camera, t):
    """Rasterizes Spacetime Gaussians to image space."""
    H, W = camera.resolution
    features_img = [[[0.0]*9 for _ in range(W)] for _ in range(H)]
    alphas_img = [[0.0]*W for _ in range(H)]
    
    # Sort STGs by depth (z-coordinate after projection)
    projected_depths = []
    for stg in stgs:
        _, mu_t, _ = compute_stg_parameters(stg, t)
        w_mu = mat_vec_mul(camera.W, mu_t + [1.0])
        projected_depths.append((w_mu[2], stg))
    projected_depths.sort(key=lambda x: x[0], reverse=True)
    
    for _, stg in projected_depths:
        alpha_3d, mu_t, Sigma_t = compute_stg_parameters(stg, t)
        mu_2d = project_2d(mu_t, camera.W, camera.K)
        Sigma_2d = project_covariance(Sigma_t, camera.W, camera.J)
        alpha_2d = alpha_3d
        
        f_base = stg.f_base
        f_dir = stg.f_dir
        f_time = stg.f_time
        f_t = [f_base[i] for i in range(3)] + [f_dir[i] for i in range(3)] + [(t - stg.mu_tau_i) * f_time[i] for i in range(3)]
        
        features_img, alphas_img = rasterize_gaussian(features_img, alphas_img, mu_2d, Sigma_2d, alpha_2d, f_t)
        
    return features_img, alphas_img

def compute_view_directions(camera):
    """Returns view direction for each pixel."""
    H, W = camera.resolution
    dirs = [[[0.0]*3 for _ in range(W)] for _ in range(H)]
    for y in range(H):
        for x in range(W):
            dx = x - W/2
            dy = y - H/2
            dz = camera.focal_length
            norm = math.sqrt(dx**2 + dy**2 + dz**2)
            dirs[y][x] = [dx/norm, dy/norm, dz/norm]
    return dirs

def L1(pred, gt):
    """L1 loss."""
    return sum(abs(pred[y][x][c] - gt[y][x][c]) for y in range(len(pred)) for x in range(len(pred[0])) for c in range(3)) / (len(pred) * len(pred[0]) * 3)

def DSSIM(pred, gt):
    """Simplified D-SSIM loss."""
    mu_p = sum(pred[y][x][c] for y in range(len(pred)) for x in range(len(pred[0])) for c in range(3)) / (len(pred) * len(pred[0]) * 3)
    mu_g = sum(gt[y][x][c] for y in range(len(gt)) for x in range(len(gt[0])) for c in range(3)) / (len(gt) * len(gt[0]) * 3)
    sigma_p = math.sqrt(sum((pred[y][x][c] - mu_p)**2 for y in range(len(pred)) for x in range(len(pred[0])) for c in range(3)) / (len(pred) * len(pred[0]) * 3))
    sigma_g = math.sqrt(sum((gt[y][x][c] - mu_g)**2 for y in range(len(gt)) for x in range(len(gt[0])) for c in range(3)) / (len(gt) * len(gt[0]) * 3))
    return 1.0 - (2 * mu_p * mu_g + 1.0) * (2 * sigma_p * sigma_g + 1.0) / (mu_p**2 + mu_g**2 + 1.0) / (sigma_p**2 + sigma_g**2 + 1.0)

def MLP_phi(F_dir, F_time, view_dirs):
    """Shallow narrow MLP: linear projection + tanh."""
    x = [F_dir[y][x][c] + F_time[y][x][c] + view_dirs[y][x][c] for y in range(len(F_dir)) for x in range(len(F_dir[0])) for c in range(3)]
    out = [math.tanh(sum(x[i]*0.1 for i in range(len(x)))) for _ in range(3)]
    return [[[out[c] for _ in range(3)] for _ in range(len(F_dir[0]))] for _ in range(len(F_dir))]

def render(features_img, view_dirs):
    """Computes final color from splatted features."""
    F_base = [[[features_img[y][x][c] for c in range(3)] for x in range(len(features_img[0]))] for y in range(len(features_img))]
    F_dir = [[[features_img[y][x][c+3] for c in range(3)] for x in range(len(features_img[0]))] for y in range(len(features_img))]
    F_time = [[[features_img[y][x][c+6] for c in range(3)] for x in range(len(features_img[0]))] for y in range(len(features_img))]
    # Lite version: return F_base
    # return F_base
    phi_out = MLP_phi(F_dir, F_time, view_dirs)
    color = [[[F_base[y][x][c] + phi_out[y][x][c] for c in range(3)] for x in range(len(F_base[0]))] for y in range(len(F_base))]
    return color

def train_step(stgs, camera, gt_image, t):
    features, alphas = feature_splatting(stgs, camera, t)
    view_dirs = compute_view_directions(camera)
    pred_image = render(features, view_dirs)
    loss = L1(pred_image, gt_image) + DSSIM(pred_image, gt_image)
    # Backprop and optimizer step would follow in a real framework
    return loss

def mat_mul(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def mat_vec_mul(M, v):
    return [sum(M[i][j]*v[j] for j in range(len(v))) for i in range(len(M))]

def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]
```

### Parameters
*   **Polynomial degree for motion ($n_p$):** 3 [S2].
*   **Polynomial degree for rotation ($n_q$):** 1 [S2].
*   **Feature dimension:** 9 per STG (3 base, 3 dir, 3 time) [S2].
*   **Optimizer:** Adam [S2].
*   **Pruning:** More aggressive than standard 3DGS [S2].
*   **Guided Sampling:** Conducted no more than 3 times [S2].

### Edge Cases and Pitfalls
*   **Scaling Matrix:** The scaling matrix $S_i$ is kept time-independent. Applying time-conditioned functions to scaling did not observe improvement in rendering quality [S2].
*   **Temporal Flickering:** Training independent 3DGS models per frame causes flickering; STG resolves this by enforcing coherent movement via polynomials [S1].
*   **Sparse Initialization:** Areas with sparse Gaussians at initialization (often distant) are challenging to converge. Guided sampling is required to address this [S2].

## Operating characteristics
*   **Time Complexity:** Training time is 40-60 minutes for a 50-frame sequence on a single NVIDIA A6000 GPU [S2].
*   **Memory Complexity:** Significantly lower memory consumption than 3DGS, Plenoxels, and Nerfacto because a single model represents all frames [S1]. Feature size is 9 parameters per STG vs 48 for 3-degree Spherical Harmonics [S2].
*   **Rendering Speed:** 140 FPS at 1352 × 1014 resolution on the Neural 3D Video Dataset [S2]. 66 FPS at 8K resolution on an Nvidia RTX 4090 GPU (lite-version) [S2].
*   **Strengths:** Real-time high-resolution rendering, compact model size, better temporal stability than independent frame training, handles emerging/vanishing content [S2].
*   **Limitations:** Requires multi-view video input. Polynomial motion model may be less flexible than deformation fields for highly complex non-rigid deformations, though it offers higher quality than linear models [S2].
*   **When to use:** Real-time dynamic view synthesis where temporal consistency and rendering speed are critical [G].
*   **When not to use:** Scenes with extremely complex, non-polynomial motion that cannot be approximated by low-degree polynomials, or single-view dynamic reconstruction (STG is designed for multi-view) [G].

## Background
Spacetime Gaussian Feature Splatting was introduced by Zhan Li, Zhang Chen, Zhong Li, and Yi Xu from OPPO US Research Center and Portland State University in the paper "Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis" (arXiv:2312.16812v2, Apr 4 2024) [S2]. It builds upon 3D Gaussian Splatting by extending it to the 4D spacetime domain [S2]. The method addresses limitations of grid-like representations (e.g., K-Planes, HexPlane) which cannot fully adapt to dynamic scene structures, and linear motion models (e.g., 4D Gaussians) which are less expressive [S2].

## Sources
[S1] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26
[S2] Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis, https://huggingface.co/papers/2312.16812, fetched 2026-10-30
