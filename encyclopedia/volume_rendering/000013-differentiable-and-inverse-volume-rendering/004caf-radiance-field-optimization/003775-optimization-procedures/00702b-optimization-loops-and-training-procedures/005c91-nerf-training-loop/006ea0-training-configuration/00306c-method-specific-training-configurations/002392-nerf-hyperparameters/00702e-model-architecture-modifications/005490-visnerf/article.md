# ViSNeRF

Also called: ViSNeRF (Vector-matrix and Tensor factorization for Neural Radiance Fields)

## Overview
ViSNeRF is a hybrid neural radiance field method designed for the efficient synthesis of visualizations from dynamic volumetric scenes with arbitrary adjustable parameters (e.g., time, isovalue, transfer functions) [S1]. It solves the scalability problem of high-dimensional radiance fields by combining explicit spatial feature grids with implicit MLP decoders, utilizing block-term tensor decomposition for the 3D spatial volume and CANDECOMP/PARAFAC (CP) decomposition for the K-dimensional parameter space [S1]. Unlike sibling methods that rely solely on fully implicit networks or fully explicit grids, ViSNeRF achieves a balance of memory efficiency and visual quality by factorizing the $(3+K)$-D representation into compact components, reducing complexity from $O(N^3 M^K)$ to $O(N^2 M)$ [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of training images (DVR or IR) with known camera poses, ray origins, directions, RGB values, and scene parameters ($p_0, p_1, \dots$) defining the specific frame [S1].
*   **Outputs:** Synthesized visualization images (DVR or IR) for novel viewpoints and interpolated parameter values [S1].

**Data Structures**
The model maintains three primary explicit feature structures and two implicit decoders:

1.  **Spatial Feature Grid ($T^3$):**
    *   **Layout:** Factorized into vector-matrix pairs [S1].
    *   **Density Components:** $R_\sigma = 16$ components [S1]. Each component consists of a spatial matrix $M \in \mathbb{R}^{H \times W}$ (or $X \times Y$, etc.) and a spatial vector $v \in \mathbb{R}^{L}$ (where $L$ is the remaining dimension length) [S1].
    *   **Color Components:** $R_c = 48$ components with the same structure [S1].
    *   **Total Spatial Components:** $R_s = R_\sigma + R_c = 64$ [S1].
    *   **Resolution:** Initialized at $N \times N \times N$ (e.g., $128^3$), potentially increasing to $300^3$ for complex scenes; dimensions match the bounding box aspect ratio and are not necessarily cubic [S1].

2.  **Parameter Feature Grid ($T^K$):**
    *   **Layout:** Factorized into $K$ vectors per component [S1].
    *   **Dimensions:** $M^K$, where $M$ is the number of distinct values for each parameter in the training set [S1].
    *   **Components:** $R_p = 4$ one-rank components; each component is the outer product of $K$ vectors, one for each parameter dimension [S1].

3.  **Implicit Decoders:**
    *   **Color MLP ($g_c$):** One hidden layer, 128 channels [S1].
    *   **Density MLP ($g_\sigma$):** One hidden layer, 128 channels [S1].
    *   Both are fully connected networks [S1].

**Numbered Steps**

1.  **Ray Casting:** Cast rays from screen pixels toward the scene from camera locations [S1]. For each pixel, define the ray origin $\mathbf{o}$ and direction $\mathbf{d}$, and associate the specific scene parameters $\mathbf{p} = (p_0, p_1, \dots)$ for the target frame [S1].
2.  **Sampling:** Estimate the integral along the ray using stratified sampling [S1]. Select $n$ sample points $t_i$ along the ray segment $[t_n, t_f]$ [S1]. Calculate step size $\delta_i = t_{i+1} - t_i$ [S1].
3.  **Feature Retrieval (Spatial):** For a sample point $\mathbf{x}_i = \mathbf{o} + t_i \mathbf{d}$: Retrieve features from the spatial factorization $T^3$ [S1]. For each component $r \in \{1, \dots, R_s\}$, perform element-wise multiplication between the sampled spatial matrix $M$ and the sampled spatial vector $v$ corresponding to the coordinates of $\mathbf{x}_i$ [S1]. Concatenate the outcomes of these multiplications to form the spatial feature vector $f_{\text{spatial}}$ [S1].
4.  **Feature Retrieval (Parameter):** Retrieve features from the parameter factorization $T^K$ [S1]. For each component $r \in \{1, \dots, R_p\}$, perform element-wise multiplication between the sampled parameter vectors $v^1_r, v^2_r, \dots, v^K_r$ corresponding to the parameters $\mathbf{p}$ [S1]. Concatenate these products to form the parameter feature vector $f_{\text{param}}$ [S1].
5.  **Feature Combination:** Combine $f_{\text{spatial}}$ and $f_{\text{param}}$ [S1]. The source describes concatenating the outcomes of spatial and parameter multiplications; specifically, the final feature input to the decoders integrates the products from the three spatial pairs (XY, XZ, YZ) and the parameter vector product [S1]. Let $f_\sigma$ be the density feature and $f_c$ be the color feature derived from this combination [S1].
6.  **Decoding:** Encode the viewing direction $\mathbf{d}$ using Spherical Harmonics (SH): $E_{SH}(\mathbf{d})$ [S1]. Encode the spatial position $\mathbf{x}_i$ using Positional Encoding (PE): $E_P(\mathbf{x}_i)$ [S1]. Compute density: $\sigma_i = g_\sigma(f_\sigma, E_P(\mathbf{x}_i))$ [S1]. Compute color: $\mathbf{c}_i = g_c(f_c, E_{SH}(\mathbf{d}))$ [S1].
7.  **Volume Rendering:** Compute transmittance: $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [S1]. Compute ray color:
    $$ \hat{C}(r) = \sum_{i=1}^{n} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    [S1]
8.  **Loss Computation:** Compute Reconstruction Loss ($L_{REC}$): Mean Squared Error (MSE) between $\hat{C}(r)$ and ground truth color [S1]. Compute L1 Norm Loss ($L_{L1}$):
    $$ L_{L1} = \begin{cases} \sum ||1 - w|| & \text{if } W \in v_p \text{ (parameter vectors)} \\ \sum \frac{||w||_1}{|W|} & \text{otherwise} \end{cases} $$
    where $W$ are weights in vectors/matrices; parameter vector weights are initialized/regularized to 1 [S1]. Compute Total Variation Loss ($L_{TV}$):
    $$ L_{TV} = L_{TV1} + L_{TV2} $$
    $$ L_{TV1} = \frac{1}{|V||Q|l} \sum_{v,q,i} ||v_{i,q} - v_{i-1,q}||_2 $$
    $$ L_{TV2} = \frac{1}{|M||Q|hw} \sum_{M,q,i,j} \left( ||M_{q,i,j} - M_{q,i-1,j}||_2^2 + ||M_{q,i,j} - M_{q,i,j-1}||_2^2 \right) $$
    where $v$ are vectors, $M$ are matrices, $Q$ is channels, $l$ is vector length, and $h,w$ are matrix dimensions [S1]. Total Loss: $L = L_{REC} + \lambda_1 L_{L1} + \lambda_2 L_{TV}$ [S1].
9.  **Optimization:** Update matrices, vectors, and MLPs using Adam optimizer ($\beta_1=0.9, \beta_2=0.99$) [S1]. Apply dynamic bounding box shrinking and voxel skipping starting at iteration 2,000 [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def positional_encoding(x, min_deg=0, max_deg=6, base_freq=2.0):
    """Standard positional encoding [G]."""
    scales = torch.tensor([base_freq ** i for i in range(min_deg, max_deg)], device=x.device)
    scaled_x = x.unsqueeze(-1) * scales
    return torch.cat([torch.sin(scaled_x), torch.cos(scaled_x)], dim=-1)

def spherical_harmonics_encoding(d, degree=4):
    """Standard SH encoding [G]."""
    d = d / (torch.norm(d, dim=-1, keepdim=True) + 1e-8)
    coeffs = []
    for l in range(degree + 1):
        for m in range(-l, l + 1):
            if m == 0:
                coeffs.append(torch.sqrt((2 * l + 1) / (4 * torch.pi)) * torch.special.legendre(l)(d[:, 2]))
            else:
                coeffs.append(torch.special.legendre(l)(d[:, 2]) * torch.cos(m * torch.atan2(d[:, 1], d[:, 0])))
    return torch.cat(coeffs, dim=-1)

class ViSNeRF(nn.Module):
    def __init__(self, spatial_res, param_dims, R_sigma, R_color, R_param, hidden_dim=128):
        super().__init__()
        self.R_sigma = R_sigma
        self.R_color = R_color
        self.R_param = R_param
        self.spatial_res = spatial_res
        X, Y, Z = spatial_res

        # Spatial Feature Grid Factorization (Block-term)
        # Density: R_sigma components of (Matrix x Vector)
        self.density_M_XY = nn.Parameter(torch.randn(R_sigma, X, Y))
        self.density_M_XZ = nn.Parameter(torch.randn(R_sigma, X, Z))
        self.density_M_YZ = nn.Parameter(torch.randn(R_sigma, Y, Z))
        self.density_v_X = nn.Parameter(torch.randn(R_sigma, X))
        self.density_v_Y = nn.Parameter(torch.randn(R_sigma, Y))
        self.density_v_Z = nn.Parameter(torch.randn(R_sigma, Z))

        # Color: R_color components
        self.color_M_XY = nn.Parameter(torch.randn(R_color, X, Y))
        self.color_M_XZ = nn.Parameter(torch.randn(R_color, X, Z))
        self.color_M_YZ = nn.Parameter(torch.randn(R_color, Y, Z))
        self.color_v_X = nn.Parameter(torch.randn(R_color, X))
        self.color_v_Y = nn.Parameter(torch.randn(R_color, Y))
        self.color_v_Z = nn.Parameter(torch.randn(R_color, Z))

        # Parameter Feature Grid Factorization (CP)
        # T^K = sum_r (v^1_r o v^2_r o ... o v^K_r)
        self.param_vectors = nn.ParameterList([
            nn.Parameter(torch.randn(R_param, M)) for M in param_dims
        ])

        # Implicit Decoders
        pe_dim = 6 * 2 * 3
        sh_dim = (4 + 1) ** 2
        input_dim = R_sigma + R_param + pe_dim
        self.g_sigma = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        input_dim_c = R_color + R_param + sh_dim
        self.g_c = nn.Sequential(
            nn.Linear(input_dim_c, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )

    def get_spatial_features(self, x_coords, component_type='density'):
        x_idx, y_idx, z_idx = x_coords[:, 0].long(), x_coords[:, 1].long(), x_coords[:, 2].long()
        if component_type == 'density':
            M_XY, M_XZ, M_YZ = self.density_M_XY, self.density_M_XZ, self.density_M_YZ
            v_X, v_Y, v_Z = self.density_v_X, self.density_v_Y, self.density_v_Z
            R = self.R_sigma
        else:
            M_XY, M_XZ, M_YZ = self.color_M_XY, self.color_M_XZ, self.color_M_YZ
            v_X, v_Y, v_Z = self.color_v_X, self.color_v_Y, self.color_v_Z
            R = self.R_color

        v_X_g = v_X[:, x_idx].transpose(0, 1)
        v_Y_g = v_Y[:, y_idx].transpose(0, 1)
        v_Z_g = v_Z[:, z_idx].transpose(0, 1)

        term_XY = M_XY[:, x_idx, y_idx] * v_Z_g
        term_XZ = M_XZ[:, x_idx, z_idx] * v_Y_g
        term_YZ = M_YZ[:, y_idx, z_idx] * v_X_g

        return term_XY + term_XZ + term_YZ

    def get_param_features(self, param_indices):
        param_feat = torch.ones(param_indices[0].shape[0], self.R_param, device=param_indices[0].device)
        for k, idx in enumerate(param_indices):
            v_k = self.param_vectors[k][:, idx].transpose(0, 1)
            param_feat = param_feat * v_k
        return param_feat

    def forward(self, x_coords, param_indices, view_dirs):
        f_sigma_spatial = self.get_spatial_features(x_coords, 'density')
        f_color_spatial = self.get_spatial_features(x_coords, 'color')
        f_param = self.get_param_features(param_indices)

        pe_x = positional_encoding(x_coords)
        sh_d = spherical_harmonics_encoding(view_dirs)

        sigma = self.g_sigma(torch.cat([f_sigma_spatial, f_param, pe_x], dim=1)).squeeze(-1)
        color = self.g_c(torch.cat([f_color_spatial, f_param, sh_d], dim=1))
        return sigma, color

    def compute_loss(self, sigma, color, gt_color):
        l_rec = F.mse_loss(color, gt_color)

        l1_loss = 0.0
        for name, param in self.named_parameters():
            if 'param_vectors' in name:
                l1_loss += torch.sum(torch.abs(1 - param))
            else:
                l1_loss += torch.sum(torch.abs(param)) / param.numel()

        tv1 = 0.0
        for v in [self.density_v_X, self.density_v_Y, self.density_v_Z,
                  self.color_v_X, self.color_v_Y, self.color_v_Z]:
            diff = v[:, 1:] - v[:, :-1]
            tv1 += torch.sum(torch.norm(diff, dim=0)) / (v.shape[0] * v.shape[1])

        tv2 = 0.0
        for M in [self.density_M_XY, self.density_M_XZ, self.density_M_YZ,
                  self.color_M_XY, self.color_M_XZ, self.color_M_YZ]:
            diff_h = M[:, 1:, :] - M[:, :-1, :]
            diff_w = M[:, :, 1:] - M[:, :, :-1]
            tv2 += torch.sum(diff_h**2) / (M.shape[0] * M.shape[1] * M.shape[2])
            tv2 += torch.sum(diff_w**2) / (M.shape[0] * M.shape[1] * M.shape[2])

        l_tv = tv1 + tv2
        lambda1 = 1e-4
        lambda2 = 1.0
        return l_rec + lambda1 * l1_loss + lambda2 * l_tv
```

**Parameters**
*   **Spatial Resolution ($N$):** Initial $128^3$ [S1].
*   **Low-rank Components ($R$):** $R_\sigma = 16$ (density), $R_c = 48$ (color), $R_p = 4$ (parameter) [S1].
*   **MLP Hidden Dim:** 128 channels [S1].
*   **Batch Size:** 4096 [S1].
*   **Samples per Ray:** 192 (initial), 512 (if grid is $300^3$) [S1].
*   **Optimizer:** Adam ($\beta_1=0.9, \beta_2=0.99$) [S1].
*   **Learning Rate:** 0.02 for matrices/vectors, 0.001 for MLPs [S1].
*   **L1 Weight ($\lambda_1$):** $10^{-4}$ initially, $10^{-5}$ after 2,000 iterations [S1].
*   **TV Weight ($\lambda_2$):** 1.0 [S1].
*   **Training Iterations:** 30,000 for static, 90,000 for dynamic [S1].

**Edge Cases and Pitfalls**
*   **Noise:** Without L1 and TV regularization, excessive noise and film grains appear in spatial matrices and images [S1].
*   **Memory:** High-resolution datasets (e.g., 1024x1024) require significant RAM (~29 GB for ray storage alone); ViSNeRF filters rays not intersecting the bounding box to reduce runtime RAM [S1].
*   **Hardware:** Minimum 32 GB RAM and 10 GB VRAM recommended; 64 GB RAM and 16 GB VRAM ideal [S1].
*   **Bounding Box:** Empty voxels must be handled; a mask volume is created at iteration 2,000 to shrink the bounding box and enable voxel skipping [S1].

## Operating characteristics
*   **Time Complexity:** Factorization reduces spatial complexity from $O(N^3)$ to $O(N^2)$ and parameter complexity from $O(M^K)$ to $O(M)$, resulting in overall $O(N^2 M)$ [S1].
*   **Memory Complexity:** Reduced from $O(N^3 M^K)$ to $O(N^2 M)$ [S1].
*   **Performance:** ViSNeRF is the fastest among compared methods (InSituNet, CoordNet, StyleGAN2, EG3D) for training time [S1]. It is the slowest for inference time, with frame rates dropping substantially for 1024x1024 images (at least 1.86 FPS for 256x256) [S1].
*   **Strengths:** High visualization quality (PSNR/SSIM) with significantly reduced training data (95% less than InSituNet) and smaller model size than most baselines [S1]. Supports super-resolution synthesis [S1].
*   **Limitations:** High VRAM/RAM requirements compared to traditional DVR/IR. Slow inference speed for high resolutions [S1].

## Background
ViSNeRF was introduced in the paper "ViSNeRF: Efficient Multidimensional Neural Radiance Field Representation for Visualization Synthesis of Dynamic Volumetric Scenes" [S1]. It addresses the need for efficient visualization of dynamic volumetric scenes (e.g., scientific simulations) by extending the NeRF framework with tensor factorization techniques (TensoRF, K-Planes) to handle arbitrary parameters [S1].

## Sources
[S1] ViSNeRF: Efficient Multidimensional Neural Radiance Field Representation for Visualization Synthesis of Dynamic Volumetric Scenes, https://doi.org/10.1109/pacificvis64226.2025.00029, fetched 2026-10-26
