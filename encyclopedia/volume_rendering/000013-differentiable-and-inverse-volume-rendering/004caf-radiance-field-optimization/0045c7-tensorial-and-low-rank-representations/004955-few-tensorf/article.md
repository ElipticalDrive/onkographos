# Few TensoRF
## Overview
Few TensoRF is a 3D reconstruction framework that combines the efficient tensor-based representation of [TensoRF](3026-tensorf.md) with frequency-driven regularization from [FreeNeRF](3027-freenerf.md) to improve stability and reconstruction quality under sparse input views [S1, unofficial]. It addresses the problem of high-frequency artifacts and bias that occur when TensoRF converges too rapidly on high-frequency components during few-shot training [S1, unofficial]. By applying a dynamic frequency mask to tensor components, Few TensoRF forces the model to prioritize low-frequency information in early training stages, enhancing data efficiency without sacrificing the fast training times characteristic of the parent method [S1, unofficial].

## How it works
**Inputs and Outputs:**
Inputs consist of a sparse set of images, camera poses, and intrinsics [G]. Outputs are the factorized radiance field grids and rendered novel views [S1, unofficial].

**Data Structures:**
The radiance field is modeled using two distinct grids employing Vector-Matrix (VM) decomposition: a geometry grid $G_\sigma$ for density $\sigma$ and an appearance grid $G_c$ for features [S1, unofficial]. Density is derived as $\sigma = \mathcal{G}_\sigma(\mathbf{x})$ and appearance features as $\mathcal{G}_c(\mathbf{x})$ [S1, unofficial]. Final color is computed as $c = S(\mathcal{G}_c(\mathbf{x}), \mathbf{d})$, where $\mathbf{d}$ is the viewing direction and $S$ is a pre-selected function like a small MLP or spherical harmonics [S1, unofficial].

**Tensor Decomposition:**
The appearance grid decomposes as $\mathcal{G}_c(\mathbf{x}) = \mathbf{B} \left( \bigoplus_{r=1}^{R_c} \bigoplus_{m \in XYZ} \mathcal{A}_{c,r}^m(\mathbf{x}) \right)$, where $\mathbf{B}$ is a global appearance dictionary, $R_c$ is the rank, and $\mathcal{A}$ are interpolated tensor components [S1, unofficial]. The density grid follows a similar VM structure: $\mathcal{G}_\sigma(\mathbf{x}) = \sum_{r=1}^{R_\sigma} \sum_{m \in XYZ} \mathcal{A}_{\sigma,r}^m(\mathbf{x})$ [S1, unofficial]. Each component $\mathcal{A}_r^m(\mathbf{x})$ is computed by linearly interpolating a 1D mode vector and bilinearly interpolating a 2D mode matrix [TensoRF](3026-tensorf.md).

**Frequency Masking:**
To mitigate over-fast convergence in high-frequency components, a dynamic frequency mask $\alpha(t, T, L)$ is applied to density components $A$ and appearance components $A_c$ [S1, unofficial]. The masked component is $A'_L(t, T; \mathbf{x}) = A_L(\mathbf{x}) \odot \alpha(t, T, L)$, where $\odot$ is element-wise multiplication [S1, unofficial]. The mask value for the $i$-th bit is $\alpha_i(t, T, L) = \begin{cases} 1 & \text{if } i \le \frac{t \cdot L}{T} \\ \frac{t \cdot L}{T} - \lfloor \frac{t \cdot L}{T} \rfloor & \text{if } \frac{t \cdot L}{T} + 3 < i \le \frac{t \cdot L}{T} + 6 \\ 0 & \text{if } i > \frac{t \cdot L}{T} + 6 \end{cases}$ [S1, unofficial]. Here $t$ is the current iteration, $T$ is total iterations, and $L$ is the component length [S1, unofficial]. If $t \ge T$, the mask returns a tensor of ones [S1, unofficial].

**Algorithm Steps:**
1. Initialize $G_\sigma$ and $G_c$ with VM decomposition factors [G].
2. For each training iteration $t$ from 1 to $T$:
   a. Sample rays and compute $\sigma(\mathbf{x})$ and $\mathcal{G}_c(\mathbf{x})$ via VM decomposition query [S1, unofficial].
   b. Compute $\alpha(t, T, L)$ for both density and appearance components based on $t$ and $T$ [S1, unofficial].
   c. Apply the mask to tensor factors $A$ and $A_c$ using element-wise multiplication [S1, unofficial].
   d. Render the image using differentiable volume rendering integration [G].
   e. Compute loss against ground truth images [G].
   f. Backpropagate and update the tensor factors [G].
3. Render novel views using the trained radiance field [S1, unofficial].

**Parameters:**
$T$ is the total training iterations, aligning with approximately 10–15 minutes of optimization [S1, unofficial]. $L$ is the length of the tensor component being masked [S1, unofficial]. $S$ is the color prediction function (MLP or SH) [S1, unofficial].

**Edge Cases and Pitfalls:**
Rapid convergence in high-frequency components hinders the exploration of low-frequency information, causing bias and undesired high-frequency artifacts in sparse scenarios [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def linear_interp_1d(vec, coord):
    """Linear interpolation of a 1D vector at coordinate coord."""
    coord = torch.clamp(coord, 0, vec.shape[0] - 1 - 1e-6)
    i0 = coord.long()
    i1 = torch.clamp(i0 + 1, max=vec.shape[0] - 1)
    w = coord - i0.float()
    return vec[i0] * (1 - w) + vec[i1] * w

def bilinear_interp_2d(mat, coord_y, coord_z):
    """Bilinear interpolation of a 2D matrix at coordinates (y, z)."""
    coord_y = torch.clamp(coord_y, 0, mat.shape[0] - 1 - 1e-6)
    coord_z = torch.clamp(coord_z, 0, mat.shape[1] - 1 - 1e-6)
    j0 = coord_y.long()
    k0 = coord_z.long()
    j1 = torch.clamp(j0 + 1, max=mat.shape[0] - 1)
    k1 = torch.clamp(k0 + 1, max=mat.shape[1] - 1)
    w_y = coord_y - j0.float()
    w_z = coord_z - k0.float()
    v00 = mat[j0, k0]
    v01 = mat[j0, k1]
    v10 = mat[j1, k0]
    v11 = mat[j1, k1]
    v0 = v00 * (1 - w_y) + v10 * w_y
    v1 = v01 * (1 - w_y) + v11 * w_y
    return v0 * (1 - w_z) + v1 * w_z

def query_tensorf(x, y, z, 
                  v_sigma_X, M_sigma_YZ, 
                  v_sigma_Y, M_sigma_XZ, 
                  v_sigma_Z, M_sigma_XY,
                  v_c_X, M_c_YZ, 
                  v_c_Y, M_c_XZ, 
                  v_c_Z, M_c_XY,
                  B_mat, decoder_type='mlp'):
    """
    Query tensorial radiance field at coordinates (x, y, z).
    x, y, z: (B,) float coordinates in [0, N-1]
    v_*, M_*: Tensor factors for density and appearance modes
    B_mat: (P, 3*R_c) global appearance dictionary
    Returns: sigma (B,), color (B, 3)
    """
    sigma = torch.zeros(x.shape[0], device=x.device)
    R_sigma = v_sigma_X.shape[1]
    for r in range(R_sigma):
        sigma += linear_interp_1d(v_sigma_X[:, r], x) * bilinear_interp_2d(M_sigma_YZ[:, :, r], y, z)
        sigma += linear_interp_1d(v_sigma_Y[:, r], y) * bilinear_interp_2d(M_sigma_XZ[:, :, r], x, z)
        sigma += linear_interp_1d(v_sigma_Z[:, r], z) * bilinear_interp_2d(M_sigma_XY[:, :, r], x, y)
        
    R_c = v_c_X.shape[1]
    app_features = []
    for r in range(R_c):
        app_features.append(linear_interp_1d(v_c_X[:, r], x) * bilinear_interp_2d(M_c_YZ[:, :, r], y, z))
        app_features.append(linear_interp_1d(v_c_Y[:, r], y) * bilinear_interp_2d(M_c_XZ[:, :, r], x, z))
        app_features.append(linear_interp_1d(v_c_Z[:, r], z) * bilinear_interp_2d(M_c_XY[:, :, r], x, y))
        
    app_vec = torch.stack(app_features, dim=1)
    G_c = app_vec @ B_mat.T
    
    if decoder_type == 'SH':
        # Standard SH evaluation [G]
        color = evaluate_sh(G_c, torch.zeros_like(x)) 
    else:
        # Standard 2-layer MLP decoder [G]
        color = mlp_decoder(G_c) 
    return sigma, color
```

## Operating characteristics
Time complexity maintains the fast training time of TensoRF, approximately 10–15 minutes [S1, unofficial]. Memory complexity inherits the low memory footprint of the VM decomposition from [TensoRF](3026-tensorf.md) [G]. On the Synthesis NeRF benchmark, Few TensoRF improves average PSNR from 21.45 dB (standard TensoRF) to 23.70 dB, with a fine-tuned version reaching 24.52 dB [S1, unofficial]. On the THuman 2.0 dataset, it achieves 27.37–34.00 dB PSNR with only eight input images [S1, unofficial]. Strengths include high data efficiency for few-shot inputs, prevention of high-frequency artifacts, and retention of real-time rendering speed [S1, unofficial]. Limitations include reliance on the frequency mask schedule and performance tied to the specific few-shot regime [S1, unofficial].

## Background
Few TensoRF was introduced by authors from FPT University, Ho Chi Minh City, Vietnam, in a paper published in March 2026 [S1, unofficial]. It builds directly on [TensoRF](3026-tensorf.md) and incorporates regularization techniques from [FreeNeRF](3027-freenerf.md) to address the limitations of tensor-based radiance fields in sparse view settings [S1, unofficial].

## Sources
[S1] Few TensoRF: Enhance the Few-shot on Tensorial Radiance Fields, https://doi.org/10.48550/arxiv.2603.25008, fetched 2026-10-26 (unofficial)
