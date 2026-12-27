# Helmholtz-constrained 3DGS

Also called: Physics-constrained 3D Gaussian Splatting for Sound Field Reconstruction, Proposed Method (Helmholtz-constrained 3DGS)

## Overview
Helmholtz-constrained 3DGS is a data-driven method for reconstructing 3D sound-pressure volumes from optically measured projection data [S1]. It extends the R2-Gaussian framework by redefining Gaussian kernels to handle arbitrary real numbers (representing sound pressure) and introducing a Helmholtz equation loss constraint during optimization [S1]. Unlike R2-Gaussian, which uses Total Variation (TV) loss and positive density constraints, this method enforces physical consistency with the wave equation, making it specifically suited for acoustic field reconstruction [S1].

## How it works
**Inputs:** Time-series data of 2D sound-field images captured from $N_{\text{proj}}$ different directions via acousto-optic sensing [S1].
**Outputs:** A 3D sound-pressure volume in the time domain [S1].

**Data Structures:**
The method utilizes two identical 3D Gaussian Splatting (3DGS) models trained simultaneously: one for the real part of the complex amplitude and one for the imaginary part [S1]. Each model manages a set of 3D Gaussian kernels.
Each kernel $i$ is defined by:
*   $\mu_i \in \mathbb{R}^3$: Position (mean).
*   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix (symmetric positive-definite).
*   $p_i \in \mathbb{R}$: Scaling coefficient (amplitude). Unlike standard 3DGS or R2-Gaussian where density is positive, $p_i$ represents the signed amplitude of the sound pressure [S1].

**Preprocessing:**
1.  Apply a Fourier Transform (FT) along the temporal axis for each pixel in the input 2D projection images [S1].
2.  Extract the complex amplitude for each frequency bin [S1].
3.  Separate the complex amplitude into real and imaginary components [S1].
4.  Normalize the spatial axes of the volume to the range $[-1, 1]$ and scale input projection data values to eliminate scale differences between frequencies or measurements [S1].

**Initialization:**
1.  For each frequency bin, use Filtered Back Projection (FBP) to calculate an initial 3D volume from the real and imaginary parts of the complex amplitude [S1].
2.  Initialize the 3D Gaussian kernels ($\mu_i, \Sigma_i, p_i$) from this FBP-derived volume [S1].

**Training:**
The training optimizes the parameters $\mu_i, \Sigma_i, p_i$ for both the real and imaginary models to minimize the total loss [S1].

1.  **Kernel Definition:** The value of a Gaussian kernel at position $\mathbf{x}$ is defined as [S1]:
    $$G_{\text{sound},i}(\mathbf{x}|p_i, \mu_i, \Sigma_i) = p_i \exp\left(-\frac{1}{2}(\mathbf{x} - \mu_i)^\top \Sigma_i^{-1}(\mathbf{x} - \mu_i)\right)$$
    where $p_i \in \mathbb{R}$ [S1].

2.  **Activation Function:** To allow $p_i$ to take arbitrary real values while maintaining stable learning, the raw network output for $p_i$ is passed through a hyperbolic tangent (tanh) activation function, mapping the value to $[-1, 1]$ [S1].

3.  **Thresholding:** During projection and voxelization calculations, Gaussian kernels are excluded if their absolute central value is below a threshold $\epsilon$ [S1]:
    $$\text{Include kernel } i \text{ if } |G_{\text{sound},i}(\mu_i)| \ge \epsilon$$
    [S1].

4.  **Loss Calculation:**
    *   **Projection Loss:** Calculated by projecting the 3D Gaussian kernels to 2D and comparing with the measured projection data [S1].
    *   **Helmholtz Loss:** Enforces the Helmholtz equation $(\nabla^2 + k^2)V = 0$. The loss is calculated separately for the real and imaginary parts because the Laplacian operator is linear and decomposes as $\nabla^2 V = \nabla^2 \text{Re}(V) + j \nabla^2 \text{Im}(V)$ [S1].
    
    The Helmholtz loss for a predicted volume $V_{\text{pred}}$ and wavenumber $k$ is [S1]:
    $$\mathcal{L}_{\text{hh}}(V_{\text{pred}}, k) = \frac{1}{k^2} \frac{1}{M} \sum_{x,y,z} \left( (\nabla^2 + k^2) V_{\text{pred},x,y,z} \right)^2$$
    where the summation is over interior voxels excluding a one-voxel-wide boundary to avoid boundary artifacts, and $M = (X-2)(Y-2)(Z-2)$ is the number of summed voxels [S1].

    The Laplacian $\nabla^2 V_{\text{pred}}$ is approximated via convolution with a discrete Laplacian filter kernel $W_{\text{lap}}$ [S1]:
    $$W_{\text{lap}}[m,n,l] = \begin{cases} -\frac{6}{d^2} & \text{if } (m,n,l) = (1,1,1) \\ \frac{1}{d^2} & \text{if } (m,n,l) \in \{(0,1,1), (2,1,1), (1,0,1), (1,2,1), (1,1,0), (1,1,2)\} \\ 0 & \text{otherwise} \end{cases}$$
    where $d$ is the voxel spacing [S1].

5.  **Optimization:** The total loss is a weighted sum of the projection loss and the Helmholtz loss [S1]:
    $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{proj}} + \lambda_{\text{hh}} \mathcal{L}_{\text{hh}}$$
    where $\lambda_{\text{hh}}$ is the weight coefficient for the Helmholtz loss [S1].

**Reconstruction:**
1.  Concatenate the reconstructed real and imaginary volumes for all frequency bins along the frequency direction [S1].
2.  Apply an Inverse Fourier Transform (IFT) along the frequency axis for each voxel to convert the volume back to the time domain [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def compute_laplacian(volume, d):
    """Discrete Laplacian using the 3x3x3 kernel W_lap."""
    weight = torch.zeros(1, 1, 3, 3, 3, device=volume.device)
    weight[0, 0, 1, 1, 1] = -6.0 / (d**2)
    weight[0, 0, 0, 1, 1] = 1.0 / (d**2)
    weight[0, 0, 2, 1, 1] = 1.0 / (d**2)
    weight[0, 0, 1, 0, 1] = 1.0 / (d**2)
    weight[0, 0, 1, 2, 1] = 1.0 / (d**2)
    weight[0, 0, 1, 1, 0] = 1.0 / (d**2)
    weight[0, 0, 1, 1, 2] = 1.0 / (d**2)
    vol_4d = volume.unsqueeze(0).unsqueeze(0)
    return F.conv3d(vol_4d, weight, padding=1).squeeze()

def helmholtz_loss(volume_pred, k, d):
    """Helmholtz loss for a single volume (real or imaginary part)."""
    laplacian = compute_laplacian(volume_pred, d)
    residual = laplacian + (k**2) * volume_pred
    interior_residual = residual[1:-1, 1:-1, 1:-1]
    M = interior_residual.numel()
    return (1.0 / (k**2)) * (1.0 / M) * torch.sum(interior_residual**2)

def gaussian_kernel_value(x, mu, Sigma, p):
    """Evaluates G_sound,i(x) = p * exp(-0.5 * (x-mu)^T Sigma^-1 (x-mu))."""
    diff = x - mu
    Sigma_inv = torch.inverse(Sigma)
    left = torch.bmm(diff.unsqueeze(1), Sigma_inv).squeeze(1)
    quad = torch.bmm(left.unsqueeze(1), diff.unsqueeze(2)).squeeze()
    return p * torch.exp(-0.5 * quad)

def train_step(mu_real, Sigma_real, p_raw_real, mu_imag, Sigma_imag, p_raw_imag,
               voxel_centers, projections_real, projections_imag,
               k, d, lambda_hh, epsilon):
    """Optimization step for one frequency bin."""
    # 1. Activation: map raw scaling coefficient to [-1, 1]
    p_real = torch.tanh(p_raw_real)
    p_imag = torch.tanh(p_raw_imag)

    # 2. Thresholding: compute central values |G_sound,i(mu_i)|
    center_vals_real = gaussian_kernel_value(mu_real, mu_real, Sigma_real, p_real)
    center_vals_imag = gaussian_kernel_value(mu_imag, mu_imag, Sigma_imag, p_imag)
    mask_real = torch.abs(center_vals_real) >= epsilon
    mask_imag = torch.abs(center_vals_imag) >= epsilon

    # 3. Voxelization & Projection
    # [G] Sources do not specify the exact voxelization and 2D projection algorithms.
    # Standard 3DGS uses alpha-blended rasterization and grid-based voxelization.
    # We assume standard implementations that respect the threshold masks above.
    volume_real = voxelize_gaussians(mu_real, Sigma_real, p_real, voxel_centers, mask_real)
    volume_imag = voxelize_gaussians(mu_imag, Sigma_imag, p_imag, voxel_centers, mask_imag)
    proj_real = project_gaussians(mu_real, Sigma_real, p_real, projection_params, mask_real)
    proj_imag = project_gaussians(mu_imag, Sigma_imag, p_imag, projection_params, mask_imag)

    # 4. Loss Calculation
    hh_loss_real = helmholtz_loss(volume_real, k, d)
    hh_loss_imag = helmholtz_loss(volume_imag, k, d)
    hh_loss = hh_loss_real + hh_loss_imag

    loss_proj_real = F.mse_loss(proj_real, projections_real)
    loss_proj_imag = F.mse_loss(proj_imag, projections_imag)
    proj_loss = loss_proj_real + loss_proj_imag

    # 5. Total Loss
    total_loss = proj_loss + lambda_hh * hh_loss
    return total_loss, hh_loss, proj_loss
```

## Operating characteristics
*   **Hardware:** Implemented on a single NVIDIA GeForce RTX 4080 SUPER GPU [S1].
*   **Framework:** PyTorch [S1].
*   **Base Implementation:** Based on the official implementation of R²-Gaussian [S1].
*   **Strengths:** The Helmholtz loss is effective for sound field reconstruction compared to the Total Variation (TV) loss used in R2-Gaussian [S1]. It handles arbitrary real numbers (positive and negative pressure) [S1].
*   **Limitations:** Requires measurement data from multiple directions ($N_{\text{proj}}$) [S1]. Computationally intensive due to the need for two simultaneous 3DGS models and Helmholtz loss calculation [S1].
*   **When to use:** When reconstructing 3D sound-pressure volumes from acousto-optic sensing data where physical consistency with the wave equation is desired [S1].
*   **When not to use:** For standard visual 3D reconstruction where density is inherently positive and physical wave constraints are not relevant [S1].

## Background
The method was proposed to address the limitations of R2-Gaussian (Zha et al., 2024) when applied to sound fields. R2-Gaussian was designed for density reconstruction and used positive constraints and TV loss [S1]. Sound pressure, however, can be negative and obeys the Helmholtz equation [S1]. The proposed method, referred to as "Physics-constrained 3D Gaussian Splatting for Sound Field Reconstruction," was evaluated on 11 simulated sound fields and 1 measured sound field [S1]. It builds on the acousto-optic sensing principle where sound waves modulate the refractive index of a medium, modulating the phase of light passing through the field [S1].

## Sources
[S1] Data-driven volumetric reconstruction for optically measured sound field using physics-constrained 3D Gaussian splatting., https://doi.org/10.1121/10.0039344, fetched 2026-10-26
