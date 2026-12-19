# Helmholtz-constrained 3DGS

Also called: Proposed Method (Helmholtz-constrained 3DGS)

## Overview
Helmholtz-constrained 3DGS reconstructs 3D sound-pressure volumes from optically measured projection data by redefining Gaussian kernels to support arbitrary real numbers and enforcing the Helmholtz physics constraint [S1]. It differs from standard 3D Gaussian Splatting by operating in the frequency domain to handle complex-valued fields and by explicitly minimizing the residual of the Helmholtz equation, ensuring physical consistency of the acoustic field [S1].

## How it works
**Inputs:** Time-series data of 2D sound-field images captured from $N_{\text{proj}}$ different projection directions [S1].
**Outputs:** A 3D sound-pressure volume in the time domain [S1].

**Data Structures and Layout:**
The method utilizes two identical 3D Gaussian Splatting models trained simultaneously: one for the real part and one for the imaginary part of the complex amplitude [S1].
*   **Gaussian Kernel:** Defined by position $\mu_i \in \mathbb{R}^3$, covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$, and a scaling coefficient $p_i \in \mathbb{R}$ [S1].
*   **Volume Representation:** The predicted volume $V_{\text{pred}}$ is a 3D grid of size $X \times Y \times Z$ [S1].
*   **Normalization:** Spatial axes are normalized to the range $[-1, 1]$. The wavenumber $k$ and voxel spacing $d$ are adjusted accordingly [S1].

**Numbered Steps:**

1.  **Frequency Domain Conversion:** Apply a Fourier Transform (FT) along the temporal axis for each pixel in the input 2D projection images to obtain complex amplitude data in the frequency domain [S1].
2.  **Initialization:** For each frequency bin, calculate an initial 3D volume using Filtered Back Projection (FBP) from the real and imaginary parts of the complex amplitude [S1]. Initialize the 3D Gaussian kernels ($\mu_i, \Sigma_i, p_i$) from this FBP volume [S1].
3.  **Frequency-Domain Reconstruction:** Train two separate 3DGS models (one for real, one for imaginary) to reconstruct the volume for each frequency bin [S1]. The parameters $\mu_i, \Sigma_i, p_i$ are optimized to minimize the projection loss and the Helmholtz loss [S1].
    *   **Kernel Redefinition:** The Gaussian kernel is defined as:
        $$G_{\text{sound},i}(\mathbf{x}|p_i, \mu_i, \Sigma_i) = p_i \exp\left(-\frac{1}{2}(\mathbf{x} - \mu_i)^\top \Sigma_i^{-1}(\mathbf{x} - \mu_i)\right)$$
        where $p_i$ is a real-valued scaling coefficient [S1].
    *   **Activation:** The raw output for $p_i$ is passed through a hyperbolic tangent (tanh) activation function to map values to $[-1, 1]$, allowing arbitrary real numbers while maintaining stable learning [S1].
    *   **Thresholding:** During projection and voxelization, Gaussian kernels with absolute central value $|G_{\text{sound},i}| < \epsilon$ are excluded from the summation [S1].
4.  **Helmholtz Loss Calculation:** Calculate the Helmholtz loss separately for the real and imaginary parts of the predicted volume [S1]. The Laplacian of a complex volume $V$ decomposes as $\nabla^2 V = \nabla^2 \text{Re}(V) + j \nabla^2 \text{Im}(V)$ [S1]. The loss is:
    $$\mathcal{L}_{\text{hh}}(V_{\text{pred}}, k) = \frac{1}{k^2} \frac{1}{M} \sum_{x,y,z} \left( (\nabla^2 + k^2) V_{\text{pred},x,y,z} \right)^2$$
    where $M = (X-2)(Y-2)(Z-2)$ is the number of interior voxels (excluding a one-voxel-wide boundary) [S1].
    *   **Laplacian Approximation:** The Laplacian $\nabla^2 V_{\text{pred}}$ is computed via convolution with a discrete filter kernel $W_{\text{lap}}$:
        $$W_{\text{lap}}[m,n,l] = \begin{cases} -\frac{6}{d^2} & \text{if } (m,n,l) = (1,1,1) \\ \frac{1}{d^2} & \text{if } (m,n,l) \in \{(0,1,1), (2,1,1), (1,0,1), (1,2,1), (1,1,0), (1,1,2)\} \\ 0 & \text{otherwise} \end{cases}$$
        where $d$ is the voxel spacing [S1].
5.  **Time Domain Conversion:** Concatenate the reconstructed real and imaginary volumes across all frequency bins [S1]. Apply an Inverse Fourier Transform (IFT) along the frequency direction for each voxel to convert the data back to the time domain [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

class GaussianModel:
    """Container for 3D Gaussian parameters and evaluation methods."""
    def __init__(self, grid_size):
        self.grid_size = grid_size
        self.mu = None
        self.Sigma = None
        self.p_raw = None
        self.optimizer = None

    def initialize_from_volume(self, volume):
        # Standard initialization from volume [G]
        self.mu = torch.rand(1000, 3) * 2 - 1
        self.Sigma = torch.eye(3).unsqueeze(0).repeat(1000, 1, 1)
        self.p_raw = torch.rand(1000)

    def evaluate(self, coords):
        # coords: (N, 3)
        diff = coords - self.mu
        cov_inv = torch.inverse(self.Sigma)
        exponent = -0.5 * torch.sum(diff @ cov_inv * diff, dim=1)
        p = torch.tanh(self.p_raw)
        return p * torch.exp(exponent)

    def project(self, image_shape, projection_angles):
        # Project Gaussians to 2D image plane [G]
        return torch.zeros(image_shape)

    def voxelize(self):
        # Evaluate Gaussians on grid [G]
        X, Y, Z = self.grid_size
        x = torch.linspace(-1, 1, X)
        y = torch.linspace(-1, 1, Y)
        z = torch.linspace(-1, 1, Z)
        grid = torch.stack(torch.meshgrid(x, y, z, indexing='ij'), dim=-1)
        grid_flat = grid.view(-1, 3)
        values = self.evaluate(grid_flat).view(X, Y, Z)
        return values

def filtered_back_projection(projections, n_proj):
    """Reconstructs initial 3D volume from 2D projections [G]."""
    # Standard FBP algorithm implementation [G]
    return torch.zeros(10, 10, 10)

def helmholtz_constrained_3dgs(input_time_series_images, n_proj, n_freq, grid_size, wavenumber, voxel_spacing, epsilon, lambda_hh):
    """
    Reconstructs 3D sound-pressure volume using Helmholtz-constrained 3DGS.
    
    Args:
        input_time_series_images: Tensor of shape (N_proj, H, W, T)
        n_proj: Number of projection angles
        n_freq: Number of frequency bins
        grid_size: Tuple (X, Y, Z) for the output volume grid
        wavenumber: k, the acoustic wavenumber
        voxel_spacing: d, the spatial resolution of the grid
        epsilon: Threshold for kernel exclusion
        lambda_hh: Weight for Helmholtz loss
        
    Returns:
        reconstructed_volume: Tensor of shape (X, Y, Z, T)
    """
    # Step 1: Frequency Domain Conversion
    complex_amplitudes = torch.fft.rfft(input_time_series_images, dim=-1)
    
    model_real = GaussianModel(grid_size)
    model_imag = GaussianModel(grid_size)
    
    reconstructed_real_freq = []
    reconstructed_imag_freq = []
    
    # Step 2 & 3: Initialization and Training Loop per frequency bin
    for f in range(n_freq):
        real_part = complex_amplitudes[:, :, :, f].real
        imag_part = complex_amplitudes[:, :, :, f].imag
        
        # Initialization
        init_vol_real = filtered_back_projection(real_part, n_proj)
        init_vol_imag = filtered_back_projection(imag_part, n_proj)
        model_real.initialize_from_volume(init_vol_real)
        model_imag.initialize_from_volume(init_vol_imag)
        
        # Training
        real_target = complex_amplitudes[:, :, :, f].real
        imag_target = complex_amplitudes[:, :, :, f].imag
        
        projected_real = model_real.project(real_target.shape, n_proj)
        voxelized_real = model_real.voxelize()
        
        projected_imag = model_imag.project(imag_target.shape, n_proj)
        voxelized_imag = model_imag.voxelize()
        
        loss_proj_real = F.mse_loss(projected_real, real_target)
        loss_proj_imag = F.mse_loss(projected_imag, imag_target)
        
        # Laplacian kernel
        laplacian_kernel = torch.zeros((1, 1, 3, 3, 3))
        laplacian_kernel[0, 0, 1, 1, 1] = -6.0 / (voxel_spacing**2)
        neighbors = [(0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)]
        for n in neighbors:
            laplacian_kernel[0, 0, n[0], n[1], n[2]] = 1.0 / (voxel_spacing**2)
            
        laplacian_real = F.conv3d(voxelized_real.unsqueeze(0).unsqueeze(0), laplacian_kernel, padding=1).squeeze()
        laplacian_imag = F.conv3d(voxelized_imag.unsqueeze(0).unsqueeze(0), laplacian_kernel, padding=1).squeeze()
        
        # Boundary mask for interior voxels
        X, Y, Z = grid_size
        interior_mask = torch.ones(X, Y, Z)
        interior_mask[0, :, :] = 0; interior_mask[-1, :, :] = 0
        interior_mask[:, 0, :] = 0; interior_mask[:, -1, :] = 0
        interior_mask[:, :, 0] = 0; interior_mask[:, :, -1] = 0
        
        hh_residual_real = (laplacian_real + wavenumber**2 * voxelized_real) * interior_mask
        hh_residual_imag = (laplacian_imag + wavenumber**2 * voxelized_imag) * interior_mask
        
        M = (X - 2) * (Y - 2) * (Z - 2)
        loss_hh_real = torch.sum(hh_residual_real**2) / (wavenumber**2 * M)
        loss_hh_imag = torch.sum(hh_residual_imag**2) / (wavenumber**2 * M)
        
        loss = loss_proj_real + loss_proj_imag + lambda_hh * (loss_hh_real + loss_hh_imag)
        
        loss.backward()
        model_real.optimizer.step()
        model_imag.optimizer.step()
        model_real.optimizer.zero_grad()
        model_imag.optimizer.zero_grad()
        
        reconstructed_real_freq.append(model_real.voxelize())
        reconstructed_imag_freq.append(model_imag.voxelize())

    # Step 4: Time Domain Conversion
    real_volume = torch.stack(reconstructed_real_freq, dim=0)
    imag_volume = torch.stack(reconstructed_imag_freq, dim=0)
    complex_volume = real_volume + 1j * imag_volume
    reconstructed_volume = torch.fft.irfft(complex_volume, n=input_time_series_images.shape[-1], dim=0)
    
    return reconstructed_volume
```

**Edge Cases and Pitfalls:**
*   **Boundary Artifacts:** The Helmholtz loss summation excludes a one-voxel-wide boundary to avoid artifacts from the Laplacian approximation [S1].
*   **Kernel Contribution:** Kernels with negligible contributions ($|G_{\text{sound},i}| < \epsilon$) must be explicitly excluded during projection and voxelization to prevent numerical noise [S1].
*   **Normalization:** Axes and data values must be normalized to ensure scale consistency between input data and the Helmholtz loss parameters ($k$ and $d$) [S1].

## Operating characteristics
*   **Hardware:** Implemented on a single NVIDIA GeForce RTX 4080 SUPER GPU [S1].
*   **Framework:** PyTorch, based on the official implementation of R²-Gaussian [S1].
*   **Complexity:** The method requires training two separate 3DGS models (real and imaginary) for each frequency bin, effectively doubling the computational cost compared to a single real-valued reconstruction [S1].
*   **Strengths:** Enforces physical consistency via the Helmholtz constraint, suitable for acoustic field reconstruction where wave physics are dominant [S1].
*   **Limitations:** Requires multi-directional projection data and frequency-domain processing, which may not be applicable to standard visual 3DGS tasks without modification [S1].

## Background
The method was proposed for the data-driven volumetric reconstruction of optically measured sound fields [S1]. It builds upon the R²-Gaussian framework, adapting it for complex-valued acoustic data by redefining Gaussian kernels and introducing a physics-based loss function [S1].

## Sources
[S1] Data-driven volumetric reconstruction for optically measured sound field using physics-constrained 3D Gaussian splatting., https://doi.org/10.1121/10.0039344, fetched 2026-10-26
