# Physics-Informed Deep Learning Framework for Multi-Plane CGH

Also called: Multi-Plane Neural CGH with Physics-Informed Self-Supervision, Neural Multi-Plane CGH, Physics-Informed Neural Holography

## Overview
This method generates phase-only computer-generated holograms (CGH) for multi-plane 3D targets by mapping spatial intensity distributions to depth-dependent reconstructions using a differentiable physics model [S1]. It explicitly addresses axial crosstalk (unwanted intensity diffraction from adjacent planes) by combining a specialized U-Net architecture with a trainable Fourier transform layer and cosine similarity loss [S1]. Unlike traditional iterative optimization methods such as Gerchberg-Saxton (GS) or Iterative-SGD, which require 1.38 s and 14.40 s respectively, this framework generates holograms in 0.13 s (~110× speedup) by learning the inverse mapping end-to-end, while maintaining physical plausibility through physics-informed self-supervision [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A discretized 3D target volume represented as a tensor of size $m \times m \times p$, where $m$ is the lateral dimension (in pixels) of each 2D intensity pattern and $p$ is the number of axial depth planes [S1]. The input values are binary intensity distributions (0 or 1) representing sparse 3D point clouds [S1].
*   **Output:** A phase-only mask $\phi_{SLM}(x, y)$ of size $m \times m$, representing the phase distribution to be displayed on a Spatial Light Modulator (SLM) [S1].

**Data Structures**
*   **Target Volume:** A 3D tensor $I_{tar} \in \mathbb{R}^{m \times m \times p}$ [S1].
*   **Reconstructed Volume:** A 3D tensor $I_{recon} \in \mathbb{R}^{m \times m \times p}$, computed by propagating the estimated field through the physics model [S1].
*   **SLM Field:** A complex tensor $U_{SLM} \in \mathbb{C}^{m \times m}$ [S1].
*   **Field at Depth Z:** A complex tensor $U(X, Y; Z) \in \mathbb{C}^{m \times m}$ for each plane $Z \in \{Z_0, \dots, Z_{p-1}\}$ [S1].

**Network Architecture**
The model is a U-Net-style encoder-decoder network [S1]:
1.  **Encoder:** Uses six convolutional blocks [S1]. Instead of standard max-pooling, it employs **space-to-depth** (interleave) operations to reshape local spatial regions into separate channel groups [S1]. This preserves high-frequency fringe details and expands the receptive field to capture global diffraction across disparate planes [S1].
2.  **Bottleneck:** Reduces feature map channels to enhance computational efficiency [S1].
3.  **Decoder:** Uses two up-sampling stages with **depth-to-space** (deinterleave) operations to reconstruct the spatial resolution [S1].
4.  **Output Layer:** Produces the complex optical field at the focal plane $U(X, Y; Z=0)$ [S1].

**Physics Model (Differentiable Layer)**
A trainable Fourier transform layer maps the optical field from the hologram plane to target reconstruction planes using the far-field approximation [S1]. This approximation is valid when the propagation distance $Z$ is much greater than the beam radius, specifically $Z \ge f$, where $f$ is the focal length of the focusing lens [S1].

*   **SLM Field Definition:** Assuming a uniform input beam with unit amplitude, the complex optical field immediately after the SLM is:
    $$ U_{SLM}(x, y) = \exp[i \phi_{SLM}(x, y)] $$
    where $\phi_{SLM}$ is the phase distribution [S1].

*   **Forward Propagation (Far-Field):** The complex field at image space depth $Z$ is:
    $$ U(X, Y; Z) = A_0 \times \mathcal{F}\{U_{SLM}\} $$
    where $\mathcal{F}$ denotes the 2D Fourier transform, and the amplitude factor is:
    $$ A_0 = \frac{\exp(ikZ)\exp(ik(X^2+Y^2)/2Z)}{i\lambda Z} $$
    Here, $k = 2\pi/\lambda$ is the wavenumber, and $\lambda$ is the wavelength [S1].

*   **Intensity Calculation:** The intensity at each depth plane is:
    $$ I(X, Y; Z) = |U(X, Y; Z)|^2 $$
    [S1]

*   **Inverse Propagation (for Loss/Backprop):** To recover the SLM field from a known field $U(X, Y; Z)$ (used in the physics-informed loop or reference generation):
    $$ U_{SLM} = \mathcal{F}^{-1}\{U(X, Y; Z)/A_0\} $$
    [S1]

**Training Strategy**
The training process involves two phases to balance initialization stability and physical accuracy [S1]:
1.  **Supervised Phase:** Reference holograms are computed using an angular spectrum-based CGH algorithm for each target volume [S1]. These reference phase patterns serve as supervisory targets [S1].
2.  **Self-Supervised Phase:** The reference loss is gradually phased out and replaced by a self-supervised loss evaluated directly in the focal volume [S1].

**Loss Function**
The primary loss function is the **Cosine Similarity Loss**, which is scale-invariant and emphasizes structural similarity over absolute intensity matching [S1]:
$$ L = 1 - \frac{\langle I_{tar}, I_{recon} \rangle}{|I_{tar}| |I_{recon}|} $$
where $\langle \cdot \rangle$ is the inner product and $|\cdot|$ is the modulus, computed across all pixels and all depth planes [S1].

Additionally, a **regularization term** is applied to the reconstructed background lying outside a narrow mask defined around the target points to suppress background noise [S1].

**Parameters**
*   **Weight Initialization:** He initialization [S1].
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** $1 \times 10^{-4}$ [S1].
*   **Batch Size:** 8 [S1].
*   **Epochs:** 200 [S1].
*   **Dataset:** 20,000 synthetically generated volumes of random sparse 3D point clouds distributed across five depth planes [S1].
*   **Implementation:** PyTorch version 2.8.0 [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SpaceToDepth(nn.Module):
    def __init__(self, block_size):
        super().__init__()
        self.block_size = block_size
    def forward(self, x):
        b, c, h, w = x.size()
        bs = self.block_size
        x = x.view(b, c, h // bs, bs, w // bs, bs)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        return x.view(b, c * bs * bs, h // bs, w // bs)

class DepthToSpace(nn.Module):
    def __init__(self, block_size):
        super().__init__()
        self.block_size = block_size
    def forward(self, x):
        b, c, h, w = x.size()
        bs = self.block_size
        c_new = c // (bs * bs)
        x = x.view(b, c_new, bs, bs, h, w)
        x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
        return x.view(b, c_new, h * bs, w * bs)

class PhysicsInformedMultiPlaneCGH(nn.Module):
    def __init__(self, m, p, block_size=2):
        super().__init__()
        self.m = m
        self.p = p
        self.block_size = block_size
        # Encoder
        self.enc1 = nn.Conv2d(p, 64, 3, padding=1)
        self.stod1 = SpaceToDepth(block_size)
        self.enc2 = nn.Conv2d(64 * block_size**2, 128, 3, padding=1)
        self.stod2 = SpaceToDepth(block_size)
        self.enc3 = nn.Conv2d(128 * block_size**2, 256, 3, padding=1)
        self.stod3 = SpaceToDepth(block_size)
        # Bottleneck
        self.bottleneck = nn.Conv2d(256 * block_size**2, 512, 3, padding=1)
        # Decoder
        self.dec1 = nn.Conv2d(512, 256, 3, padding=1)
        self.dos1 = DepthToSpace(block_size)
        self.dec2 = nn.Conv2d(256, 128, 3, padding=1)
        self.dos2 = DepthToSpace(block_size)
        self.dec3 = nn.Conv2d(128, 64, 3, padding=1)
        # Output: complex field at Z=0 (real + imag)
        self.out_conv = nn.Conv2d(64, 2, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, target_volume):
        # target_volume: (B, p, m, m)
        x = torch.relu(self.enc1(target_volume))
        x = self.stod1(x)
        x = torch.relu(self.enc2(x))
        x = self.stod2(x)
        x = torch.relu(self.enc3(x))
        x = self.stod3(x)
        x = torch.relu(self.bottleneck(x))
        x = torch.relu(self.dec1(x))
        x = self.dos1(x)
        x = torch.relu(self.dec2(x))
        x = self.dos2(x)
        x = torch.relu(self.dec3(x))
        # Output complex field at focal plane Z=0: shape (B, 2, m, m)
        return self.out_conv(x)

def physics_forward(u_slm, wavelength, distances, m):
    # u_slm: complex tensor (B, m, m)
    # distances: tensor of Z values (p,)
    # Returns I_recon: (B, p, m, m)
    b, _ = u_slm.size()
    p = distances.size(0)
    k = 2 * torch.pi / wavelength
    x = torch.linspace(-m/2, m/2, m, device=u_slm.device)
    y = torch.linspace(-m/2, m/2, m, device=u_slm.device)
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    r_sq = xx**2 + yy**2
    I_recon = torch.zeros(b, p, m, m, device=u_slm.device)

    for i, z in enumerate(distances):
        # A_0 = exp(ikZ) * exp(ik(X^2+Y^2)/2Z) / (i * lambda * Z)
        a0 = torch.exp(1j * k * z) * torch.exp(1j * k * r_sq / (2 * z)) / (1j * wavelength * z)
        u_fft = torch.fft.fft2(u_slm)
        u_z = a0 * u_fft
        I_recon[:, i, :, :] = torch.abs(u_z)**2
    return I_recon

def physics_inverse(u_z, wavelength, z, m):
    # Recovers U_SLM from U(Z) using inverse FFT
    # U_SLM = F^-1{ U(Z) / A_0 }
    k = 2 * torch.pi / wavelength
    x = torch.linspace(-m/2, m/2, m, device=u_z.device)
    y = torch.linspace(-m/2, m/2, m, device=u_z.device)
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    r_sq = xx**2 + yy**2
    a0 = torch.exp(1j * k * z) * torch.exp(1j * k * r_sq / (2 * z)) / (1j * wavelength * z)
    u_slm = torch.fft.ifft2(u_z / a0)
    return u_slm

def cosine_similarity_loss(i_tar, i_recon, target_mask):
    # i_tar, i_recon: (B, p, m, m)
    # Flatten spatial and depth dimensions
    i_tar_flat = i_tar.view(i_tar.size(0), -1)
    i_recon_flat = i_recon.view(i_recon.size(0), -1)
    dot = torch.sum(i_tar_flat * i_recon_flat, dim=1)
    norm_tar = torch.norm(i_tar_flat, dim=1)
    norm_recon = torch.norm(i_recon_flat, dim=1)
    cos_sim = dot / (norm_tar * norm_recon + 1e-8)
    loss = 1 - cos_sim.mean()
    # Background regularization outside target mask
    background = i_recon * (1 - target_mask)
    loss += torch.mean(background**2)
    return loss

def generate_hologram(network, target_volume, wavelength, z_focal, m):
    # Inference pipeline: Network -> U(Z=0) -> U_SLM -> phi_SLM
    u_z0 = network(target_volume)  # (B, 2, m, m)
    u_z0_complex = u_z0[:, 0, :, :] + 1j * u_z0[:, 1, :, :]
    u_slm = physics_inverse(u_z0_complex, wavelength, z_focal, m)
    phi_slm = torch.angle(u_slm)
    return phi_slm
```

**Edge Cases and Pitfalls**
*   **Sparse vs. Dense:** The framework is optimized for sparse 3D structures (point clouds) [S1]. Reconstruction of dense, continuous grayscale images may require further adaptation of the loss function to handle surface continuity and texture [S1].
*   **Noise Sensitivity:** The cosine similarity loss is scale-invariant and does not explicitly model noise [S1]. Experimental performance may suffer from speckle if noise models are not incorporated via domain randomization [S1].
*   **Far-Field Assumption:** The physics model relies on the far-field approximation ($Z \ge f$) [S1].

## Subtopics

### [Double-Diffusion Phase Modulation (DDPM)](24402-double-diffusion-phase-modulation-ddpm.md)
An end-to-end learning framework for synthesizing 3D phase-only holograms that eliminates speckle noise and handles hardware limitations without manual parameter tuning. It differs by embedding double phase encoding and Fourier filtering into the training process, learning a complex midpoint hologram before fine-tuning a display-specific CNN, whereas the current method learns the mapping directly to the SLM phase via a physics-informed self-supervised loss.

## Operating characteristics
*   **Time Complexity:** Inference is extremely fast, taking approximately 0.13 seconds per hologram on the tested hardware, compared to 1.38 seconds for Gerchberg-Saxton (GS) and 14.40 seconds for Iterative-SGD [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On a five-plane sparse target ('I♡STU' volume), the method achieved a PSNR of 30.35 dB and SSIM of 0.59, compared to GS (PSNR 33.57 dB, SSIM 0.85) and Iterative-SGD (PSNR 27.47 dB, SSIM 0.13) [S1].
*   **Strengths:** Significant reduction in computation time; effective suppression of axial crosstalk; end-to-end differentiable physics ensures physical plausibility [S1].
*   **Limitations:** Optimized for sparse targets; less effective for dense, continuous grayscale images; sensitivity to noise not explicitly handled in the base loss function [S1].
*   **When to Use:** Real-time holographic displays requiring sparse 3D structures (e.g., holographic optical tweezers, volumetric displays with discrete focal points) where speed is critical and crosstalk must be minimized [S1].
*   **When Not to Use:** Applications requiring high-fidelity reconstruction of dense, continuous natural scenes or where explicit noise modeling is required without additional domain randomization [S1].

## Background
The method originates from a 2026 paper published in *Photonics* (MDPI) titled "A Deep Learning Framework for Multi-Plane Computer-Generated Holography" [S1]. It builds on the trend of integrating differentiable physics models into deep learning for computational optics, aiming to solve the high computational cost and axial crosstalk issues inherent in traditional CGH algorithms like Gerchberg-Saxton [S1]. The work aligns with advancements in neural holography for dynamic 3D displays and near-eye displays [S1].

## Sources
[S1] A Deep Learning Framework for Multi-Plane Computer-Generated Holography, https://doi.org/10.3390/photonics13030252, fetched 2026-10-28
