# Double-Diffusion Phase Modulation (DDPM)

Also called: Deep Double Phase Method, TensorHolo V2, V2 CNN

## Overview
Double-Diffusion Phase Modulation (DDPM) is an end-to-end learning framework for synthesizing 3D phase-only holograms for holographic displays, designed to eliminate speckle noise and handle hardware limitations without manual parameter tuning [S1]. It sets itself apart from traditional methods like Anti-Aliasing Double Phase Modulation (AA-DPM) and Band-Limiting Double Phase Method (BL-DPM) by embedding the double phase encoding and Fourier filtering pipeline into an end-to-end training process, allowing a CNN to learn an optimal pre-encoding complex hologram without manual low-pass filter tuning [S1]. Unlike direct unsupervised learning of phase-only holograms, DDPM first learns a complex midpoint hologram via supervised learning, then fine-tunes a display-specific CNN to discover an optimal pre-encoding complex hologram that, when subjected to standard double phase encoding and Fourier filtering, produces a speckle-free focal stack [S1].

## How it works
DDPM operates as a two-stage training process: a supervised stage to predict the target complex midpoint hologram, and an unsupervised stage to fine-tune a display-specific CNN (the DDPM network) that handles phase-only conversion [S1].

### Inputs and Outputs
*   **Input:** Light Field Image (LDI) or RGB-D images (RGB + Depth) [S1].
*   **Output:** A phase-only hologram $P(x,y)$ [S1].

### Data Structures
The method relies on complex-valued holograms and phase-only representations [S1].
*   **Complex Hologram:** $\tilde{H} = A e^{i\phi}$, where $A$ is amplitude and $\phi$ is phase [S1].
*   **Phase-Only Hologram:** $P(x,y) \in \mathbb{C}$ such that $|P(x,y)| = 1$ [S1].
*   **Fourier Filter Mask:** $M_{\text{Fourier}}(x,y)$, a binary circular aperture in the frequency domain [S1].

### Numbered Steps

**Stage 1: Supervised Training of Complex Hologram Prediction**
1.  Train a CNN (either RGBD-CNN or LDI-CNN) to predict the ground truth complex midpoint hologram $\tilde{H}_{\text{mid}}^{\text{gt}}$ from the input LDI or RGB-D data [S1].
2.  The loss function uses direct supervision from the ground truth midpoint hologram [S1].
3.  The RGBD-CNN variant infers occluded points near depth boundaries to fill missing wavefronts, compensating for physically captured RGB-D inputs where pixel-aligned LDI is unavailable [S1].

**Stage 2: Unsupervised Fine-Tuning (DDPM)**
Initialize the network with the weights from Stage 1 [S1]. Remove direct supervision from the ground truth midpoint hologram [S1]. The network now predicts a pre-encoding target hologram $\tilde{H}_{\text{tgt-pre}}$ [S1].

1.  **Propagation to Target Plane:** Propagate the predicted midpoint hologram to the target hologram plane at distance $d_{\text{offset}}$:
    $$ \tilde{H}_{\text{tgt-pre}} = \text{ASM}(\tilde{H}_{\text{mid}}, d_{\text{offset}}) $$
    where $\text{ASM}$ is the Angular Spectrum Method [S1].

2.  **Double Phase Encoding:** Apply standard double phase encoding to $\tilde{H}_{\text{tgt-pre}} = A_{\text{tgt-pre}} e^{i\phi_{\text{tgt-pre}}}$ to obtain the phase-only hologram $P(x,y)$ [S1]. No pre-blurring is applied (unlike AA-DPM) [S1]:
    $$
    P(x,y) =
    \begin{cases}
    \frac{1}{2} A_{\text{tgt-pre}} e^{i(\phi_{\text{tgt-pre}}(x,y) - \cos A_{\text{tgt-pre}}(x,y))}, & x+y \text{ is odd} \\
    \frac{1}{2} A_{\text{tgt-pre}} e^{i(\phi_{\text{tgt-pre}}(x,y) + \cos A_{\text{tgt-pre}}(x,y))}, & x+y \text{ is even}
    \end{cases}
    $$
    [S1]

3.  **Fourier Filtering:** Filter $P$ in the Fourier space with a circular aperture $M_{\text{Fourier}}$ to obtain the post-encoding target hologram $\tilde{H}_{\text{tgt-post}}$:
    $$ \tilde{H}_{\text{tgt-post}} = \mathcal{F}^{-1} \left( \mathcal{F}(P) \odot M_{\text{Fourier}} \right) $$
    where $\mathcal{F}$ is the Fourier transform, $\odot$ is element-wise multiplication, and $M_{\text{Fourier}}$ is defined as:
    $$
    M_{\text{Fourier}}(x,y) =
    \begin{cases}
    1, & x^2 + y^2 \le r^2 \\
    0, & x^2 + y^2 > r^2
    \end{cases}
    $$
    [S1]

4.  **Back-Propagation to Midpoint:** Propagate $\tilde{H}_{\text{tgt-post}}$ back to the midpoint plane:
    $$ \tilde{H}_{\text{mid-post}} = \text{ASM}(\tilde{H}_{\text{tgt-post}}, -d_{\text{offset}}) $$
    [S1]

5.  **Loss Calculation and Optimization:** Optimize the network parameters using a composite loss function:
    $$ \mathcal{L} = \mathcal{L}_{\text{focal}} + \lambda \mathcal{L}_{\text{reg}} $$
    *   $\mathcal{L}_{\text{focal}}$: Dynamic focal stack loss between the reconstructed focal stack from $\tilde{H}_{\text{mid-post}}$ and the target focal stack (ground truth) [S1].
    *   $\mathcal{L}_{\text{reg}}$: Regularization loss on the pre-encoding target hologram phase $\phi_{\text{tgt-pre}}$:
        $$ \mathcal{L}_{\text{reg}} = \left| \mu(\phi_{\text{tgt-pre}}) \right| + \sigma(\phi_{\text{tgt-pre}}) $$
        where $\mu$ denotes the mean operation and $\sigma$ denotes the standard deviation [S1].

### Parameters
*   **$r$ (Aperture Radius):** The radius of the circular aperture $M_{\text{Fourier}}$ in pixel space. Set to half of the image resolution to let the entire first-order diffraction pass through the physical aperture [S1].
*   **$\lambda$:** Weight for the regularization loss. Not given in the sources.

### Edge Cases and Pitfalls
*   **Phase Wrapping:** Without the regularization loss $\mathcal{L}_{\text{reg}}$, the unregulated phase exhibits a large standard deviation and shifts away from zero mean [S1]. This leads to non-negligible phase wrapping, especially when the maximum phase modulation is limited to $2\pi$ on hardware [S1].
*   **Direct Supervision in Stage 2:** Applying direct supervision from the ground truth midpoint hologram in Stage 2 negatively impacts speckle elimination [S1]. It encourages the retention of high-frequency details, whereas speckle elimination requires attenuation or alteration of high-frequency details in a spatially-varying and content-adaptive manner [S1].
*   **Occlusion Extrapolation:** The V2 RGBD-CNN can misextrapolate occlusion and produce inaccurately defocused backgrounds when the foreground of the depth boundary contains extraordinary pixels (e.g., specular white dots) [S1]. The V2 LDI-CNN eliminates this error by using full LDI input [S1].

### Network Variants
*   **V2 RGBD-CNN:** A variant of the CNN that takes RGB-D images as input [S1]. It is designed to infer occluded points near depth boundaries and fill in missing wavefronts, making it robust to depth misalignment in real-world captured inputs [S1].
*   **V2 LDI-CNN:** A variant of the CNN that takes full Light Field Images (LDI) as input [S1]. It eliminates the occlusion extrapolation errors seen in the RGBD-CNN by having access to more depth information [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def angular_spectrum_method(hologram, distance, wavelength, pixel_size):
    """
    Propagate hologram using Angular Spectrum Method.
    hologram: Complex tensor (H, W)
    distance: Propagation distance
    wavelength: Wavelength
    pixel_size: Pixel pitch
    """
    # [G] Standard ASM implementation involves FFT, transfer function multiplication, and IFFT.
    pass

def double_phase_encode(h_complex):
    """
    Apply standard double phase encoding.
    h_complex: Complex tensor (H, W) representing H_tgt-pre
    Returns: Phase-only hologram P (Complex tensor with unit magnitude)
    """
    A = torch.abs(h_complex)
    phi = torch.angle(h_complex)
    
    H, W = h_complex.shape
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    parity = (x + y) % 2
    
    cos_A = torch.cos(A)
    phase_mod = torch.where(parity == 1, -cos_A, cos_A)
    final_phase = phi + phase_mod
    
    P = torch.exp(1j * final_phase)
    return P

def fourier_filter(P, r, H, W):
    """
    Filter in Fourier space with circular aperture.
    P: Phase-only hologram
    r: Radius of aperture
    """
    P_fft = torch.fft.fft2(P)
    
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    mask = ((x - W/2)**2 + (y - H/2)**2 <= r**2).float()
    
    P_fft_filtered = P_fft * mask
    H_tgt_post = torch.fft.ifft2(P_fft_filtered)
    return H_tgt_post

def compute_regularization_loss(phi_tgt_pre):
    """
    L_reg = |mean(phi)| + std(phi)
    """
    mean_phi = torch.mean(phi_tgt_pre)
    std_phi = torch.std(phi_tgt_pre)
    return torch.abs(mean_phi) + std_phi

def reconstruct_focal_stack(h_mid_post):
    """
    Reconstruct focal stack from midpoint hologram.
    [G] Specific focal stack reconstruction and loss function (e.g., MSE) not detailed in the sources.
    """
    pass

class DDPMNetwork(nn.Module):
    def __init__(self):
        super(DDPMNetwork, self).__init__()
        # [G] Specific CNN architecture layers are not detailed in the source text.
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 2, 1)
        )

    def forward(self, input_data, d_offset, wavelength, pixel_size):
        """
        input_data: RGB-D or LDI tensor
        Returns: Phase-only hologram P, post-encoding midpoint hologram h_mid_post
        """
        h_mid = self.cnn(input_data)
        h_mid_complex = h_mid[:, 0] + 1j * h_mid[:, 1]
        
        h_tgt_pre = angular_spectrum_method(h_mid_complex, d_offset, wavelength, pixel_size)
        P = double_phase_encode(h_tgt_pre)
        
        H, W = P.shape[1], P.shape[2]
        r = W // 2
        h_tgt_post = fourier_filter(P, r, H, W)
        
        h_mid_post = angular_spectrum_method(h_tgt_post, -d_offset, wavelength, pixel_size)
        
        return P, h_mid_post, h_tgt_pre

def train_ddpm(model, input_data, gt_focal_stack, lambda_reg, num_epochs, d_offset, wavelength, pixel_size):
    """
    Training loop for Stage 2.
    """
    optimizer = torch.optim.Adam(model.parameters())
    
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        P, h_mid_post, h_tgt_pre = model(input_data, d_offset, wavelength, pixel_size)
        
        focal_stack_pred = reconstruct_focal_stack(h_mid_post)
        loss_focal = F.mse_loss(focal_stack_pred, gt_focal_stack)
        
        phi_tgt_pre = torch.angle(h_tgt_pre)
        loss_reg = compute_regularization_loss(phi_tgt_pre)
        
        loss = loss_focal + lambda_reg * loss_reg
        
        loss.backward()
        optimizer.step()
```

## Operating characteristics
*   **Time Complexity:** The method runs in real-time on a consumer-grade GPU and at 5 FPS on an iPhone 13 Pro [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** On a validation set, V2 RGBD-CNN achieved PSNR 29.4 dB (28.9 dB bracketed) and SSIM 0.945 (0.942 bracketed) [S1]. V2 LDI-CNN achieved PSNR 29.6 dB (29.1 dB bracketed) and SSIM 0.947 (0.944 bracketed) [S1]. This significantly outperforms Maimone et al. (PSNR 21.6 dB, SSIM 0.816) and Shi et al. (PSNR 23.6 dB, SSIM 0.830) [S1].
*   **Strengths:** Simultaneously achieves high resolution and speckle-free reconstruction [S1]. It is fully automatic, robust to rendered and misaligned real-world inputs, and produces realistic depth boundaries [S1]. It adapts to content via CNN, avoiding unnecessary filtering and artifacts associated with fixed filters [S1].
*   **Limitations:** The V2 RGBD-CNN can misextrapolate occlusion in specific edge cases (specular highlights) [S1]. The method requires a two-stage training process, which is more complex than direct filter tuning [S1].
*   **When to use:** When automatic, speckle-free, high-resolution phase-only hologram synthesis is required for holographic displays, especially for video or live streaming where manual filter tuning is infeasible [S1].

## Background
DDPM was introduced in the TensorHolo V2 system, building upon the TensorHolo V1 framework [S1]. It was developed to overcome the limitations of manual tuning required by traditional methods like AA-DPM and BL-DPM, which trade off between resolution and speckle noise [S1]. The method was published in *Light: Science & Applications* in 2022 by Shi et al. [S1]. It is used in the TensorHolo V2 system for holographic 3D displays, with experimental verification performed on a benchtop holographic display prototype [S1].

## Sources
[S1] End-to-end learning of 3D phase-only holograms for holographic display, https://www.nature.com/articles/s41377-022-00894-6, fetched 2026-10-29
