# U-Net Based Denoising

Also called: Convolutional Denoiser, Deep Learning Enhancement (U-Net), Denoiser, U-Net Denoiser, U-Net Post-processing

## Overview
U-Net based denoising employs a convolutional neural network with an encoder-decoder architecture to suppress noise and artifacts from reconstructed volumetric data or rendered images [S1, unofficial]. It distinguishes itself from kernel-based or physics-informed iterative methods by learning a direct non-linear mapping from noisy auxiliary features to clean ground truth, prioritizing high-frequency detail preservation such as specular highlights or anatomical edges [S1, unofficial]. This method builds on [Denoising via Neural Auxiliary Features](10536-denoising-via-neural-auxiliary-features.md) by utilizing the shared principle of neural reconstruction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A noisy tensor $x$ (e.g., CT reconstruction or rendered image) normalized to the $[0, 1]$ range [S1, unofficial]. For 3D volumes, processing occurs slice-by-slice along the axial direction [S1, unofficial].
*   **Output:** A denoised tensor $\hat{y}$ with identical spatial dimensions as the input [S1, unofficial].

**Data Structures:**
The core data structure is the `UNet` module, composed of an encoder `enc` and a decoder `dec` [S1, unofficial].
*   **Encoder (`enc`):** A sequential block: `Conv2d(1, 32, kernel_size=3, stride=1, padding=1)` followed by `ReLU`, then `Conv2d(32, 64, kernel_size=3, stride=2, padding=1)` followed by `ReLU` [S1, unofficial].
*   **Decoder (`dec`):** A sequential block: `ConvTranspose2d(64, 32, kernel_size=2, stride=2)` followed by `ReLU`, then `Conv2d(32, 1, kernel_size=1)` with linear output [S1, unofficial].

**Numbered Steps:**
1.  Load pre-trained `UNet` weights from `MODEL_PATH` [S1, unofficial].
2.  Normalize input volume to the $[0, 1]$ range [S1, unofficial].
3.  For each slice $s$ in the axial direction:
    a. Convert the slice to a tensor.
    b. Add batch and channel dimensions to form input $x \in \mathbb{R}^{1 \times 1 \times H \times W}$ [S1, unofficial].
    c. Pass $x$ through `enc` to extract latent features.
    d. Pass the latent features through `dec` to produce output slice $\hat{y}_s$ [S1, unofficial].
    e. Store $\hat{y}_s$ in the output volume [S1, unofficial].
4.  Normalize the enhanced volume and save [S1, unofficial].

**Formulas:**
*   Training objective (MSE loss): $L = \frac{1}{N} \sum_{i=1}^{N} \| \text{UNet}(x_i) - y_i \|^2$, where $x_i$ is the noisy input, $y_i$ is the clean target, and $N$ is the number of training samples [S1, unofficial].

**Parameters:**
*   `MODEL_PATH`: Path to the pre-trained model weights, default `'denoiser.pt'` [S1, unofficial].
*   Training uses the Adam optimizer with learning rate $1 \times 10^{-3}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Dimension Reduction:** The encoder's `stride=2` halves spatial dimensions, and the decoder's `stride=2` transposed convolution restores them, requiring input dimensions to be even for exact spatial reconstruction [G].
*   **Normalization:** Input must be normalized to $[0, 1]$ before inference, as model weights were trained on normalized data [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder: Conv2d(1,32,3,1,1)+ReLU, Conv2d(32,64,3,2,1)+ReLU
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        # Decoder: ConvTranspose2d(64,32,2,2)+ReLU, Conv2d(32,1,1)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=1)
        )

    def forward(self, x):
        features = self.enc(x)
        output = self.dec(features)
        return output

def denoise_volume(volume_np, model_path='denoiser.pt'):
    """
    volume_np: numpy array of shape (D, H, W) or (H, W)
    Returns: denoised numpy array
    """
    model = UNet()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    vol_min = volume_np.min()
    vol_max = volume_np.max()
    if vol_max == vol_min:
        return volume_np
    normalized_vol = (volume_np - vol_min) / (vol_max - vol_min)

    is_3d = normalized_vol.ndim == 3
    denoised_slices = []

    if is_3d:
        for z in range(normalized_vol.shape[0]):
            slice_2d = normalized_vol[z, :, :]
            x = torch.tensor(slice_2d, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                y_hat = model(x)
            denoised_slices.append(y_hat.squeeze().numpy())
        denoised_vol = np.stack(denoised_slices, axis=0)
    else:
        x = torch.tensor(normalized_vol, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            y_hat = model(x)
        denoised_vol = y_hat.squeeze().numpy()

    return denoised_vol
```

## Subtopics

### Post-Processing
Uses a standard three-layer U-Net architecture enhanced with a single residual block based on Fast Fourier Convolution (FFC) [S2]. This variant is chosen to specifically enhance the reconstruction of high-frequency details in radiance field rendering, outperforming standard U-Nets in metrics like LPIPS and SSIM on datasets like Mip-NeRF360 [S2].

### Post-processing Network D_θ
A denoiser network $D_\theta$ trained within the RED (Regularization by Denoising) framework [S3]. It is constructed to be nonexpansive to ensure stability and convergence of the RED updates [S3]. This is achieved by unrolling the network $q$ times, where the training loss minimizes the distance between each iteration $D_\theta^{(j)}(\tilde{f})$ and the ground truth $f^\dagger$ [S3]. This variant is used for artifact removal in sparse-view X-ray CT reconstruction [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method effectively removes noise and artifacts from FDK and iterative reconstructions, improving visual quality [S1, unofficial]. In radiance fields, the FFC-enhanced variant achieves higher PSNR and SSIM than Instant-NGP and 3DGS [S2].
*   **Strengths:** Simple architecture, easy to implement, effective for removing structured artifacts and noise [S1, unofficial][S3].
*   **Limitations:** The specific architecture described is shallow (2 encoder layers), which may limit capacity for complex noise patterns compared to deeper U-Nets [S1, unofficial]. The method requires paired training data (noisy and clean) [S1, unofficial][S3].

## Background
In the context of volume rendering and CT reconstruction, the method is used as a post-processing step to enhance reconstructions from methods like Filtered Back Projection (FDK) or iterative solvers (SIRT) [S1, unofficial]. The specific implementation cited is part of a physics-aware CT reconstruction pipeline [S1, unofficial]. The non-expansive variant is derived from the RED framework for sparse-view X-ray CT [S3].

## Sources
[S1] ayush-chauhan-1202/physics-aware-ct-reconstruction, https://github.com/ayush-chauhan-1202/physics-aware-ct-reconstruction, fetched 2026-10-27 (unofficial)
[S2] INPC: Implicit Neural Point Clouds for Radiance Field Rendering, https://doi.org/10.1109/3dv66043.2025.00021, fetched 2026-10-26
[S3] Neural field regularization by denoising for 3D sparse-view X-ray computed tomography, https://doi.org/10.1109/3DV62453.2024.00094, fetched 2026-10-26
