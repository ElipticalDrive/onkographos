# Sky Modeling Architecture

Also called: Sky Modeling Network, Sky Modeling and Editing, SkyEncoder-SkyDecoder

## Overview
The Sky Modeling Architecture is an encoder-decoder neural network that compresses a Low Dynamic Range (LDR) sky panorama into a low-dimensional feature vector and decodes it into a High Dynamic Range (HDR) sky dome [S1]. It explicitly predicts the sun's peak intensity and direction alongside a latent code, enabling precise control and editing of the brightest light source [S1]. This explicit parameterization outperforms representations relying solely on latent vectors or explicit azimuths in terms of HDR reconstruction accuracy and peak direction estimation [S1].

## How it works

### Inputs and Outputs
*   **Input:** An LDR sky panorama $I_{LDR} \in \mathbb{R}^{3 \times H \times W}$ and a positional encoding tensor $P \in \mathbb{R}^{3 \times H \times W}$, where each pixel contains the unit direction vector for that pixel location in equi-rectangular projection [S1].
*   **Output:** An HDR sky dome $I_{HDR} \in \mathbb{R}^{3 \times 64 \times 256}$ [S1].
*   **Intermediate:** A sky feature vector $\hat{f} \in \mathbb{R}^d$ (with $d=64$ per implementation details) [S1].

### Data Structures

**Sky Feature Vector ($\hat{f}$)**
The vector $\hat{f}$ is structured into three components [S1]:
1.  **Peak Intensity ($\hat{f}_{intensity}$):** $\mathbb{R}^3$, representing the RGB peak intensity of the sun [S1].
2.  **Peak Direction ($\hat{f}_{dir}$):** $\mathbb{R}^3$, representing the 3D unit direction vector of the sun [S1].
3.  **Latent Code ($\hat{f}_{latent}$):** $\mathbb{R}^{d-6}$, encoding the remaining sky content [S1].

**Positional Encoding ($P$)**
A tensor of shape $\mathbb{R}^{3 \times H \times W}$ where each pixel $(u, v)$ contains the 3D unit vector $\mathbf{u}$ corresponding to the viewing direction of that pixel [S1].

### Network Architecture

The architecture consists of a Sky Encoder and a Sky Decoder (2D UNet) [S1].

**1. Sky Encoder**
The encoder comprises two separate 2D CNNs, one predicting peak information and the other predicting the latent code [S1].
*   **Structure:** Each CNN contains 5 downsampling conv-blocks [S1].
*   **Channel Dimensions:** The intermediate output channel dimensions for the downsampling path are $(64, 128, 256, 256, 256)$ [S1].
*   **Conv-Block:** Contains two 2D convolution layers, followed by Batch Normalization and ReLU activation [S1].
*   **Backbone:** Both branches extract features from a shared ResNet50 backbone [S1].

**2. Sky Decoder (2D UNet)**
The decoder reconstructs the HDR sky from the encoded features [S1].
*   **Input Construction:** The decoder takes a 7-channel input tensor constructed by concatenating:
    1.  **Peak Direction Encoding:** A 1-channel tensor $E_{dir} \in \mathbb{R}^{1 \times H \times W}$ [S1]. For each pixel with direction $\mathbf{u}$, the value is computed as:
        $$ E_{dir}(\mathbf{u}) = e^{100(\mathbf{u} \cdot \hat{f}_{dir} - 1)} $$
        This creates a spherical Gaussian lobe centered at the predicted peak direction [S1].
    2.  **Peak Intensity Encoding:** A 3-channel tensor $E_{int} \in \mathbb{R}^{3 \times H \times W}$ [S1]. The values are assigned as:
        $$ E_{int}(\mathbf{u}) = \begin{cases} \hat{f}_{intensity} & \text{if } E_{dir}(\mathbf{u}) \geq 0.98 \\ 0 & \text{otherwise} \end{cases} $$
        This isolates the peak intensity to the region around the sun [S1].
    3.  **Positional Encoding:** The original 3-channel $P$ tensor used in the encoder [S1].
*   **Structure:** 5 downsampling conv-blocks and 5 upsampling conv-blocks connected with residual links [S1].
*   **Channel Dimensions:** The intermediate output channel dimensions are $(64, 128, 256, 256, 256, 256, 128, 64, 32, 16)$ [S1].
*   **Latent Fusion:** The latent code $\hat{f}_{latent}$ is concatenated with the latent vector output by the 2D UNet to jointly decode the final HDR sky dome [S1].

### Training Procedure

1.  **Pre-training:** The sky encoder-decoder is pre-trained on a dataset of outdoor HDR panoramas [S1].
2.  **Freezing:** After pre-training, the decoder weights are frozen [S1].
3.  **Integration:** The fixed decoder is integrated into the sky prediction branch of the larger hybrid lighting prediction network [S1].
4.  **Alternating Training:** During the training of the full system, the process alternates between end-to-end training and teacher forcing [S1].
5.  **Pseudo-label Generation:** The pre-trained network is used to generate HDR pseudo-labels for supervision in scenarios lacking real HDR data [S1].

### Peak Editing
To edit the sky, the explicit components of the sky vector $\hat{f}$ are modified to create an edited vector $\hat{f}^{edit} = (\hat{f}_{intensity}^{edit}, \hat{f}_{dir}^{edit}, \hat{f}_{latent})$ [S1]. This edited vector is fed into the frozen sky decoder to produce an edited HDR sky dome, effectively disentangling the sun peak from the background [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        return out

class SkyEncoderBranch(nn.Module):
    def __init__(self, out_channels):
        super().__init__()
        # 5 downsampling conv-blocks with channels (64, 128, 256, 256, 256)
        self.blocks = nn.ModuleList()
        in_ch = 2048  # Output dimension from ResNet50 backbone
        dims = [64, 128, 256, 256, 256]
        for d in dims:
            self.blocks.append(ConvBlock(in_ch, d))
            in_ch = d
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_ch, out_channels)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.pool(x).view(x.size(0), -1)
        return self.fc(x)

class SkyDecoderUNet(nn.Module):
    def __init__(self, in_channels, latent_dim, channels):
        super().__init__()
        # channels: [64, 128, 256, 256, 256, 256, 128, 64, 32, 16]
        # 5 downsampling, 1 bottleneck, 4 upsampling stages (matches evidence list)
        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        
        # Downsampling (5 blocks)
        current_ch = in_channels
        for i in range(5):
            self.down_blocks.append(ConvBlock(current_ch, channels[i]))
            current_ch = channels[i]
            
        # Bottleneck latent fusion
        self.latent_fusion = nn.Linear(latent_dim, channels[5])
        
        # Upsampling (5 blocks total: 4 explicit + 1 final output stage)
        up_dims = channels[6:]  # [128, 64, 32, 16]
        for i in range(len(up_dims)):
            self.up_blocks.append(UpConvBlock(channels[5+i], up_dims[i]))
        # Final upsampling to match 5 up-blocks requirement
        self.up_blocks.append(UpConvBlock(up_dims[-1], 3))
            
        self.final_conv = nn.Conv2d(3, 3, kernel_size=1)

    def forward(self, x, latent_code):
        # Downsample
        skips = []
        for block in self.down_blocks:
            x = block(x)
            skips.append(x)
            
        # Latent fusion at bottleneck
        b, c, h, w = x.shape
        latent_expanded = self.latent_fusion(latent_code).view(b, -1, 1, 1).expand(b, -1, h, w)
        x = torch.cat([x, latent_expanded], dim=1)
        
        # Upsample
        for i, block in enumerate(self.up_blocks):
            skip = skips[4-i]
            x = block(x, skip)
            
        x = self.final_conv(x)
        return x

class UpConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels * 2, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x

class SkyModelingNetwork(nn.Module):
    def __init__(self, latent_dim=58, peak_dim=6):
        super().__init__()
        # Shared ResNet50 backbone feature extractor
        self.backbone = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Two separate branches after backbone
        self.encoder_peak = SkyEncoderBranch(peak_dim)
        self.encoder_latent = SkyEncoderBranch(latent_dim)
        
        # Decoder: 2D UNet
        self.decoder = SkyDecoderUNet(
            in_channels=7,
            latent_dim=latent_dim,
            channels=[64, 128, 256, 256, 256, 256, 128, 64, 32, 16]
        )

    def forward(self, ldr_panorama, positional_encoding):
        """
        Args:
            ldr_panorama: Tensor of shape (B, 3, H, W)
            positional_encoding: Tensor of shape (B, 3, H, W)
        Returns:
            hdr_sky: Tensor of shape (B, 3, 64, 256)
            sky_vector: Tuple (intensity, direction, latent)
        """
        # 1. Encode
        encoder_input = torch.cat([ldr_panorama, positional_encoding], dim=1)
        features = self.backbone(encoder_input)
        features = features.view(features.size(0), -1)
        
        peak_params = self.encoder_peak(features)
        intensity = peak_params[:, :3]
        direction = peak_params[:, 3:]
        direction = F.normalize(direction, dim=-1)
        latent = self.encoder_latent(features)
        
        sky_vector = (intensity, direction, latent)
        
        # 2. Decode
        peak_dir_enc = self.compute_peak_direction_encoding(direction, positional_encoding)
        peak_int_enc = self.compute_peak_intensity_encoding(intensity, peak_dir_enc)
        
        decoder_input = torch.cat([peak_dir_enc, peak_int_enc, positional_encoding], dim=1)
        hdr_sky = self.decoder(decoder_input, latent)
        
        return hdr_sky, sky_vector

    def compute_peak_direction_encoding(self, direction, positional_encoding):
        """
        Computes the 1-channel peak direction encoding.
        PeakDirEncoding(u) = e^(100(u . f_dir - 1))
        """
        dir_expanded = direction.view(-1, 3, 1, 1)
        dot_product = torch.sum(dir_expanded * positional_encoding, dim=1)
        encoding = torch.exp(100.0 * (dot_product - 1.0))
        return encoding.unsqueeze(1)

    def compute_peak_intensity_encoding(self, intensity, peak_dir_enc):
        """
        Computes the 3-channel peak intensity encoding.
        Assign intensity if PeakDirEncoding >= 0.98, else 0.
        """
        mask = (peak_dir_enc >= 0.98).float()
        intensity_expanded = intensity.view(-1, 3, 1, 1)
        return intensity_expanded * mask

    def edit_sky(self, edited_intensity, edited_direction, edited_latent, positional_encoding):
        """
        Generates an HDR sky from an edited sky vector.
        """
        edited_direction = F.normalize(edited_direction, dim=-1)
        peak_dir_enc = self.compute_peak_direction_encoding(edited_direction, positional_encoding)
        peak_int_enc = self.compute_peak_intensity_encoding(edited_intensity, peak_dir_enc)
        decoder_input = torch.cat([peak_dir_enc, peak_int_enc, positional_encoding], dim=1)
        hdr_sky = self.decoder(decoder_input, edited_latent)
        return hdr_sky
```

## Operating characteristics

*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method achieves an HDR reconstruction MSE of $7.49 \times 10^{-2}$ and a median peak direction angular error of $3.38^\circ$ [S1]. Compared to a baseline using a latent vector with explicit azimuth, this method achieves lower HDR reconstruction MSE ($7.49 \times 10^{-2}$ vs $10.56 \times 10^{-2}$) and lower peak direction angular error ($3.38^\circ$ vs $5.67^\circ$) [S1].
*   **Strengths:** Explicit control over sun peak intensity and direction enables easy editing [S1]. The architecture accurately reconstructs extreme intensity values (sun peaks) [S1]. It can generate HDR pseudo-labels for training other models when HDR data is scarce [S1].
*   **Limitations:** Relies on the quality of the LDR input [S1].
*   **When to use:** When HDR sky prediction from LDR images is required, especially if control over the sun's position and intensity is needed for virtual object insertion or lighting estimation [S1].
*   **When not to use:** Not given in the sources.

## Background

The Sky Modeling Architecture was introduced in the paper "Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion" by Z. Wang et al. [S1]. The work addresses the challenge of estimating HDR lighting for street scenes to enable realistic virtual object insertion [S1]. A key component is the sky modeling network, which learns a low-dimensional feature space for the sky dome [S1]. The authors note that previous methods used a latent vector with explicit azimuth, but their approach with explicit peak direction and intensity outperforms it in reconstruction accuracy and direction estimation [S1]. The architecture is part of a larger hybrid lighting prediction network that also estimates volumetric lighting [S1].

## Sources

[S1] Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion, https://doi.org/10.1007/978-3-031-20086-1_22, fetched 2026-10-30
