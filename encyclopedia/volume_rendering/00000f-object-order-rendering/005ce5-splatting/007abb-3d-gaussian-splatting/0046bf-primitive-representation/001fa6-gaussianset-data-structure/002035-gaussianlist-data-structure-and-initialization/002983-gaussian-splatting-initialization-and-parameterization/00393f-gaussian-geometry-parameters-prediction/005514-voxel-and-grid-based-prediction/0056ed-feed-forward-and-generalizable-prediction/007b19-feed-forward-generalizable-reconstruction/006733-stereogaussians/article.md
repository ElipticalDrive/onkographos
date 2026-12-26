# StereoGaussians
## Overview
StereoGaussians is a feed-forward method that predicts a metric 3D Gaussian Splatting (3DGS) representation from a single calibrated stereo pair, enabling nearby-view extrapolation without per-scene optimization [S1, unofficial]. It distinguishes itself from [AnySplat Pipeline](12847-anysplat-pipeline.md), which refines inverse depth through a composer, by fixing the front-layer stereo depth and bounding image-plane offsets to provide a structural prior [S1, unofficial]. Unlike transformer-based synthesizers that bypass explicit geometry, StereoGaussians uses explicit feed-forward multi-view Gaussian prediction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A calibrated rectified stereo pair $(I_L, I_R)$, camera intrinsics $K$ (focal lengths $f_x, f_y$, principal point $c_x, c_y$), and baseline $B$ [S1, unofficial].
*   **Outputs:** A set of $N$ Gaussians $\mathcal{G} = \{(x_i, s_i, q_i, \alpha_i, c_i)\}$ in the left-camera frame, where $x_i$ is position, $s_i$ is scale, $q_i$ is rotation (quaternion), $\alpha_i$ is opacity, and $c_i$ is color [S1, unofficial].

**Data Structures:**
The method operates on a dense descriptor $\Phi \in \mathbb{R}^{C \times H \times W}$ and Gaussian attributes predicted per pixel on an expanded canvas [S1, unofficial].
*   **Descriptor $\Phi$:** Concatenation of stereo features, resized RGB, and resized depth at multiple scales [S1, unofficial].
*   **Gaussian Attributes (per layer):**
    *   Opacity: 1 channel (logit space) [S1, unofficial].
    *   Image-plane offset: 2 channels ($\delta_u, \delta_v$) [S1, unofficial].
    *   Scale: 3 channels (isotropic base scale + multiplicative residual) [S1, unofficial].
    *   Rotation: 4 channels (quaternion residual) [S1, unofficial].
    *   Color: 27 channels (degree-2 spherical harmonic coefficients) [S1, unofficial].
    *   Total per layer: 37 channels [S1, unofficial].
*   **Back-layer Depth Offset:** 1 scalar channel [S1, unofficial].

**Parameters:**
*   **Padding $P$:** Default 16 pixels per side for canvas expansion [S1, unofficial].
*   **Neighborhood $N_9(p)$:** 9x9 spatial neighborhood for back-layer depth estimation [S1, unofficial].
*   **Optimizer:** AdamW, learning rate $4 \times 10^{-4}$, weight decay 0.01, $\beta_1=0.9, \beta_2=0.999$ [S1, unofficial].
*   **Scheduler:** OneCycleLR, 2,700 warm-up steps (9% of training), initial/final LR division factors 25/100 [S1, unofficial].
*   **Training Steps:** 30,000 [S1, unofficial].
*   **Loss Weight:** LPIPS weight 0.05 [S1, unofficial].

**Steps:**

1.  **Stereo Feature Extraction:**
    Encode the stereo inputs $(I_L, I_R)$ using a frozen pretrained stereo encoder (e.g., FoundationStereo) to obtain a left-reference disparity map $d$ and aligned multiscale features $\{F_s\}$ [S1, unofficial]. Input RGB is rescaled from $[0, 1]$ to $[0, 255]$ and normalized with ImageNet statistics [S1, unofficial].

2.  **Metric Depth Calculation:**
    Compute metric depth $z(p)$ for each pixel $p=(u,v)$ using the disparity $d(p)$:
    $$ z(p) = \text{clip}\left( \frac{f_x B}{d(p)}, z_{\min}, z_{\max} \right) $$
    where $f_x$ is the horizontal focal length in pixels, $B$ is the baseline, and $z_{\min}, z_{\max}$ are clipping bounds [S1, unofficial].

3.  **Descriptor Generation:**
    Construct a dense full-resolution descriptor $\Phi$ by concatenating stereo features with resized reference RGB and depth at each scale $s$:
    $$ \Phi = D \left[ \{ F_s, \downarrow_s I_L, \downarrow_s z \} \right]_s \in \mathbb{R}^{C \times H \times W} $$
    where $D$ is a DPT-style decoder, $[\cdot, \cdot]$ denotes channel concatenation, and $\downarrow_s$ resizes inputs to feature scale $s$ (e.g., $s=4$ yields $H/4 \times W/4$) [S1, unofficial]. RGB is resized bilinearly; depth is resized by nearest-neighbor interpolation [S1, unofficial]. At each scale, features are projected to 128 channels via $1 \times 1$ convolution, group normalization, and GELU [S1, unofficial].

4.  **Canvas Expansion:**
    Extend the reference RGB $I_L$, processed depth $z$, and descriptor $\Phi$ by edge-replication padding $P$ on each side to size $(H + 2P) \times (W + 2P)$ [S1, unofficial]. Denote extended inputs as $\tilde{I}_L, \tilde{z}, \tilde{\Phi}$. Update canvas intrinsics: Focal lengths remain unchanged [S1, unofficial]. Principal point shifts to $\tilde{c}_x = c_x + P, \tilde{c}_y = c_y + P$ [S1, unofficial].

5.  **Gaussian Prediction:**
    Pass extended inputs through a convolutional predictor $H$ to obtain attribute residuals:
    $$ (\theta_{\text{front}}, \theta_{\text{back}}, \Delta z) = H([\tilde{I}_L, \tilde{z}, \tilde{\Phi}]) $$
    The predictor $H$ consists of a shared regressor (two $3 \times 3$ convolutions with intermediate GELU) mapping inputs to a 128-channel tensor $h$, followed by three output branches [S1, unofficial]. Each output branch processes $[h, \tilde{I}_L, \tilde{\Phi}]$ using a $3 \times 3$ convolution, group normalization, GELU, and a final $3 \times 3$ convolution [S1, unofficial].

6.  **Front Layer Geometry:**
    *   **Depth:** $z_{\text{front}} = \tilde{z}$ [S1, unofficial].
    *   **Center:** Compute image-plane offsets $(\delta_{u,\ell}, \delta_{v,\ell}) = \sigma(o_\ell) - 1/2$, bounded to half a canvas pixel per axis [S1, unofficial]. The center is:
        $$ x_{\text{front}}(p) = z_{\text{front}}(p) \tilde{K}^{-1} [u + \delta_{u,\ell}, v + \delta_{v,\ell}, 1]^\top $$
        where $\tilde{K}$ is the expanded canvas intrinsic matrix [S1, unofficial].

7.  **Back Layer Geometry:**
    *   **Depth:** Compute the local maximum depth in a 9x9 neighborhood $N_9(p)$ plus a learned positive offset:
        $$ z_{\text{back}}(p) = \max_{q \in N_9(p)} \tilde{z}(q) + \text{softplus}(\Delta z(p)) $$
        [S1, unofficial].
    *   **Center:** Compute $x_{\text{back}}(p)$ using $z_{\text{back}}$ and the same offset formula as the front layer [S1, unofficial].

8.  **Gaussian Attributes:**
    *   **Base Scale:** Isotropic base scale $s_{0,\ell} = \kappa z_\ell / (f_x f_y)$ follows the metric pixel footprint [S1, unofficial].
    *   **Residuals:** Predict Gaussian attributes as residuals around a reference-image DC base with degree-2 spherical-harmonic (SH) residuals: bounded multiplicative scale updates, additive quaternion updates, and opacity updates in logit space [S1, unofficial].

9.  **Rendering and Training:**
    Concatenate front and back layers. Render target views using both layers without an edge mask restricting the back layer [S1, unofficial]. Train the predictor via differentiable Gaussian rendering with target-image supervision (MSE + 0.05 LPIPS) from the SceneSplat-Stereo dataset, keeping the stereo encoder frozen [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class StereoGaussians:
    def __init__(self, encoder, predictor, padding=16):
        self.encoder = encoder  # Frozen, e.g., FoundationStereo
        self.predictor = predictor  # Trainable H
        self.padding = padding
        self.kappa = 1.0  # Constant for base scale

    def forward(self, I_L, I_R, K, B, z_min, z_max, H, W):
        """
        I_L, I_R: Tensor [B, 3, H, W], RGB in [0, 1]
        K: Tensor [B, 3, 3] or intrinsics dict
        B: Baseline distance
        H, W: Input height and width
        """
        # 1. Preprocessing
        I_L_norm = (I_L * 255.0)
        I_L_norm = F.normalize(I_L_norm, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        # 2. Stereo Encoding
        d, F_s = self.encoder(I_L_norm, I_R)
        
        # 3. Metric Depth
        f_x = K[:, 0, 0]
        d_clipped = torch.clamp(d, min=1e-3, max=1e3)
        z = torch.clamp((f_x.unsqueeze(-1).unsqueeze(-1) * B) / d_clipped, min=z_min, max=z_max)
        
        # 4. Descriptor Generation
        scales = [4, 2, 1]  # Example scales; exact scales depend on encoder
        descriptor_inputs = []
        for s in scales:
            I_L_s = F.interpolate(I_L, size=(H//s, W//s), mode='bilinear', align_corners=False)
            z_s = F.interpolate(z, size=(H//s, W//s), mode='nearest')
            feat = torch.cat([F_s[s], I_L_s, z_s], dim=1)
            # Project to 128 channels via 1x1 conv, GroupNorm, GELU
            feat = nn.Sequential(
                nn.Conv2d(feat.shape[1], 128, 1),
                nn.GroupNorm(8, 128),
                nn.GELU()
            )(feat)
            descriptor_inputs.append(feat)
        
        # Coarse-to-fine fusion to get full resolution descriptor Phi
        # Sources do not specify exact fusion blocks.
        Phi = descriptor_inputs[-1]
        for i in range(len(descriptor_inputs)-2, -1, -1):
            Phi = F.interpolate(Phi, size=descriptor_inputs[i].shape[2:], mode='bilinear', align_corners=False)
            Phi = nn.Sequential(
                nn.Conv2d(Phi.shape[1], 128, 1),
                nn.GroupNorm(8, 128),
                nn.GELU()
            )(Phi)
            Phi = Phi + descriptor_inputs[i]
        Phi = nn.Conv2d(128, 128, 1)(Phi)  # Final projection to C channels
        
        # 5. Canvas Expansion
        P = self.padding
        I_L_pad = F.pad(I_L, (P, P, P, P), mode='replicate')
        z_pad = F.pad(z, (P, P, P, P), mode='replicate')
        Phi_pad = F.pad(Phi, (P, P, P, P), mode='replicate')
        
        # 6. Prediction
        theta_front, theta_back, delta_z = self.predictor([I_L_pad, z_pad, Phi_pad])
        
        # 7. Front Layer
        z_front = z_pad
        o_front = theta_front[:, :2, :, :]
        delta_uv_front = torch.sigmoid(o_front) - 0.5
        delta_uv_front = torch.clamp(delta_uv_front, min=-0.5, max=0.5)
        
        centers_front = self.compute_centers(z_front, delta_uv_front, K, P, H, W)
        
        # 8. Back Layer
        z_padded_max = F.pad(z_pad, (4, 4, 4, 4), mode='replicate')
        z_max_9x9 = F.max_pool2d(z_padded_max, kernel_size=9, stride=1)
        z_back = z_max_9x9 + F.softplus(delta_z)
        
        o_back = theta_back[:, :2, :, :]
        delta_uv_back = torch.sigmoid(o_back) - 0.5
        delta_uv_back = torch.clamp(delta_uv_back, min=-0.5, max=0.5)
        
        centers_back = self.compute_centers(z_back, delta_uv_back, K, P, H, W)
        
        # 9. Attributes
        f_y = K[:, 1, 1]
        s_base = self.kappa * z_front / (f_x * f_y)
        
        alpha_front = torch.sigmoid(theta_front[:, 2:3, :, :])
        scale_front = s_base.unsqueeze(1) * (1.0 + torch.tanh(theta_front[:, 3:6, :, :]))
        quat_front = torch.nn.functional.normalize(theta_front[:, 6:10, :, :], dim=1)
        color_front = theta_front[:, 10:, :, :]
        
        alpha_back = torch.sigmoid(theta_back[:, 2:3, :, :])
        scale_back = s_base.unsqueeze(1) * (1.0 + torch.tanh(theta_back[:, 3:6, :, :]))
        quat_back = torch.nn.functional.normalize(theta_back[:, 6:10, :, :], dim=1)
        color_back = theta_back[:, 10:, :, :]
        
        Gaussians = {
            'centers': torch.cat([centers_front, centers_back], dim=0),
            'scales': torch.cat([scale_front, scale_back], dim=0),
            'quats': torch.cat([quat_front, quat_back], dim=0),
            'alphas': torch.cat([alpha_front, alpha_back], dim=0),
            'colors': torch.cat([color_front, color_back], dim=0)
        }
        
        return Gaussians

    def compute_centers(self, z, delta_uv, K, P, H, W):
        # Create meshgrid for pixel coordinates
        u = torch.arange(W + 2*P, device=z.device).float().view(1, 1, 1, -1)
        v = torch.arange(H + 2*P, device=z.device).float().view(1, 1, -1, 1)
        # Shifted coordinates
        u_shifted = u + delta_uv[:, 0:1, :, :]
        v_shifted = v + delta_uv[:, 1:2, :, :]
        # Ray direction in camera space
        fx = K[:, 0, 0].view(-1, 1, 1, 1)
        fy = K[:, 1, 1].view(-1, 1, 1, 1)
        cx = K[:, 0, 2].view(-1, 1, 1, 1) + P
        cy = K[:, 1, 2].view(-1, 1, 1, 1) + P
        x = (u_shifted - cx) / fx
        y = (v_shifted - cy) / fy
        z_expanded = z.unsqueeze(1)
        centers = torch.stack([x * z_expanded, y * z_expanded, z_expanded], dim=-1)
        return centers
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of pixels and Gaussians [G]. The feed-forward nature allows real-time inference once trained, avoiding per-scene optimization [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of Gaussians predicted per pixel (2 layers) plus the descriptor memory [G]. The expanded canvas increases memory usage by $(1 + 2P/H)(1 + 2P/W)$ compared to the original image size [S1, unofficial].
*   **Measured Performance:**
    *   On StereoNVS: 21.261 PSNR, 0.9447 SSIM, 0.0818 LPIPS [S1, unofficial].
    *   On ReplicaGS: 30.266 PSNR, 0.9447 SSIM, 0.0818 LPIPS [S1, unofficial].
*   **Scaling:** Performance degrades if padding is removed (3.168 dB PSNR drop on StereoNVS, 8.732 dB on ReplicaGS) or if the back layer is removed (0.180 dB drop on StereoNVS, 3.826 dB on ReplicaGS) [S1, unofficial].
*   **Strengths:** Handles disoccluded content and outside-field-of-view regions effectively. Generalizes to unseen scenes without fine-tuning [S1, unofficial].
*   **Limitations:** Fixed front-layer depth limits stereo-error correction. Teacher artifacts from the training data (SceneSplat-Stereo) can persist [S1, unofficial]. Evaluation is focused on nearby views [S1, unofficial].

## Background
StereoGaussians was introduced in the paper "StereoGaussians: Feed-Forward 3D Gaussian Splatting from Stereo Images" [S1, unofficial]. It builds on the principles of feed-forward 3DGS methods, adapting them for stereo inputs [S1, unofficial]. The method utilizes a frozen FoundationStereo encoder and a DPT-style decoder to transfer stereo features into Gaussian attributes [S1, unofficial]. It was trained on the SceneSplat-Stereo dataset, which pairs stereo inputs with nearby target views from 803 training scenes [S1, unofficial].

## Sources
[S1] StereoGaussians: Feed-Forward 3D Gaussian Splatting from Stereo Images, https://arxiv.org/abs/2609.38592, fetched 2026-10-29 (unofficial)
