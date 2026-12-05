# StereoGaussians


## Overview
StereoGaussians is a feed-forward method that predicts a metric 3D Gaussian Splatting (3DGS) representation from a single calibrated stereo pair, enabling nearby-view extrapolation without per-scene optimization [S1, unofficial]. It sets itself apart from siblings like [DepthSplat](24390-feed-forward-generalizable-reconstruction.md) by explicitly transferring frozen stereo features into metric Gaussian prediction using a two-layer structure and an expanded image canvas to support disoccluded and outside-field-of-view content [S1, unofficial]. Unlike [SHARP](24390-feed-forward-generalizable-reconstruction.md), which refines inverse depth through a composer, StereoGaussians fixes the front-layer stereo depth and bounds image-plane offsets to provide a structural prior [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A calibrated rectified stereo pair $(I_L, I_R)$, camera intrinsics $K$ (focal lengths $f_x, f_y$, principal point $c_x, c_y$), and baseline $B$ [S1, unofficial].
*   **Outputs:** A set of $N$ Gaussians $\mathcal{G} = \{(x_i, s_i, q_i, \alpha_i, c_i)\}$ in the left-camera frame, where $x_i$ is position, $s_i$ is scale, $q_i$ is rotation, $\alpha_i$ is opacity, and $c_i$ is color [S1, unofficial].

**Data Structures:**
The method operates on an expanded image canvas of size $(H + 2P) \times (W + 2P)$, where $P$ is the padding per side (default 16 pixels) [S1, unofficial]. The predictor outputs two Gaussian layers (front and back) and a depth offset. Each layer predicts 37 channels per pixel: 1 for opacity, 2 for image-plane offsets, 3 for scale, 4 for quaternion, and 27 for degree-2 spherical harmonic (SH) coefficients [S1, unofficial].

**Steps:**

1.  **Stereo Feature Extraction:**
    Encode the stereo inputs using a frozen pretrained stereo encoder (e.g., FoundationStereo) to obtain a left-reference disparity map $d$ and aligned multiscale features $\{F_s\}$ [S1, unofficial]. The encoder also provides image, context, and recurrent features aligned with the left reference view [S1, unofficial]. Input RGB values in $[0, 1]$ are rescaled to $[0, 255]$ and undergo ImageNet normalization [S1, unofficial].

2.  **Metric Depth Calculation:**
    Compute dense metric depth $z(p)$ for each pixel $p=(u,v)$ using the calibrated disparity $d(p)$:
    $$ z(p) = \text{clip}\left( \frac{f_x B}{d(p)}, z_{\min}, z_{\max} \right) $$
    where $f_x$ is the horizontal focal length in pixels, $B$ is the baseline, and $z_{\min}, z_{\max}$ are clipping bounds [S1, unofficial].

3.  **Descriptor Generation:**
    Construct a dense full-resolution descriptor $\Phi$ by concatenating each feature scale $F_s$ with resized reference RGB ($\downarrow_s I_L$) and stereo depth $z$, then passing through a DPT-style decoder $D$:
    $$ \Phi = D \left[ \{F_s, \downarrow_s I_L, \downarrow_s z\}_s \right] \in \mathbb{R}^{C \times H \times W} $$
    Here, $[\cdot, \cdot]$ denotes channel concatenation, and $\downarrow_s$ resizes inputs to feature scale $s$ (e.g., $s=4$ yields $H/4 \times W/4$) [S1, unofficial]. At each scale, the decoder concatenates encoder features with resized RGB and depth, projecting to 128 channels via a $1 \times 1$ convolution, group normalization, and GELU. RGB is resized bilinearly; depth is resized by nearest-neighbor interpolation. Residual convolution units and coarse-to-fine fusion blocks yield the 128-channel descriptor at original resolution [S1, unofficial].

4.  **Canvas Extension:**
    Extend the reference RGB $I_L$, processed depth $z$, and descriptor $\Phi$ by edge-replication padding $P$ on each side to size $(H + 2P) \times (W + 2P)$ [S1, unofficial]. Update canvas intrinsics: focal lengths remain unchanged, but the principal point shifts to $(\tilde{c}_x, \tilde{c}_y) = (c_x + P, c_y + P)$ [S1, unofficial]. Denote extended inputs as $\tilde{I}_L, \tilde{z}, \tilde{\Phi}$ [S1, unofficial].

5.  **Gaussian Attribute Prediction:**
    Pass extended inputs through a convolutional predictor $H$ to obtain attribute residuals for two Gaussian layers and a back-layer depth offset:
    $$ (\theta_{\text{front}}, \theta_{\text{back}}, \Delta z) = H([\tilde{I}_L, \tilde{z}, \tilde{\Phi}]) $$
    The predictor consists of a shared regressor with two $3 \times 3$ convolutions and intermediate GELU mapping inputs to a 128-channel tensor $h$. Each output branch processes $[h, \tilde{I}_L, \tilde{\Phi}]$ using a $3 \times 3$ convolution, group normalization, GELU, and a final $3 \times 3$ convolution [S1, unofficial].

6.  **Front Layer Geometry:**
    Set front layer depth $z_{\text{front}} = \tilde{z}$ [S1, unofficial]. Compute image-plane offsets $(\delta_{u,\ell}, \delta_{v,\ell}) = \sigma(o_\ell) - 1/2$, bounded to half a canvas pixel per axis, where $o_\ell$ is the 2-channel offset output for layer $\ell$ [S1, unofficial]. Calculate front layer center $x_{\text{front}}(p)$:
    $$ x_{\text{front}}(p) = z_{\text{front}}(p) \tilde{K}^{-1} [u + \delta_{u,\text{front}}, v + \delta_{v,\text{front}}, 1]^\top $$
    where $\tilde{K}$ is the extended canvas intrinsic matrix [S1, unofficial].

7.  **Back Layer Geometry:**
    Compute back layer depth $z_{\text{back}}(p)$ as the local maximum of extended depth $\tilde{z}$ in a $9 \times 9$ neighborhood $\mathcal{N}_9(p)$ plus a learned positive offset:
    $$ z_{\text{back}}(p) = \max_{q \in \mathcal{N}_9(p)} \tilde{z}(q) + \text{softplus}(\Delta z(p)) $$
    where $\Delta z(p)$ is the scalar output from the separate back-layer depth offset branch [S1, unofficial]. Calculate back layer center $x_{\text{back}}(p)$ using the same offset formula as the front layer but with back-layer outputs [S1, unofficial].

8.  **Gaussian Attributes:**
    Define isotropic base scale $s_{0,\ell} = \kappa z_\ell / (f_x f_y)$ following the metric pixel footprint, where $\kappa$ is a constant [S1, unofficial]. Predict Gaussian attributes as residuals around a reference-image DC base with degree-2 SH residuals:
    *   **Scale:** Bounded multiplicative updates.
    *   **Rotation:** Additive quaternion updates.
    *   **Opacity:** Updates in logit space.
    *   **Color:** Degree-2 SH residuals [S1, unofficial].

9.  **Rendering:**
    Concatenate front and back layers. Render target views using both layers without an edge mask restricting the back layer, allowing learned attributes and visibility to determine contributions [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def stereo_gaussians_predict(stereo_pair, intrinsics, baseline):
    I_L, I_R = stereo_pair
    fx, fy = intrinsics['fx'], intrinsics['fy']
    cx, cy = intrinsics['cx'], intrinsics['cy']
    B = baseline
    P = 16  # Default padding
    
    # 1. Stereo Feature Extraction
    I_L_norm = normalize_image(I_L)
    I_R_norm = normalize_image(I_R)
    
    # Frozen encoder outputs: disparity d, multiscale features {F_s}
    # Implementation details for the frozen encoder are not given in the sources [G].
    disparity, features = stereo_encoder(I_L_norm, I_R_norm)
    
    # 2. Metric Depth Calculation
    z_min, z_max = 0.1, 100.0  # Exact bounds not given in sources [G]
    depth = torch.clamp((fx * B) / disparity, min=z_min, max=z_max)
    
    # 3. Descriptor Generation
    scales = [1, 2, 4, 8]  # Exact scales not given in sources [G]
    resized_rgb = [F.interpolate(I_L_norm, scale_factor=1/s, mode='bilinear') for s in scales]
    resized_depth = [F.interpolate(depth.unsqueeze(1), scale_factor=1/s, mode='nearest').squeeze(1) for s in scales]
    
    decoder_inputs = [torch.cat([F, r_rgb, r_depth], dim=1) for F, r_rgb, r_depth in zip(features, resized_rgb, resized_depth)]
    # DPT-style decoder projects to 128 channels, uses GroupNorm and GELU. Implementation not given [G].
    descriptor = dpt_decoder(decoder_inputs)
    
    # 4. Canvas Extension
    pad = nn.ReplicationPad2d(P)
    I_L_ext = pad(I_L_norm)
    depth_ext = pad(depth.unsqueeze(0)).squeeze(0)
    descriptor_ext = pad(descriptor)
    
    cx_ext = cx + P
    cy_ext = cy + P
    fx_ext = fx
    fy_ext = fy
    
    # 5. Gaussian Attribute Prediction
    input_tensor = torch.cat([I_L_ext, depth_ext.unsqueeze(0), descriptor_ext], dim=0)
    
    # Shared regressor: two 3x3 convs with intermediate GELU mapping to 128-channel tensor h
    # Implementation not given [G].
    h = predictor_regressor(input_tensor)
    
    # Output branches: 3x3 conv, GroupNorm, GELU, final 3x3 conv
    # Front branch output: 37 channels
    theta_front = output_branch(h, I_L_ext, descriptor_ext)
    # Back branch output: 37 channels
    theta_back = output_branch(h, I_L_ext, descriptor_ext)
    # Back layer depth offset: 1 channel
    delta_z = depth_offset_branch(h, I_L_ext, descriptor_ext)
    
    # 6. Front Layer Geometry
    z_front = depth_ext
    offset_front = theta_front[:, 1:3, :, :]
    delta_u_front = torch.sigmoid(offset_front[:, 0, :, :]) - 0.5
    delta_v_front = torch.sigmoid(offset_front[:, 1, :, :]) - 0.5
    delta_u_front = torch.clamp(delta_u_front, -0.5, 0.5)
    delta_v_front = torch.clamp(delta_v_front, -0.5, 0.5)
    
    H_ext, W_ext = I_L_ext.shape[1], I_L_ext.shape[2]
    u, v = torch.meshgrid(torch.arange(W_ext), torch.arange(H_ext), indexing='ij')
    u = u.float() + delta_u_front
    v = v.float() + delta_v_front
    
    x_cam = (u - cx_ext) / fx_ext
    y_cam = (v - cy_ext) / fy_ext
    z_cam = torch.ones_like(z_front)
    
    x_front = x_cam * z_front
    y_front = y_cam * z_front
    positions_front = torch.stack([x_front, y_front, z_front], dim=-1)
    
    # 7. Back Layer Geometry
    depth_padded = F.pad(depth_ext, (4, 4, 4, 4), mode='replicate')
    max_depth = F.max_pool2d(depth_padded, kernel_size=9, stride=1)[:, 4:-4, 4:-4]
    z_back = max_depth + F.softplus(delta_z)
    
    offset_back = theta_back[:, 1:3, :, :]
    delta_u_back = torch.sigmoid(offset_back[:, 0, :, :]) - 0.5
    delta_v_back = torch.sigmoid(offset_back[:, 1, :, :]) - 0.5
    delta_u_back = torch.clamp(delta_u_back, -0.5, 0.5)
    delta_v_back = torch.clamp(delta_v_back, -0.5, 0.5)
    
    u_back = u + delta_u_back
    v_back = v + delta_v_back
    
    x_cam_back = (u_back - cx_ext) / fx_ext
    y_cam_back = (v_back - cy_ext) / fy_ext
    
    x_back = x_cam_back * z_back
    y_back = y_cam_back * z_back
    positions_back = torch.stack([x_back, y_back, z_back], dim=-1)
    
    # 8. Gaussian Attributes
    kappa = 1.0  # Constant; exact value not given in sources [G]
    s0_front = kappa * z_front / (fx_ext * fy_ext)
    s0_back = kappa * z_back / (fx_ext * fy_ext)
    
    scale_res_front = theta_front[:, 3:6, :, :]
    scales_front = s0_front * (1 + scale_res_front)
    
    quat_res_front = theta_front[:, 6:10, :, :]
    quats_front = F.normalize(quat_res_front, p=2, dim=1)
    
    alpha_logit_front = theta_front[:, 0, :, :]
    opacities_front = torch.sigmoid(alpha_logit_front)
    
    sh_coeffs_front = theta_front[:, 10:, :, :]
    
    scales_back = s0_back * (1 + theta_back[:, 3:6, :, :])
    quats_back = F.normalize(theta_back[:, 6:10, :, :], p=2, dim=1)
    opacities_back = torch.sigmoid(theta_back[:, 0, :, :])
    sh_coeffs_back = theta_back[:, 10:, :, :]
    
    # 9. Concatenate and Return
    all_positions = torch.cat([positions_front, positions_back], dim=0)
    all_scales = torch.cat([scales_front, scales_back], dim=0)
    all_quats = torch.cat([quats_front, quats_back], dim=0)
    all_opacities = torch.cat([opacities_front, opacities_back], dim=0)
    all_sh_coeffs = torch.cat([sh_coeffs_front, sh_coeffs_back], dim=0)
    
    return all_positions, all_scales, all_quats, all_opacities, all_sh_coeffs

def normalize_image(img):
    img = img * 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (img - mean) / std

def stereo_encoder(I_L, I_R):
    # Returns disparity and multiscale features. Implementation details not given in sources [G].
    raise NotImplementedError("Frozen stereo encoder implementation not given in sources [G]")

def dpt_decoder(inputs):
    # Concatenates features, resized RGB, depth and projects to 128 channels. Implementation details not given in sources [G].
    raise NotImplementedError("DPT decoder implementation not given in sources [G]")

def predictor_regressor(x):
    # Two 3x3 convs with intermediate GELU mapping to 128-channel tensor. Implementation details not given in sources [G].
    raise NotImplementedError("Predictor regressor implementation not given in sources [G]")

def output_branch(h, I_L, descriptor):
    # 3x3 conv, GroupNorm, GELU, final 3x3 conv. Returns 37 channels. Implementation details not given in sources [G].
    raise NotImplementedError("Output branch implementation not given in sources [G]")

def depth_offset_branch(h, I_L, descriptor):
    # Returns scalar back-layer depth offset. Implementation details not given in sources [G].
    raise NotImplementedError("Depth offset branch implementation not given in sources [G]")
```

**Parameters:**
*   **Learning Rate:** $4 \times 10^{-4}$ for AdamW optimizer [S1, unofficial].
*   **Weight Decay:** 0.01 [S1, unofficial].
*   **Momentum Coefficients ($\beta_1, \beta_2$):** (0.9, 0.999) [S1, unofficial].
*   **OneCycleLR Warm-up Steps:** 2,700 (9% of training) [S1, unofficial].
*   **OneCycleLR Initial/Final LR Division Factors:** 25 and 100, respectively [S1, unofficial].
*   **Total Training Steps:** 30,000 [S1, unofficial].
*   **Validation Frequency:** Every 3,000 steps [S1, unofficial].
*   **Model Selection Criterion:** Highest validation PSNR [S1, unofficial].
*   **Rendering Objective Weight for LPIPS:** 0.05 [S1, unofficial].
*   **Decoder Channel Size:** 128 channels [S1, unofficial].
*   **Spatial Downsampling Factor $s$:** Inputs at scale $s=4$ have size $H/4 \times W/4$ [S1, unofficial].
*   **Output Channels per Branch:** 37 channels (opacity: 1, image-plane offset: 2, scale: 3, quaternion: 4, degree-2 SH coefficients: 27) [S1, unofficial].
*   **Back-layer Depth Offset:** Scalar output from a separate branch [S1, unofficial].
*   **Canvas Padding (Default):** 16 pixels [S1, unofficial].
*   **Neighborhood $\mathcal{N}_9(p)$:** A $9 \times 9$ spatial neighborhood [S1, unofficial].
*   **Fast-FoundationStereo Recurrent Updates:** 8 [S1, unofficial].
*   **Fast-FoundationStereo Batch Size:** 32 [S1, unofficial].
*   **Fast-FoundationStereo Training Steps:** 30,000 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Without padding, empty target-border bands appear in rendered views; padding fills these newly exposed regions [S1, unofficial].
*   Fixed front-layer depth limits stereo-error correction [S1, unofficial].
*   Teacher artifacts can persist despite reconstruction-quality filtering [S1, unofficial].
*   Without the DPT descriptor, tabletop distortions and foreground-boundary artifacts occur [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:**
    *   On StereoNVS: 21.261 PSNR, 0.9447 SSIM, 0.0818 LPIPS [S1, unofficial].
    *   On ReplicaGS: 30.266 PSNR, 0.9447 SSIM, 0.0818 LPIPS [S1, unofficial].
    *   Composition improves LPIPS and SSIM but lowers PSNR compared to the composer-free variant (0.614 dB higher PSNR for composer-free) [S1, unofficial].
    *   Removing the back layer reduces PSNR by 0.180 dB on StereoNVS and 3.826 dB on ReplicaGS [S1, unofficial].
    *   Removing 16-pixel padding lowers PSNR by 3.168 dB on StereoNVS and 8.732 dB on ReplicaGS [S1, unofficial].
    *   64-pixel padding improves StereoNVS PSNR/LPIPS by 1.928 dB/0.0034 but lowers ReplicaGS PSNR by 0.101 dB [S1, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths and Limitations:**
    *   **Strengths:** Enables nearby-view extrapolation without per-scene optimization; leverages frozen stereo features for metric geometry; two-layer structure handles disocclusions; expanded canvas handles outside-FoV content [S1, unofficial].
    *   **Limitations:** Fixed front-layer depth limits stereo-error correction; teacher artifacts can persist; evaluation focuses on nearby views [S1, unofficial].
*   **When to use it and when not:** Use when you have a calibrated stereo pair and need to generate nearby novel views without per-scene optimization [S1, unofficial]. Fixed front-layer depth limits stereo-error correction, and the method is evaluated on nearby views [S1, unofficial].

## Background
StereoGaussians was introduced in the paper "StereoGaussians: Feed-Forward 3D Gaussian Splatting from Stereo Images" [S1, unofficial]. It builds on the principles of feed-forward 3DGS prediction and leverages pretrained stereo networks to transfer geometric information into Gaussian attributes [S1, unofficial]. The method is trained on the SceneSplat-Stereo dataset, which pairs stereo inputs with nearby target views from static 3DGS teachers [S1, unofficial]. It is used on StereoNVS and ReplicaGS datasets [S1, unofficial].

## Sources
[S1] StereoGaussians: Feed-Forward 3D Gaussian Splatting from Stereo Images, https://arxiv.org/abs/2609.38592, fetched 2026-10-29 (unofficial)
