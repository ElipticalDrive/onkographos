# GazeNeRF
## Overview
GazeNeRF is a 3D-aware gaze redirection method that reformulates the task as a neural volume rendering problem [S1]. It uses a two-stream MLP architecture to separately predict volumetric features for the face and eye regions, allowing for rigid 3D rotation of the eye features to achieve gaze redirection while preserving identity [S1]. Unlike 2D methods that apply weak rotation priors to mixed features, GazeNeRF explicitly models the 3D nature of eyeball rotation and face deformation via separate volumetric streams [S1]. It differs from EyeNeRF by focusing on gaze redirection accuracy and using disentangled feature streams with explicit 3D rotation, whereas EyeNeRF focuses on high-fidelity rendering and relighting quality [S1].
## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D spatial position $\mathbf{x}$, view direction $\mathbf{d}$, target gaze label $\mathbf{g}$ (2D vector of pitch and yaw angles in radians), and four learnable latent codes: shape $\mathbf{z}_{sh}$, expression $\mathbf{z}_{ex}$, texture $\mathbf{z}_{te}$, and illumination $\mathbf{z}_{il}$ [S1].
*   **Outputs:** Rendered 2D images for the whole face ($I_{wf}$), face-only ($I_{fw/o}$), and eyes-only ($I_e$) [S1].

**Data Structures:**
*   **Two-stream MLPs:** Two separate Multi-Layer Perceptrons, $h_{\theta_e}$ for eyes and $h_{\theta_{fw/o}}$ for face-only, with learnable parameters $\theta_e$ and $\theta_{fw/o}$ [S1].
*   **Volume Feature Maps:** Low-resolution feature maps $F_{fw/o}$ and $F_e$ with dimensions $\mathbb{R}^{64 \times 64 \times 258}$ [S1].
*   **Rotated Eye Feature Map:** $F_e$ is reshaped to $\mathbb{R}^{64 \times 64 \times 86 \times 3}$ to facilitate 3D rotation matrix multiplication [S1].
*   **Masks:** Binary masks for the whole face ($M_{wf}$), face-only ($M_f$), and eyes ($M_e$) are generated using face parsing models [S1].

**Numbered Steps:**

1.  **Encode Inputs:** Apply positional encoding $\gamma$ to $\mathbf{x}$ and $\mathbf{d}$ [S1]. Concatenate $\gamma(\mathbf{x})$ with latent codes $\mathbf{z}_{sh}, \mathbf{z}_{ex}, \mathbf{z}_{te}, \mathbf{z}_{il}$, and gaze label $\mathbf{g}$ [S1].
2.  **Face Stream Processing:** Pass the encoded inputs through the face-only MLP $h_{\theta_{fw/o}}$ to predict volume density $\sigma$ and feature vector $\mathbf{f}$ for the face region (excluding eyes) [S1].
    $$ h_{\theta_{fw/o}} : (\gamma(\mathbf{x}), \mathbf{z}_{sh}, \mathbf{z}_{ex}, \mathbf{z}_{te}, \mathbf{z}_{il}, \mathbf{g}) \rightarrow (\sigma, \mathbf{f}) $$
3.  **Eye Stream Processing:** Pass the encoded inputs through the eye MLP $h_{\theta_e}$ to predict volume density $\sigma$ and feature vector $\mathbf{f}$ for the eye region [S1].
    $$ h_{\theta_e} : (\gamma(\mathbf{x}), \mathbf{z}_{sh}, \mathbf{z}_{ex}, \mathbf{z}_{te}, \mathbf{z}_{il}, \mathbf{g}) \rightarrow (\sigma, \mathbf{f}) $$
4.  **Volume Rendering:** Use volume rendering on the outputs of both MLPs to generate low-resolution volume feature maps $F_{fw/o}$ and $F_e$ with dimensions $\mathbb{R}^{64 \times 64 \times 258}$ [S1].
5.  **3D Rotation:** Reshape eye feature map $F_e \in \mathbb{R}^{64 \times 64 \times 258}$ to $F_e \in \mathbb{R}^{64 \times 64 \times 86 \times 3}$ [S1]. Calculate a 3D rotation matrix $R$ based on the target gaze direction $\mathbf{g}$ [S1]. Apply this rotation matrix to the eye feature map to rigidly rotate the eyeball features [S1]:
    $$ F_{e-rot} = R F_e $$
6.  **Feature Composition:** Map the rotated eye feature map $F_{e-rot}$ to the segmented eyes region and the face feature map $F_{fw/o}$ to the segmented face-only region [S1]. Merge them using element-wise maximum to get the whole face feature map $F_{wf}$ [S1]:
    $$ F_{wf} = \max(F_{fw/o}, F_{e-rot}) $$
7.  **Final Rendering:** Composite the mapped features and render the final 2D images using a neural rendering module with shared weights $\pi_\omega$: face-only image $I_{fw/o}$ from $F_{fw/o}$, eyes image $I_e$ from $F_{e-rot}$, and whole face image $I_{wf}$ from $F_{wf}$ [S1].

**Loss Functions:**
The overall loss is minimized during training:
$$ L_{\text{Overall}} = \lambda_R L_R + \lambda_P L_P + \lambda_F L_F + \lambda_D L_D $$
where $\lambda_R = \lambda_P = \lambda_F = \lambda_D = 1$ [S1].

*   **Reconstruction Loss ($L_R$):** Pixel-wise masked $L_1$ loss [S1].
    $$ L_{R_{\text{whole face}}}(I_{wf}, I_{gt}) = \frac{1}{|M_{wf}|} ||M_{wf}(I_{wf} - I_{gt})||_1 $$
    Total $L_R = L_{R_{\text{whole face}}} + L_{R_{\text{face only}}} + L_{R_{\text{eyes}}}$ [S1].
*   **Perceptual Loss ($L_P$):** $L_1$ distance between features of VGG16 layers $i$ [S1].
    $$ L_{P_{\text{whole face}}} = \sum_i \frac{1}{|\phi_i(I_{gt})|} ||\phi_i(I_{wf}) - \phi_i(I_{gt})||_1 $$
    Total $L_P = L_{P_{\text{whole face}}} + L_{P_{\text{face only}}} + L_{P_{\text{eyes}}}$ [S1].
*   **Functional Loss ($L_F$):** Angular error between estimated gaze directions $\psi_g$ of generated and ground truth images [S1].
    $$ L_{F_{\text{content}}}(I_{wf}, I_{gt}) = E_{\text{ang}}(\psi_g(I_{wf}), \psi_g(I_{gt})) $$
    $$ E_{\text{ang}}(v, \tilde{v}) = \arccos \frac{v \cdot \tilde{v}}{|v| |\tilde{v}|} $$
    $$ L_F = \lambda_{F_{\text{content}}} L_{F_{\text{content}}} $$
    where $\lambda_{F_{\text{content}}}$ starts at $1 \times 10^{-3}$ and increases by $1 \times 10^{-3}$ after each epoch [S1].
*   **Disentanglement Loss ($L_D$):** $L_2$ distance between learned latent codes $z^*$ and initial values $z^*_0$ from 3DMM parameters [S1].
    $$ L_D = \sum_{w^*} \frac{w^*}{|z^*_0|} ||z^* - z^*_0||_2^2 $$
    Weights: $w_{sh} = w_{te} = w_{il} = 1 \times 10^{-3}$ and $w_{ex} = 1.0$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class GazeNeRF:
    def __init__(self, latent_codes, gaze_label, face_parsing_masks):
        # Two-stream MLPs (standard feedforward networks) [G]
        self.mlp_face = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 259) # outputs sigma + f (258 dims)
        )
        self.mlp_eye = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 259)
        )
        
        # Neural rendering module with shared weights [G]
        self.render_module = nn.Sequential(
            nn.Conv2d(258, 128, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear'),
            nn.Conv2d(128, 3, 3, padding=1)
        )
        
        # Parameters
        self.latent_codes = latent_codes
        self.gaze_label = gaze_label
        self.masks = face_parsing_masks
        
        # Loss coefficients
        self.lambda_R = 1.0
        self.lambda_P = 1.0
        self.lambda_D = 1.0
        self.lambda_F_content = 1e-3
        
        # Gaze estimator for functional loss [G]
        self.gaze_estimator = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 2)
        )

    def forward(self, x, d):
        # 1. Encode Inputs
        gamma_x = positional_encoding(x)
        gamma_d = positional_encoding(d)
        
        input_features = torch.cat([
            gamma_x, gamma_d,
            self.latent_codes['sh'], self.latent_codes['ex'],
            self.latent_codes['te'], self.latent_codes['il'],
            self.gaze_label
        ], dim=-1)

        # 2. Face Stream Processing
        sigma_face, f_face = self.mlp_face(input_features).chunk(2, dim=-1)
        
        # 3. Eye Stream Processing
        sigma_eye, f_eye = self.mlp_eye(input_features).chunk(2, dim=-1)

        # 4. Volume Rendering
        # Standard differentiable volume compositing [G]
        # F = sum_k T_k * alpha_k * f_k
        F_fw_o = volume_render(sigma_face, f_face) # Shape: (B, 64, 64, 258)
        F_e = volume_render(sigma_eye, f_eye)     # Shape: (B, 64, 64, 258)

        # 5. 3D Rotation
        F_e_reshaped = F_e.view(F_e.shape[0], F_e.shape[1], F_e.shape[2], 86, 3)
        R = compute_rotation_matrix(self.gaze_label)
        # Apply rotation: F_e-rot = R * F_e over the last dimension
        F_e_rot = torch.matmul(F_e_reshaped, R.T)
        F_e_rot = F_e_rot.view(F_e.shape)

        # 6. Feature Composition
        # Merge using element-wise maximum
        F_wf = torch.max(F_fw_o, F_e_rot)

        # 7. Final Rendering
        I_fw_o = self.render_module(F_fw_o)
        I_e = self.render_module(F_e_rot)
        I_wf = self.render_module(F_wf)

        return {'I_wf': I_wf, 'I_fw_o': I_fw_o, 'I_e': I_e}

    def compute_loss(self, I_wf, I_fw_o, I_e, I_gt):
        # Reconstruction Loss
        L_R_wf = masked_l1_loss(I_wf, I_gt, self.masks['wf'])
        L_R_f = masked_l1_loss(I_fw_o, I_gt, self.masks['f'])
        L_R_e = masked_l1_loss(I_e, I_gt, self.masks['e'])
        L_R = L_R_wf + L_R_f + L_R_e

        # Perceptual Loss
        L_P_wf = perceptual_loss(I_wf, I_gt)
        L_P_f = perceptual_loss(I_fw_o, I_gt)
        L_P_e = perceptual_loss(I_e, I_gt)
        L_P = L_P_wf + L_P_f + L_P_e

        # Functional Loss
        gaze_pred_wf = self.gaze_estimator(I_wf)
        gaze_pred_gt = self.gaze_estimator(I_gt)
        L_F_content = angular_error(gaze_pred_wf, gaze_pred_gt)
        L_F = self.lambda_F_content * L_F_content

        # Disentanglement Loss
        L_D = 0.0
        for key, weight in [('sh', 1e-3), ('te', 1e-3), ('il', 1e-3), ('ex', 1.0)]:
            z_star = self.latent_codes[key]
            z_star_0 = torch.nn.Parameter(torch.zeros_like(z_star), requires_grad=False) # Initialized from 3DMM [S1]
            L_D += weight * l2_loss(z_star, z_star_0)

        # Overall Loss
        L_overall = self.lambda_R * L_R + self.lambda_P * L_P + L_F + self.lambda_D * L_D
        return L_overall

def positional_encoding(x, min_deg=0, max_deg=10, power=2):
    """Standard NeRF positional encoding [G]."""
    scales = torch.tensor([2**i for i in range(min_deg, max_deg+1)])
    xb = torch.reshape((x * scales).permute(0, 2, 3, 1), (x.shape[0], x.shape[1], x.shape[2], -1))
    freq_b = torch.cat([torch.sin(xb), torch.cos(xb)], dim=-1)
    return torch.cat([x, freq_b], dim=-1)

def volume_render(sigma, f, num_samples=64):
    """Standard differentiable volume rendering [G]."""
    # Simplified discrete volume rendering for feature maps
    alpha = 1.0 - torch.exp(-sigma)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=-3)
    weights = alpha * T[..., :-1, :]
    rendered = torch.sum(weights * f, dim=-3)
    return rendered

def compute_rotation_matrix(gaze_label):
    pitch, yaw = gaze_label
    cos_p, sin_p = torch.cos(pitch), torch.sin(pitch)
    cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)
    R_x = torch.tensor([[1, 0, 0], [0, cos_p, -sin_p], [0, sin_p, cos_p]])
    R_y = torch.tensor([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]])
    return torch.matmul(R_y, R_x)

def masked_l1_loss(pred, target, mask):
    masked_diff = mask * (pred - target)
    return torch.mean(torch.abs(masked_diff)) / torch.mean(mask)

def perceptual_loss(pred, target):
    """VGG16 feature distance [G]."""
    vgg = vgg_extractor()
    vgg.eval()
    pred_features = vgg(pred)
    target_features = vgg(target)
    loss = 0.0
    for pf, tf in zip(pred_features, target_features):
        loss += torch.mean(torch.abs(pf - tf)) / torch.mean(torch.abs(tf))
    return loss

def vgg_extractor():
    """Standard VGG16 feature extractor [G]."""
    import torchvision.models as models
    vgg = models.vgg16(pretrained=True).features
    return vgg

def angular_error(v1, v2):
    dot_product = torch.sum(v1 * v2, dim=-1)
    norm1 = torch.norm(v1, dim=-1)
    norm2 = torch.norm(v2, dim=-1)
    cos_angle = dot_product / (norm1 * norm2 + 1e-8)
    cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
    return torch.acos(cos_angle)

def l2_loss(v1, v2):
    return torch.mean((v1 - v2) ** 2)
```

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Evaluated on the ETH-XGaze dataset [S1]. GazeNeRF achieves similar results to HeadNeRF in terms of image quality error metrics SSIM, PSNR, and LPIPS [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Explicit 3D awareness of eyeball rotation; disentangled feature streams allow independent control of face deformation and eye rotation; high gaze redirection accuracy; identity preservation [S1].
*   **Limitations:** Requires face parsing masks for segmentation; relies on 3DMM for latent code initialization; functional loss coefficient requires manual scheduling [S1].
*   **When to use:** When 3D-consistent gaze redirection is required with high accuracy and identity preservation [S1].
*   **When not:** When high-fidelity relighting quality is the primary goal (use EyeNeRF); when computational resources are extremely limited and 2D methods are sufficient (use STED/FAZE) [S1].

## Background
GazeNeRF was proposed in 2022/2023 by the authors of "GazeNeRF: 3D-Aware Gaze Redirection with Neural Radiance Fields" [S1]. It builds on the intuition that the face region and eyeballs are separate 3D structures that move in a coordinated yet independent fashion [S1]. It differs from 2D methods (e.g., STED, FAZE) by explicitly modeling the 3D nature of eyeball rotation and face deformation via separate volumetric streams, whereas 2D methods apply weak rotation priors to mixed 2D latent features [S1]. GazeNeRF uses explicit 3D rotation on separated eye features, whereas STED uses 2D rotation on full-face features lacking 3D awareness [S1]. GazeNeRF separates eyes and face into two streams, whereas HeadNeRF uses a single MLP conditioned on gaze labels [S1].

## Sources
[S1] GazeNeRF: 3D-Aware Gaze Redirection with Neural Radiance Fields, https://doi.org/10.1109/CVPR52729.2023.00933, fetched 2026-10-29
