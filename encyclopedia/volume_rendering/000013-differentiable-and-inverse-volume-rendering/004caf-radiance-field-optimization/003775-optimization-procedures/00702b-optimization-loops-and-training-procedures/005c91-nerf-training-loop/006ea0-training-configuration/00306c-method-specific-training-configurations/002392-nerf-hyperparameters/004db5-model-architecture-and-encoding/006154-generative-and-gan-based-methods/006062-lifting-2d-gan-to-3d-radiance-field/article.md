# Lifting 2D GAN to 3D Radiance Field
Also called: GAN-to-NeRF Lifting, Lift3D

## Overview
This method distills 3D knowledge from a pretrained 2D Generative Adversarial Network (specifically StyleGAN2) into a shared conditional Neural Radiance Field (NeRF) by jointly optimizing the NeRF parameters and latent codes for all objects simultaneously [S1]. It solves the problem of generating high-quality, novel-view 3D training data for downstream tasks (e.g., 3D object detection) by lifting 2D GAN-generated images into a consistent 3D representation, enabling the synthesis of arbitrary poses and shapes within a category [S1]. Unlike naive isolated NeRF reconstruction which ignores inductive biases and suffers from noisy GAN sampling, this approach leverages Global Optimization (GLO) to learn shared shape and appearance priors [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A pretrained 2D GAN (StyleGAN2 trained on LSUN Car) [S1]; a set of 3D models (e.g., ShapeNet cars) for initial latent-label pair extraction [S1]; ground truth masks $M^*$ for real data (from PointRend) [S1]; camera calibration parameters for drivable area estimation [S1].
*   **Outputs:** A shared conditional NeRF $\Phi_\theta$; a set of optimized latent codes $\hat{Z}$ for each object; synthetic multi-view images $\tilde{C}$ with associated pose labels $P$ and binary masks $\hat{M}$ [S1].

**Data Structures:**
1.  **Latent Code $z$ (StyleGAN2):** Mapped to intermediate latent space $w^* = (w_1^*, \dots, w_{16}^*)$ via 16 affine transformations [S1].
    *   **Pose Latents ($w_p$):** First 8 layers of $w^*$ [S1].
    *   **Shape/Appearance Latents:** Remaining 8 layers of $w^*$ [S1].
2.  **NeRF Representation $\Phi_\theta$:** Tri-plane representation [S1].
    *   **Feature Planes:** Three 2D axis-aligned orthogonal feature planes, each of size $H \times W \times C_{feat}$ (dimensions not specified in sources) [S1].
    *   **MLP:** Single-layer SIREN-based MLP conditioned on $z$ [S1].
3.  **Pose Label $P$:** Defined by azimuth $\theta \in [0, 360^\circ]$ and elevation $\phi \in [0, 20^\circ]$ on a unit sphere looking at the origin [S1].
4.  **Binary Mask $\hat{M}$:** Same spatial dimensions as the rendered image [S1].

**Numbered Steps:**

1.  **Disentangle StyleGAN2:** Map the input latent code $z$ to $w^*$ [S1]. Assign the first 8 layers as pose latents $w_p$ and the remaining 8 layers as shape/appearance latents [S1].
2.  **Obtain Initial Latent-Label Pairs:**
    a. Randomly select a 3D model (e.g., from ShapeNet) [S1].
    b. Render the model under 200 different viewpoints $P$ [S1].
    c. Use optimization-based GAN inversion to find template latents corresponding to these renders [S1].
    d. Associate the first 8 layers of these template latents with the pose information $P$ [S1].
3.  **Generate 2D Training Data:**
    a. Sample pose latents $w_p$ from the set obtained in Step 2 [S1].
    b. Sample shape/appearance latents randomly from a Gaussian distribution $\mathcal{Z}$ [S1].
    c. Combine to form $w^*$ and generate 2D images $I$ [S1].
    d. Filter generated objects: Use a pretrained HRNet to extract drivable areas in the 2D image plane, convert to Bird's-Eye-View (BEV) via Inverse Perspective Mapping (IPM), and filter out objects outside drivable areas [S1].
4.  **Joint Optimization (GLO):** Optimize the shared NeRF parameters $\theta$ and latent codes $z$ for all objects simultaneously to minimize the total loss $\mathcal{L}$ [S1]. The objective is:
    $$ \hat{Z}, \hat{\theta} = \arg \min_{z, \theta} \mathcal{L}(I, \Phi_\theta(z, P)) $$
    where $\hat{Z}$ is the concatenation of all latent codes [S1].
5.  **Volumetric Rendering:** For a camera ray $r(t) = o + td$ with bounds $t_n$ and $t_f$:
    a. Compute transmittance:
        $$ T(t) = \exp\left(-\int_{t_n}^{t} \sigma(r(s)) ds\right) $$
    b. Compute expected color:
        $$ \tilde{C}(r) = \int_{t_n}^{t_f} T(t) \sigma(r(t)) c(r(t), d) dt $$
    where $\sigma(\cdot)$ and $c(\cdot, \cdot)$ are the density and color outputs of the shared conditional NeRF $\Phi_\theta$ conditioned on latent code $z$ [S1].
6.  **Mask Prediction:** Predict binary mask $\hat{M}$ based on accumulated transmittance at the furthest bound $t_f$:
    $$ \hat{M} = \begin{cases} 1 & \text{if } T(t_f) \geq 0.5 \\ 0 & \text{if } T(t_f) < 0.5 \end{cases} $$
    [S1]
7.  **Shadow Generation:** Cast a pre-computed shadow map at the bottom of each object [S1].
8.  **Composition:** Alpha blend foreground and background:
    $$ I_{out} = I_1 \times M + I_2 \times (1 - M) $$
    where $I_1$ is background, $I_2$ is foreground, and $M$ is the smoothed mask (Gaussian filter applied to $\hat{M}$) [S1].

**Formulas:**

*   **Total Loss:**
    $$ \mathcal{L} = \sum_{i=1}^{N} (\mathcal{L}_{RGB} + \lambda_{IoU}\mathcal{L}_{IoU} + \lambda_{perc}\mathcal{L}_{perc}) $$
    where $\lambda_{IoU}$ and $\lambda_{perc}$ are loss weights [S1].

*   **Photometric Loss (L1):**
    $$ \mathcal{L}_{RGB} = \frac{1}{CHW} |I_i - \Phi_\theta(z_i, P_i)| $$
    where $I_i$ is the input image, $\Phi_\theta(z_i, P_i)$ is the rendered image, and $C, H, W$ are channels, height, and width [S1].

*   **Perceptual Loss:**
    $$ \mathcal{L}_{perc} = \frac{1}{CHW} |VGG(I_i) - VGG(\hat{I}_i)| $$
    where VGG is a 16-layer network pretrained on ImageNet [S1].

*   **IoU Loss:**
    $$ \mathcal{L}_{IoU} = 1 - \frac{\hat{M} \cap M^*}{\hat{M} \cup M^*} $$
    where $\hat{M}$ is the predicted mask and $M^*$ is the ground truth mask [S1].

**Parameters:**
*   **Pose Sampling Range:** Azimuth $0-360^\circ$, Elevation $0-20^\circ$ [S1].
*   **Mask Threshold:** $0.5$ for binary mask prediction [S1].
*   **Confidence Filter:** Inference filters images with confidence lower than $0.5$ [S1].
*   **Latent Layers:** 8 pose layers, 8 shape/appearance layers [S1].
*   **Loss Weights:** $\lambda_{IoU}$ and $\lambda_{perc}$ values are not given in the sources.

**Edge Cases and Pitfalls:**
*   **Noisy GAN Sampling:** Generated images may be corrupted or have imperfect pose labels, hindering isolated reconstruction [S1].
*   **Inductive Bias:** Naive methods neglect category-specific priors [S1].
*   **Drivable Area:** Objects may be generated in invalid locations (e.g., inside buildings); filtered via HRNet/IPM [S1].
*   **Precision:** Continuous integrals in rendering are approximated via discrete sampling; insufficient steps cause banding artifacts [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TriPlaneNeRF(nn.Module):
    def __init__(self, feat_dim=16, hidden_dim=64):
        super().__init__()
        self.planes = nn.Parameter(torch.randn(3, feat_dim, 64, 64))
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim * 3 + 8, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4)
        )

    def forward(self, x, z):
        x_xy = x[:, :2].unsqueeze(1)
        x_xz = x[:, [0, 2]].unsqueeze(1)
        x_yz = x[:, 1:].unsqueeze(1)
        feat_x = F.grid_sample(self.planes[0].unsqueeze(0), x_xy, align_corners=False).squeeze(1).squeeze(1)
        feat_y = F.grid_sample(self.planes[1].unsqueeze(0), x_xz, align_corners=False).squeeze(1).squeeze(1)
        feat_z = F.grid_sample(self.planes[2].unsqueeze(0), x_yz, align_corners=False).squeeze(1).squeeze(1)
        combined = torch.cat([feat_x, feat_y, feat_z, z], dim=-1)
        out = self.mlp(combined)
        sigma = torch.relu(out[:, :1])
        color = torch.sigmoid(out[:, 1:])
        return sigma, color

def volumetric_render(ray_o, ray_d, nerf, z, t_n, t_f, num_samples):
    t_vals = torch.linspace(t_n, t_f, num_samples).to(ray_o.device)
    xyz = ray_o.unsqueeze(1) + ray_d.unsqueeze(1) * t_vals.unsqueeze(0)
    sigma, color = nerf(xyz.reshape(-1, 3), z.unsqueeze(1).expand(-1, num_samples, -1).reshape(-1, 8))
    sigma = sigma.reshape(z.shape[0], num_samples, 1)
    color = color.reshape(z.shape[0], num_samples, 3)
    deltas = t_vals[1:] - t_vals[:-1]
    alpha = 1.0 - torch.exp(-deltas * sigma.squeeze(-1))
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha[:, :-1]], dim=1), dim=1)
    weights = alpha * T
    color_out = torch.sum(weights.unsqueeze(-1) * color, dim=1)
    mask = (T[:, -1] >= 0.5).float()
    return color_out, mask

def compute_loss(rendered_img, gt_img, rendered_mask, gt_mask, vgg_net):
    l_rgb = torch.mean(torch.abs(rendered_img - gt_img))
    l_perc = torch.mean(torch.abs(vgg_net(rendered_img) - vgg_net(gt_img)))
    intersection = torch.sum(rendered_mask * gt_mask)
    union = torch.sum(rendered_mask + gt_mask)
    l_iou = 1.0 - (intersection / (union + 1e-6))
    return l_rgb + 1.0 * l_iou + 1.0 * l_perc

def train_lifting(stylegan2, hrnet, ipm_params, shape_net_models, num_views=200, num_objects=1000):
    viewpoints = torch.rand(num_views, 2) * torch.tensor([[360.0, 20.0]])
    pose_latents = []
    for vp in viewpoints:
        rendered_img = render_3d_model(shape_net_models[0], vp)
        w_star = gan_inversion(stylegan2, rendered_img)
        pose_latents.append(w_star[:8])
    pose_latents = torch.stack(pose_latents)
    nerf = TriPlaneNeRF()
    z_codes = torch.randn(num_objects, 8)
    optimizer = torch.optim.Adam(list(nerf.parameters()) + [{'params': z_codes}], lr=1e-3)
    vgg_net = get_vgg16()
    for epoch in range(100):
        total_loss = 0
        for obj_idx in range(num_objects):
            w_p = pose_latents[torch.randint(0, num_views, (1,))].squeeze()
            w_shape = z_codes[obj_idx]
            w_star = torch.cat([w_p, w_shape])
            img = stylegan2.synthesis(w_star)
            pose = viewpoints[torch.randint(0, num_views, (1,))].squeeze()
            drivable_mask = hrnet.predict(img)
            bev_mask = inverse_perspective_mapping(drivable_mask, ipm_params)
            if not is_in_drivable_area(img, bev_mask):
                continue
            gt_mask = get_gt_mask(img)
            ray_o, ray_d = get_camera_rays(pose)
            rendered_img, rendered_mask = volumetric_render(ray_o, ray_d, nerf, w_shape, 0.0, 10.0, 128)
            loss = compute_loss(rendered_img, img, rendered_mask, gt_mask, vgg_net)
            loss.backward()
            total_loss += loss.item()
            optimizer.step()
            optimizer.zero_grad()
        print(f"Epoch {epoch}, Loss: {total_loss}")

def render_3d_model(model, viewpoint):
    return torch.randn(3, 256, 256)

def gan_inversion(stylegan2, img):
    return torch.randn(512)

def inverse_perspective_mapping(mask, params):
    return mask

def is_in_drivable_area(img, bev_mask):
    return torch.rand(1) > 0.1

def get_gt_mask(img):
    return torch.ones_like(img[:, :1, :, :])

def get_camera_rays(pose):
    return torch.randn(1, 3), torch.randn(1, 3)

def get_vgg16():
    return nn.Sequential(nn.Conv2d(3, 64, 3), nn.ReLU())
```

## Operating characteristics
*   **Time Complexity:** The joint optimization (GLO) requires iterating over all objects and latent codes simultaneously, which is computationally intensive compared to isolated NeRF reconstruction [S1].
*   **Memory Complexity:** Requires storing the shared NeRF parameters and a latent code for each object in the asset bank (e.g., 1000 objects) [S1].
*   **Measured Performance:** The method creates a large object bank of 1000 different vehicles, each with 200 multi-view images [S1]. It improves 3D object detection performance on KITTI and nuScenes datasets [S1].
*   **Strengths:** Generates high-quality, diverse 3D data with arbitrary poses; learns shared priors; avoids noisy isolated reconstructions [S1].
*   **Limitations:** Relies on the quality of the pretrained 2D GAN; requires careful filtering of drivable areas; computationally expensive joint optimization [S1].
*   **When to use:** When training data for 3D tasks is scarce and high-quality synthetic data with novel views is needed [S1].
*   **When not to use:** When real-time inference is critical and the overhead of joint optimization is prohibitive; when the target domain is significantly different from the 2D GAN's training distribution [G].

## Background
The method was introduced in "Lift3D: Synthesize 3D Training Data by Lifting 2D GAN to 3D Generative Radiance Field" [S1]. It builds on the observation that early layers of StyleGAN2 control camera viewpoint while later layers control shape and appearance [S1]. It addresses the limitations of direct 3D GAN application by distilling 3D knowledge from 2D GANs [S1].

## Sources
[S1] Lift3D: Synthesize 3D Training Data by Lifting 2D GAN to 3D Generative Radiance Field, https://doi.org/10.1109/cvpr52729.2023.00040, fetched 2026-10-29
