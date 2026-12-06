# Generative and GAN-Based Methods

Also called: Generative Radiance Fields, 3D GANs, GAN-based NeRFs

## Overview
Generative and GAN-Based Methods synthesize novel 3D objects or scenes by training a Neural Radiance Field (NeRF) to be consistent with a pretrained 2D Generative Adversarial Network (GAN) or by directly optimizing a generative radiance field against a discriminator [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). Unlike standard NeRFs that reconstruct a specific static scene from input images, these methods generate new instances from a learned category distribution [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md). They are distinguished from sibling methods by their reliance on adversarial training objectives and latent code optimization to enforce 3D consistency and high-frequency detail, rather than solely relying on photometric reconstruction losses [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md).

## Shared principles
The family shares the core mechanism of integrating a generative prior into the volume rendering pipeline [G]. This is achieved through one of two primary architectural strategies:
1. **Lifting 2D GANs:** A pretrained 2D GAN (e.g., StyleGAN2) is used to generate 2D images, which are then lifted into a 3D NeRF representation via joint optimization of NeRF parameters and latent codes [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md). The NeRF acts as a differentiable renderer that enforces multi-view consistency on the GAN-generated samples [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md).
2. **Generative Occupancy Fields:** The radiance field is redefined to predict occupancy probability ($\alpha$) directly rather than volume density ($\sigma$), allowing for surface-based rendering and root-finding to locate surfaces explicitly [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). This approach mitigates the shape-color ambiguity and gradient sparsity issues common in standard generative radiance fields [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md).

Both approaches utilize a discriminator $D$ to distinguish between real and generated images, optimizing the generator (the NeRF or its latent codes) to fool the discriminator [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). The rendering process typically involves sampling points along rays and integrating color and opacity/alpha values [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md).

## Subtopics

### [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md)
Generative Occupancy Fields (GOF) is a 3D-aware image synthesis method that learns compact object surfaces by transitioning from cumulative volumetric rendering to surface-point rendering [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). It solves the shape-color ambiguity and diffused surface artifacts inherent in standard generative radiance fields (like pi-GAN) by reinterpreting alpha values as occupancy probabilities and using root-finding to locate the surface [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). Unlike siblings that predict volume density, GOF predicts alpha directly, enabling a gradual shrinking of the sampling region during training to enforce surface compactness without the gradient sparsity issues of direct occupancy networks [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md).

### [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md)
This method distills 3D knowledge from a pretrained 2D Generative Adversarial Network (specifically StyleGAN2) into a shared conditional Neural Radiance Field (NeRF) by jointly optimizing the NeRF parameters and latent codes for all objects simultaneously [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md). It solves the problem of generating high-quality, novel-view 3D training data for downstream tasks (e.g., 3D object detection) by lifting 2D GAN-generated images into a consistent 3D representation, enabling the synthesis of arbitrary poses and shapes within a category [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md). Unlike naive isolated NeRF reconstruction which ignores inductive biases and suffers from noisy GAN sampling, this approach leverages Global Optimization (GLO) to learn shared shape and appearance priors [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md).

#### Lift3D
**Definition:** An inverted 2D-to-3D generation framework that synthesizes 3D training data by lifting a pretrained 2D GAN to a 3D generative radiance field, achieving high-resolution synthesis and accurate 3D annotations [S1].
**Steps:**
1. Use a well-disentangled 2D GAN (StyleGAN2) to generate multi-view images with corresponding pseudo pose annotations [S1].
2. Lift the generated multi-view images to a 3D representation using NeRF reconstruction [S1].
3. Distill from the pretrained 2D GAN to achieve high-quality synthesis comparable to SOTA 2D generative models [S1].
4. Decouple 3D generation from generative image synthesis to generate images tightly aligned with sampling labels [S1].
5. Synthesize images in any resolution by accumulating single-ray evaluation, avoiding 2D upsamplers [S1].
**Parameters:**
* Latent code $z$: Sampled from a Gaussian distribution $Z \sim N(0, I)$ with dimension $\mathbb{R}^{512}$ [S1].
**Comparison:**
Unlike previous 3D GANs that rely on a 2D upsampler and suffer from trade-offs between high-resolution synthesis and 3D consistency, Lift3D inverts the pipeline to 2D-to-3D, allowing arbitrary rendering resolution and object pose sampling [S1].

## Background
The concept of combining GANs with neural radiance fields emerged as a solution to the limited diversity and resolution of standard NeRF reconstructions [G]. Early works like pi-GAN demonstrated that NeRFs could be trained as generative models [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). However, issues such as shape-color ambiguity and inefficient surface representation led to the development of Generative Occupancy Fields (GOF) [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). Concurrently, the "Lifting" approach, exemplified by Lift3D, sought to leverage the superior 2D synthesis capabilities of StyleGAN2 by distilling its knowledge into a 3D NeRF, thereby generating high-quality, pose-controlled 3D data for tasks like autonomous driving simulation [S1]. These methods are primarily used in 3D object detection data augmentation, novel view synthesis, and 3D-aware image generation [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md).

## Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
import math

def render_gof(ray_o, ray_d, latent_z, generator, training_step, N=12, M=12, ms=3, tau=0.5, t_near=0.0, t_far=1.0, delta_init=0.5, gamma=0.01, delta_min=0.01):
    """
    Renders an image for a given ray and latent code using GOF.
    """
    # 1. Surface Location via Root-Finding
    t_bins = torch.linspace(t_near, t_far, M + 1)
    x_bins = ray_o.unsqueeze(0) + t_bins.unsqueeze(1) * ray_d.unsqueeze(0)
    
    with torch.no_grad():
        alpha_bins = generator.get_occupancy(x_bins, latent_z)
        
    is_free = alpha_bins < tau
    is_occ = alpha_bins >= tau
    is_occ_shifted = F.pad(is_occ[:, :-1], (1, 0), value=False)
    crossing_mask = is_free & is_occ_shifted
    k_S = torch.argmax(crossing_mask.float(), dim=1)
    
    t_left = t_bins[k_S]
    t_right = t_bins[k_S + 1]
    alpha_left = alpha_bins[:, k_S]
    alpha_right = alpha_bins[:, k_S + 1]
    
    for _ in range(ms):
        denom = alpha_right - alpha_left
        denom = torch.where(denom.abs() > 1e-6, denom, torch.ones_like(denom))
        t_new = t_right - alpha_right * (t_right - t_left) / denom
        t_new = torch.clamp(t_new, t_left, t_right)
        
        x_new = ray_o.unsqueeze(0) + t_new.unsqueeze(1) * ray_d.unsqueeze(0)
        alpha_new = generator.get_occupancy(x_new, latent_z)
        
        mask = alpha_new < tau
        t_left = torch.where(mask, t_new, t_left)
        t_right = torch.where(mask, t_right, t_new)
        alpha_left = torch.where(mask, alpha_new, alpha_left)
        alpha_right = torch.where(mask, alpha_right, alpha_new)
        
    t_s = (t_left + t_right) / 2.0
    x_s = ray_o.unsqueeze(0) + t_s.unsqueeze(1) * ray_d.unsqueeze(0)
    
    # 2. Shrinking Sampling Region
    delta_n = max(delta_init * math.exp(-gamma * training_step), delta_min)
    t_render_points = torch.rand(N) * (2 * delta_n) + (t_s - delta_n)
    t_render_points = torch.clamp(t_render_points, t_near, t_far)
    x_render = ray_o.unsqueeze(0) + t_render_points.unsqueeze(1) * ray_d.unsqueeze(0)
    
    # 3. Rendering
    alpha_render = generator.get_occupancy(x_render, latent_z)
    color_render = generator.get_color(x_render, ray_d, latent_z)
    
    one_minus_alpha = 1.0 - alpha_render
    cumprod_alpha = torch.cumprod(one_minus_alpha, dim=1)
    T = F.pad(cumprod_alpha[:, :-1], (1, 0), value=1.0)
    
    weights = alpha_render * T
    rendered_color = torch.sum(weights.unsqueeze(2) * color_render, dim=1)
    
    return rendered_color.squeeze(0), alpha_render, x_s, T, weights

def compute_gof_loss(rendered_img, real_img, generator, discriminator, alpha_render, x_s, training_step, lambda_normal=0.1, lambda_opacity=0.1):
    """
    Computes the total GOF loss.
    """
    # GAN Loss (Non-saturating with gradient penalty)
    D_gen = discriminator(rendered_img)
    D_real = discriminator(real_img)
    L_gen = -torch.mean(torch.log(1 + torch.exp(-D_gen)))
    L_disc = -torch.mean(torch.log(1 + torch.exp(D_real)))
    
    alpha_rand = torch.rand_like(real_img)
    x_hat = alpha_rand * real_img + (1 - alpha_rand) * rendered_img
    x_hat.requires_grad_(True)
    D_hat = discriminator(x_hat)
    grad = torch.autograd.grad(D_hat, x_hat, grad_outputs=torch.ones_like(D_hat), create_graph=True)[0]
    grad_norm = grad.norm(2, dim=1)
    gp = torch.mean((grad_norm - 1)**2)
    
    L_origin = L_gen + L_disc + gp
    
    # Opacity Regularization
    L_opacity = torch.mean(torch.log(alpha_render) + torch.log(1 - alpha_render))
    
    # Normal Regularization
    # Compute normals via finite differences or Jacobian of occupancy field at x_s
    # L_normal = compute_normal_loss(generator, x_s, latent_z)
    L_normal = torch.tensor(0.0) # Placeholder for normal computation
    
    total_loss = L_origin + lambda_normal * L_normal + lambda_opacity * L_opacity
    return total_loss

class TriPlaneNeRF(torch.nn.Module):
    """
    NeRF representation using Tri-Plane feature encoding.
    """
    def __init__(self, latent_dim, feature_dim):
        super().__init__()
        self.feature_encoder = torch.nn.Conv2d(latent_dim, feature_dim, kernel_size=3, padding=1)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(feature_dim * 3, feature_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(feature_dim, 4)
        )

    def forward(self, x, z):
        """
        x: (B, 3) 3D points
        z: (B, latent_dim) latent codes
        """
        # Project x onto three planes (XY, YZ, XZ)
        # Reshape x to query coordinates for grid_sample
        x_xy = x[:, [0, 1]]
        x_yz = x[:, [1, 2]]
        x_xz = x[:, [0, 2]]
        
        # Generate feature planes conditioned on z
        # In practice, z is projected to a 2D feature map via a small CNN
        feat_xy = self.feature_encoder(z.unsqueeze(-1).unsqueeze(-1))
        feat_yz = self.feature_encoder(z.unsqueeze(-1).unsqueeze(-1))
        feat_xz = self.feature_encoder(z.unsqueeze(-1).unsqueeze(-1))
        
        # Bilinear interpolation
        feat_xy_interp = F.grid_sample(feat_xy, x_xy.unsqueeze(1).unsqueeze(1), align_corners=True).squeeze()
        feat_yz_interp = F.grid_sample(feat_yz, x_yz.unsqueeze(1).unsqueeze(1), align_corners=True).squeeze()
        feat_xz_interp = F.grid_sample(feat_xz, x_xz.unsqueeze(1).unsqueeze(1), align_corners=True).squeeze()
        
        # Sum features and pass to MLP
        combined = feat_xy_interp + feat_yz_interp + feat_xz_interp
        out = self.mlp(combined)
        return out

def optimize_neRF_and_latents(images, poses, masks, neRF, style_gan, lambda_iou=1.0, lambda_perc=1.0, num_iters=10000):
    """
    Joint Optimization (GLO) of NeRF and latent codes.
    """
    Z = [torch.randn(1, 512) for _ in range(len(images))]
    optimizer_z = torch.optim.Adam(Z, lr=0.01)
    optimizer_neRF = torch.optim.Adam(neRF.parameters(), lr=0.001)
    
    for i in range(num_iters):
        optimizer_z.zero_grad()
        optimizer_neRF.zero_grad()
        
        total_loss = 0
        for j, (img, pose, mask_gt) in enumerate(zip(images, poses, masks)):
            z_j = Z[j]
            rendered_img = neRF.render(z_j, pose)
            T_tf = neRF.get_transmittance_at_far(z_j, pose)
            mask_pred = (T_tf >= 0.5).float()
            
            loss_rgb = torch.mean(torch.abs(img - rendered_img))
            loss_perc = torch.mean(torch.abs(vgg(img) - vgg(rendered_img)))
            
            intersection = torch.sum(mask_pred * mask_gt)
            union = torch.sum(mask_pred + mask_gt)
            iou = intersection / (union + 1e-6)
            loss_iou = 1 - iou
            
            loss = loss_rgb + lambda_iou * loss_iou + lambda_perc * loss_perc
            total_loss += loss
            
        total_loss.backward()
        optimizer_z.step()
        optimizer_neRF.step()
```

## Sources
[S1] Lift3D: Synthesize 3D Training Data by Lifting 2D GAN to 3D Generative Radiance Field, https://doi.org/10.1109/cvpr52729.2023.00040, fetched 2026-10-29
