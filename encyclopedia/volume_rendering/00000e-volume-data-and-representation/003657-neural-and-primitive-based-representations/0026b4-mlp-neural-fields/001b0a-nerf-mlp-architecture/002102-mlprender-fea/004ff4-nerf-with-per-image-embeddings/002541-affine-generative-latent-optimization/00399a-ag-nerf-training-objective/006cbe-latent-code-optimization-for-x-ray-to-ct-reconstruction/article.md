# Latent Code Optimization for X-ray to CT Reconstruction

Also called: DeepScan3D Reconstruction, Latent Code Optimization for Single-View X-ray to 3D Reconstruction, Optimization-based NeRF Reconstruction, Single-X-ray-to-3D-CT-Reconstruction, z-code Optimization

## Overview
This method reconstructs a 3D Computed Tomography (CT) volume from a single 2D X-ray projection by optimizing the latent code $z$ of a pre-trained conditional Neural Radiance Field (NeRF) generator, rather than optimizing the network weights [S1, unofficial]. It solves the ill-posed inverse problem of single-view tomography by leveraging a learned generative prior to constrain the solution space [S1, unofficial]. Unlike standard NeRF training which optimizes network weights, this approach keeps the generator weights fixed and treats the latent vector as the trainable parameter, enabling reconstruction from a single view without retraining the network [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A single 2D X-ray projection image $I_{\text{target}}$ of shape $(H, W)$, and a pre-trained conditional NeRF generator $G$ with fixed weights [S1, unofficial].
- **Output:** A reconstructed 3D volume represented by the optimized latent code $z$ and the corresponding rendered projections [S1, unofficial].

**Data Structures:**
- **Latent Code $z$:** A tensor of shape $(N_{\text{samples}}, z_{\text{dim}})$ initially, where $N_{\text{samples}}$ is the number of candidate reconstructions and $z_{\text{dim}}$ is the dimension of the latent space defined in the configuration. During rendering, this is expanded to $(N_{\text{samples}} \times N_{\text{poses}}, z_{\text{dim}})$ [S1, unofficial].
- **Rays Tensor:** A tensor of shape $(2, B \times H \times W, 3)$ after permutation and flattening, representing the origin and direction for each pixel in the batch [S1, unofficial].
- **Camera Poses:** A set of $N_{\text{poses}}$ camera poses generated based on angular ranges. Each pose is a $3 \times 4$ matrix [S1, unofficial].

**Parameters:**
- **Learning Rate:** 0.0005 for the latent code optimizer [S1, unofficial].
- **Optimizer:** RMSprop with $\alpha=0.99$ and $\epsilon=10^{-8}$ [S1, unofficial]. (Note: The source notes also mention Adam with $\beta_1=0.0, \beta_2=0.999$; the parameter list specifies RMSprop [S1, unofficial].)
- **Maximum Iterations:** 5000 [S1, unofficial].
- **PSNR Stopping Threshold:** 25. Optimization breaks if the Peak Signal-to-Noise Ratio (PSNR) exceeds this value [S1, unofficial].
- **Image Resolution:** 64x64 pixels (default, configurable via `--img_size`) [S1, unofficial].
- **Loss Weights:** Perceptual loss weight $\lambda_{\text{perc}} = 0.3$, MSE loss weight $\lambda_{\text{mse}} = 0.1$ [S1, unofficial].
- **Save Frequency:** Every 50 iterations [S1, unofficial].

**Steps:**
1. **Initialization:** Load the generator model from a checkpoint and set it to evaluation mode (`eval()`) to disable dropout and batch normalization updates [S1, unofficial]. Create a copy of the generator weights for testing to preserve the original trained model [S1, unofficial].
2. **Latent Sampling:** Sample initial latent codes $z$ from the learned latent distribution $z_{\text{dist}}$ with dimension $z_{\text{dim}}$. The shape is $(N_{\text{samples}}, z_{\text{dim}})$ [S1, unofficial]. If a real X-ray image is provided, it can be encoded into a latent code using a noisy image transformation function; otherwise, codes are sampled from the distribution [S1, unofficial].
3. **Pose Generation:** Define camera poses for rendering [S1, unofficial]. Calculate theta and phi ranges from the configuration data [S1, unofficial]. Generate $N_{\text{phi}}$ poses using a pose generation function with a fixed theta mean and varying phi [S1, unofficial]. The radius is taken from the configuration data radius [S1, unofficial].
4. **Expansion:** Expand the latent codes and poses to match the number of frames. $z$ is expanded to $(N_{\text{samples}} \times N_{\text{poses}}, z_{\text{dim}})$ and poses to $(N_{\text{samples}} \times N_{\text{poses}}, 3, 4)$ [S1, unofficial].
5. **Optimization Loop:** For each optimization iteration:
    a. Zero gradients of the latent code optimizer [S1, unofficial].
    b. Generate rays for each sample/pose pair using a ray generation function [S1, unofficial]. Rays are batched by `batch_size`. The shape is transformed from `Bx2x(HxW)xC` to `2x(BxHxW)x3` via permute and flatten [S1, unofficial].
    c. Query the generator network with latent code $z_i$ and rays $rays_i$ [S1, unofficial]. The generator returns RGB, Depth, Accumulation, and potentially other outputs [S1, unofficial]. The output shape is transformed from `(NxHxW)xC` to `NxCxHxW` [S1, unofficial].
    d. Concatenate results and reshape to $(N_{\text{samples}}, N_{\text{frames}}, C, H, W)$ to form the reconstructed X-ray volume projections [S1, unofficial].
    e. Compute reconstruction loss. The loss is a weighted sum of perceptual loss, MSE loss, and a latent prior (negative log-likelihood) between the first frame of the first sample's reconstruction and the target X-ray image:
       $$ L = 0.3 \cdot L_{\text{perc}} + 0.1 \cdot L_{\text{MSE}} + 0.3 \cdot \frac{\|z\|^2}{2} $$
       where $L_{\text{perc}}$ is the perceptual loss and $L_{\text{MSE}}$ is the Mean Squared Error [S1, unofficial].
    f. Backpropagate the reconstruction loss and step the optimizer to update the latent code $z$ [S1, unofficial].
    g. Check stopping condition: if accumulated PSNR exceeds the threshold (default 25), break the loop [S1, unofficial].
    h. Periodically save generated videos of the reconstructed volume projections every `args.save_every` iterations (default 50) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import math
from typing import Dict, Tuple

def generate_poses(radius: float, n_poses: int, theta_mean: float = 0.0, phi_range: Tuple[float, float] = (0.0, 2 * math.pi)) -> torch.Tensor:
    """[G] Standard spherical pose generator for X-ray projection."""
    phis = torch.linspace(phi_range[0], phi_range[1], n_poses)
    poses = []
    for phi in phis:
        cam_pos = torch.tensor([radius * math.cos(phi), 0.0, radius * math.sin(phi)])
        up = torch.tensor([0.0, 1.0, 0.0])
        forward = -cam_pos / torch.norm(cam_pos)
        right = torch.cross(forward, up)
        right = right / torch.norm(right)
        up = torch.cross(right, forward)
        R = torch.stack([right, up, forward], dim=1)
        t = -R @ cam_pos
        poses.append(torch.cat([R, t.unsqueeze(1)], dim=1))
    return torch.stack(poses, dim=0)

def get_rays(poses: torch.Tensor, img_size: int) -> torch.Tensor:
    """[G] Standard ray generation from camera poses and image grid."""
    N = poses.shape[0]
    origins = poses[:, :, 3]
    directions = poses[:, :, :3]
    dirs = directions.unsqueeze(1).expand(N, img_size, img_size, 3)
    dirs = dirs.reshape(N, -1, 3)
    oris = origins.unsqueeze(1).expand(N, img_size * img_size, 3)
    rays = torch.stack([oris, dirs], dim=0)
    return rays

def compute_perceptual_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """[G] Standard VGG-based perceptual loss using pretrained features."""
    vgg = torch.hub.load('pytorch/vision:v0.10.0', 'vgg19', pretrained=True).eval()
    vgg_features = nn.Sequential(*list(vgg.features)[:36])
    pred_features = vgg_features(pred)
    target_features = vgg_features(target)
    return torch.mean((pred_features - target_features) ** 2)

def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """[G] Standard PSNR calculation."""
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 10.0 * math.log10(1.0 / mse.item())

def optimize_latent_code(
    generator: nn.Module,
    target_xray: torch.Tensor,
    z_dist: torch.distributions.Distribution,
    config: Dict,
    device: torch.device
) -> torch.Tensor:
    """
    Optimizes the latent code z of a pre-trained NeRF generator to reconstruct
    a 3D volume from a single 2D X-ray projection.
    """
    generator.eval()

    n_samples = config.get('n_samples', 8)
    n_poses = config.get('n_poses', 400)
    z_dim = config['z_dist']['dim']
    img_size = config.get('img_size', 64)
    max_iterations = 5000
    psnr_stop = config.get('psnr_stop', 25)
    save_every = config.get('save_every', 50)
    lr = 0.0005
    lambda_perc = 0.3
    lambda_mse = 0.1

    z = z_dist.sample((n_samples,)).to(device)
    z.requires_grad_(True)

    optimizer = optim.RMSprop([z], lr=lr, alpha=0.99, eps=1e-8)

    poses = generate_poses(radius=0.5, n_poses=n_poses)
    poses = poses.to(device)

    z_expanded = z.repeat_interleave(n_poses, dim=0)
    poses_expanded = poses.repeat_interleave(n_samples, dim=0)

    rays = get_rays(poses_expanded, img_size).to(device)

    best_psnr = 0.0

    for iteration in range(max_iterations):
        optimizer.zero_grad()

        rgbs, _, _ = generator.create_samples(z_expanded, poses_expanded)
        rgbs = rgbs.view(n_samples, n_poses, 3, img_size, img_size)

        reconstructed_xray = rgbs[0, 0]
        target_scaled = target_xray

        mse_loss = nn.functional.mse_loss(reconstructed_xray, target_scaled)
        perc_loss = compute_perceptual_loss(reconstructed_xray, target_scaled)
        nll = (z ** 2 / 2).sum()

        loss = lambda_perc * perc_loss.sum() + lambda_mse * mse_loss + 0.3 * nll

        loss.backward()
        optimizer.step()

        current_psnr = compute_psnr(reconstructed_xray, target_scaled)

        if current_psnr > best_psnr:
            best_psnr = current_psnr

        if current_psnr > psnr_stop:
            print(f"Stopping at iteration {iteration} with PSNR {current_psnr}")
            break

        # [G] Standard video/tensor saving step; implementation omitted for brevity
        if iteration % save_every == 0:
            pass

    return z
```

**Edge Cases and Pitfalls:**
- The generator must be in evaluation mode (`eval()`) during inference to disable dropout and batch normalization updates, but the latent code $z$ is treated as a trainable parameter (optimizer target) rather than the network weights [S1, unofficial].
- Both $z$ and generator gradients must be zeroed before each forward pass to prevent accumulation across iterations [S1, unofficial].
- Precision issues may arise if the generator output scaling does not match the target X-ray image scaling [S1, unofficial].
- Degenerate input (e.g., a very low-quality or noisy X-ray) may lead to suboptimal latent codes [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G] The optimization loop runs for up to 5000 iterations, with each iteration requiring forward passes through the generator for $N_{\text{samples}} \times N_{\text{poses}}$ rays.
- **Memory Complexity:** Not given in the sources. [G] Memory usage scales with $N_{\text{samples}} \times N_{\text{poses}} \times H \times W$ for intermediate tensors and the generator's internal state.
- **Measured Performance:** The method uses a resolution of 64x64 pixels and 400 poses for reconstruction [S1, unofficial]. The stopping condition is based on PSNR, with a default threshold of 25 [S1, unofficial].
- **Strengths:** It allows reconstruction from a single view without retraining the network, leveraging a strong generative prior [S1, unofficial].
- **Limitations:** The quality of reconstruction depends heavily on the pre-trained generator's ability to model the data distribution [S1, unofficial].

## Background
This method originates from the DeepScan3D codebase, which implements single-view X-ray to 3D CT reconstruction using Neural Radiance Fields [S1, unofficial]. It builds on the AG-NeRF framework, which uses affine generative latent optimization for NeRF training [S1, unofficial]. The approach was developed to address the challenges of single-view tomography, where traditional methods require multiple projections [S1, unofficial].

## Sources
[S1] sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, https://github.com/sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, fetched 2026-10-26 (unofficial)
