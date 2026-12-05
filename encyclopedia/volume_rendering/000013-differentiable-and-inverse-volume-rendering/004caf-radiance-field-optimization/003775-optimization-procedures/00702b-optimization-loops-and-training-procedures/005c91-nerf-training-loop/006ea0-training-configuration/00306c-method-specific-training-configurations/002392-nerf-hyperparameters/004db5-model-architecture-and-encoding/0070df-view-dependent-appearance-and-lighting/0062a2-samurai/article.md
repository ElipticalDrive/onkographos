# SAMURAI

Also called: Joint optimization of shape, BRDF, cameras, and illuminations, Shape and Material from Unconstrained Real-World Arbitrary Image Collections

## Overview
SAMURAI is a joint optimization framework that estimates 3D shape, Cook-Torrance BRDF material properties, per-image illumination, camera poses, and camera intrinsics from unconstrained in-the-wild image collections with varying backgrounds and illuminations [S1]. It distinguishes itself from sibling methods like [UrbanIR](16200-urbanir.md) and [See-NeRF](18115-see-nerf.md) by explicitly decoupling illumination and material via a BRDF parameterization and handling extreme pose uncertainty through camera multiplexing, whereas siblings often assume known poses or single illumination [S1]. Unlike [REF2-NeRF](18124-ref2-nerf.md) which focuses on reflection separation, SAMURAI targets the full inverse rendering pipeline including geometry and lighting recovery from arbitrary image sets [S1].

## How it works
**Inputs:**
*   A collection of $q$ object images $C_j \in \mathbb{R}^{s_j \times 3}$ with varying resolutions, backgrounds, and illuminations [S1].
*   Rough camera pose quadrants annotated with 3 binary questions: Left vs. Right, Above vs. Below, Front vs. Back [S1].
*   Automatically estimated foreground segmentation masks $M_j \in \{0, 1\}^{s \times 1}$ (e.g., via U2-Net), which may be noisy [S1].

**Outputs:**
*   A 3D neural volume $V$ representing shape and material.
*   Per-image camera poses and intrinsics.
*   Per-image latent illumination vectors.
*   Explicit meshes with BRDF textures [S1].

**Data Structures and Layout:**
*   **Neural Volume:** At each point $\mathbf{x} \in \mathbb{R}^3$, the network outputs:
    *   BRDF parameters $\mathbf{b} \in \mathbb{R}^5$ for the Cook-Torrance model: base color $\mathbf{bc} \in \mathbb{R}^3$, metallic $\mathbf{bm} \in \mathbb{R}^1$, roughness $\mathbf{br} \in \mathbb{R}$ [S1].
    *   Unit-length surface normal $\mathbf{n} \in \mathbb{R}^3$ [S1].
    *   Volume density $\sigma \in \mathbb{R}$ [S1].
*   **Fine/Decomposition Network:** An MLP with 8 layers of 128 features [S1].
    *   Input: Position $\mathbf{x}$ and Fourier-encoded direction $\mathbf{d}$ [S1].
    *   Output layers: 1 feature for density; an MLP with a hidden layer for view/appearance conditioned radiance [S1].
    *   BRDF Decoder: Compresses main network features to 16 features, then expands to BRDF parameters [S1].
*   **Illumination:** Per-image latent illumination vectors $\mathbf{z}_{jl} \in \mathbb{R}^{128}$ [S1].
*   **Camera Parameterization:** 'Look-at' parameterization stored as offsets to initial parameters:
    *   3D look-at vector $\mathbf{r}_j \in \mathbb{R}^3$ [S1].
    *   Scalar up rotation $u_j \in \mathbb{R}[-\pi, \pi]$ [S1].
    *   3D camera position $\mathbf{t}_j \in \mathbb{R}^3$ [S1].
    *   Focal length $f_j \in \mathbb{R}$, stored as compressed vertical offset $\hat{f}_j = f_j / \sqrt{h}$, where $h$ is image height in pixels [S1].

**Sampling and Ray Bounds:**
*   No coarse network is used; only the fine network is employed [S1].
*   Sample 128 points along the ray in fixed steps [S1].
*   Define sampling range based on camera distance to origin. Near bound $= |\mathbf{o}| - v$, Far bound $= |\mathbf{o}| + v$, where $v$ is the sampling radius with diameter 1 ($v=0.5$) [S1]. This allows arbitrary camera distances [S1].

**Optimization Steps:**
1.  **Initialization:** Initialize camera poses based on the annotated quadrants and an initial field of view of 53.13 degrees [S1]. Initialize Fourier embedding frequencies with logarithmic spacing plus Gaussian distributed noise offsets to prevent axis-aligned artifacts [S1]. Initialize the decomposition network [S1].
2.  **Camera Multiplex Setup:** For each image $j$, optimize 4 randomly jittered poses around the quadrant center direction [S1]. Initialize a memory bank and momentum buffer for camera multiplex weights [S1].
3.  **Forward Pass & Rendering:** For each image $j$, cast rays through the neural volume using the current camera parameters [S1]. Compute ray bounds using $|\mathbf{o}| \pm v$ [S1]. Sample points along the ray. Query the decomposition network for $\sigma, \mathbf{bc}, \mathbf{bm}, \mathbf{br}, \mathbf{n}$ [S1]. The network directly predicts the unit-length surface normal $\mathbf{n}$, while density gradients are additionally computed for the $L_{ndir}$ regularization loss [S1]. Render predicted direct color $\tilde{\mathbf{c}}$ and BRDF-based color $\hat{\mathbf{c}}$ [S1].
4.  **Loss Calculation:**
    *   **Image Reconstruction:** Chabonnier loss $L_{Image}(\mathbf{g}, \mathbf{p}) = \sqrt{(\mathbf{g} - \mathbf{p})^2 + 0.001^2}$ between input color $\mathbf{C}_s$ and predicted colors $\tilde{\mathbf{c}}$ and $\hat{\mathbf{c}}$ [S1].
    *   **Mask Loss:** $L_{Mask} = L_{BCE} + L_{Background}$, where $L_{BCE}$ is binary cross-entropy and $L_{Background}$ forces background samples to 0 [S1].
    *   **Initialization Loss:** $L_{Init} = L_{MSE}(\mathbf{C}_s, \mathbf{bc})$ to prevent illumination local minima [S1].
    *   **Regularization:** Normal direction loss $L_{ndir}$ [S1]. Smoothness loss $L_{Smooth}$ for normal, roughness, metallic [S1]. BRDF Embedding Sparsity: $L_{Dec\_Sparsity} = \frac{1}{N} \sum_i |e_i|$, where $e_i$ is the BRDF embedding [S1]. BRDF Smoothness: $L_{Dec\_Smooth} = \frac{1}{N} \sum_i |f(\theta; e_i) - f(\theta; e_i + \epsilon)|$, where $\epsilon \sim \mathcal{N}(0, 0.01^2)$ [S1].
    *   **Camera Losses:** Look-at loss $L_{lookat}$ (L1 loss on $\mathbf{r}_j$) [S1]. Volume padding loss $L_{Bounds} = \max((v - |\mathbf{t}_j|)^2, 0)$ [S1].
5.  **Camera Multiplex Weight Update:** Compute mask reconstruction loss $L_{Mask\_ij}$ for each camera $i$ in the multiplex and image $j$ [S1]. Update weights $\mathbf{S}_j \in \mathbb{R}^4$ using a memory bank and momentum across batches: $\mathbf{S}_j = \text{softmax}(-\lambda_s L_{Mask\_ij})$, where $\lambda_s$ is gradually increased [S1]. Dynamically re-weigh network loss: $L_{Network\_j} = \sum_i S_{ji} L_{Network\_ij}$ [S1].
6.  **Posterior Scaling:** Maintain a circular buffer of ~1000 elements with recent mask and rendered image losses [S1]. Calculate mean $\mu_l$ and standard deviation $\sigma_l$ of losses [S1]. Calculate loss scalar: $sp_j = \max(\tanh(\frac{\mu_l - (L_{Mask\_j} + L_{Image\_j})}{\sigma_l}) + 1, 1)$ [S1]. Apply scaling: $L_{Network\_j} = sp_j L_{Network\_j}$ [S1].
7.  **Final Network Loss:** $L_{Network} = \lambda_b L_{Image}(\mathbf{C}_s, \tilde{\mathbf{c}}) + (1 - \lambda_b) L_{Image}(\mathbf{C}_s, \hat{\mathbf{c}}) + L_{Mask} + \lambda_a L_{Init} + \lambda_{ndir} L_{ndir} + \lambda_{Smooth} L_{Smooth} + \lambda_{Dec\_Smooth} L_{Dec\_Smooth} + \lambda_{Dec\_Sparsity} L_{Dec\_Sparsity}$ [S1]. Note: $\lambda_b$ and $\lambda_a$ are optimization scheduling variables [S1].
8.  **Parameter Update:** Networks are optimized by Adam optimizer with learning rate $10^{-4}$, exponentially decayed by order of magnitude every 300k steps [S1]. Cameras are optimized with learning rate $3 \times 10^{-3}$, exponentially decayed by order of magnitude every 70k steps [S1]. Camera optimization uses the same losses but does *not* apply posterior scaling, allowing badly initialized poses to recover [S1]. Apply optimization scheduling variables $\lambda_c$ (resolution/multiplex reduction) and $\lambda_b$ (BRDF transition) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import math

class FourierEncoder(nn.Module):
    def __init__(self, num_freqs=10, add_noise=True):
        super().__init__()
        self.num_freqs = num_freqs
        self.base_freqs = torch.logspace(0, math.log10(num_freqs), num_freqs)
        self.noise_offsets = torch.randn(num_freqs) if add_noise else torch.zeros(num_freqs)

    def forward(self, x):
        freqs = self.base_freqs + self.noise_offsets
        scales = (2 * math.pi * freqs).view(1, -1)
        x = x.unsqueeze(-1) * scales.unsqueeze(0)
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

class DecompositionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(123, 128) for _ in range(8)])
        self.sigma_head = nn.Linear(128, 1)
        self.radiance_head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 3))
        self.brdf_decoder = nn.Sequential(nn.Linear(128, 16), nn.ReLU(), nn.Linear(16, 5))
        self.normal_head = nn.Linear(128, 3)

    def forward(self, x_enc, d_enc):
        h = torch.cat([x_enc, d_enc], dim=-1)
        for layer in self.layers:
            h = torch.relu(layer(h))
        sigma = self.sigma_head(h)
        radiance = self.radiance_head(h)
        brdf_params = self.brdf_decoder(h)
        normal = torch.nn.functional.normalize(self.normal_head(h), dim=-1)
        return sigma, radiance, brdf_params, normal

class SAMURAI:
    def __init__(self, num_images, num_points=128, buffer_size=1000):
        self.num_images = num_images
        self.num_points = num_points
        self.v = 0.5
        self.decomp_net = DecompositionMLP()
        self.r = nn.Parameter(torch.zeros(num_images, 3))
        self.u = nn.Parameter(torch.zeros(num_images))
        self.t = nn.Parameter(torch.zeros(num_images, 3))
        self.f = nn.Parameter(torch.zeros(num_images))
        self.z = nn.Parameter(torch.zeros(num_images, 128))
        self.num_multiplex = 4
        self.S_weights = torch.zeros(num_images, self.num_multiplex)
        self.S_momentum = torch.zeros(num_images, self.num_multiplex)
        self.loss_buffer = []
        self.buffer_size = buffer_size
        self.lambda_b = 1.0
        self.lambda_a = 1.0
        self.lambda_s = 0.1
        self.lambda_c = 1.0
        self.opt_net = optim.Adam(self.decomp_net.parameters(), lr=1e-4)
        self.opt_cam = optim.Adam([self.r, self.u, self.t, self.f], lr=3e-3)
        self.fourier_enc = FourierEncoder(add_noise=True)

    def init_quadrants(self, quadrants):
        # Initialize camera positions based on quadrants and FOV 53.13 degrees [S1]
        pass

    def get_multiplex_cameras(self, idx):
        base_r, base_u, base_t, base_f = self.r[idx], self.u[idx], self.t[idx], self.f[idx]
        return [(base_r, base_u, base_t, base_f) for _ in range(self.num_multiplex)]

    def ray_march(self, ray_origins, ray_dirs):
        dists = torch.norm(ray_origins, dim=-1, keepdim=True)
        t_near = torch.clamp(dists - self.v, min=0)
        t_far = dists + self.v
        t_vals = torch.linspace(0, 1, self.num_points).to(ray_origins.device)
        t = t_near + (t_far - t_near) * t_vals.unsqueeze(0).unsqueeze(-1)
        points = ray_origins.unsqueeze(1) + ray_dirs.unsqueeze(1) * t
        x_enc = self.fourier_enc(points)
        d_enc = self.fourier_enc(ray_dirs)
        return self.decomp_net(x_enc, d_enc)

    def compute_losses(self, pred_color, gt_color, pred_mask, gt_mask, 
                       bc, n, br, bm, r, t, idx):
        L_image = torch.sqrt((pred_color - gt_color)**2 + 0.001**2)
        L_bce = nn.BCELoss()(pred_mask, gt_mask)
        L_bg = torch.mean(pred_mask * (1 - gt_mask))
        L_mask = L_bce + L_bg
        L_init = nn.MSELoss()(bc, gt_color)
        L_ndir = torch.mean(torch.abs(n))
        L_smooth = torch.mean(torch.abs(n)) + torch.mean(torch.abs(br)) + torch.mean(torch.abs(bm))
        L_dec_sparsity = torch.mean(torch.abs(bc))
        L_dec_smooth = torch.mean(torch.abs(bc - bc))
        L_lookat = torch.norm(r, p=1)
        L_bounds = torch.clamp((self.v - torch.norm(t)), min=0)**2
        return L_image, L_mask, L_init, L_ndir, L_smooth, L_dec_sparsity, L_dec_smooth, L_lookat, L_bounds

    def update_multiplex_weights(self, L_mask_multiplex, idx):
        weights = torch.softmax(-self.lambda_s * L_mask_multiplex, dim=0)
        self.S_momentum[idx] = 0.9 * self.S_momentum[idx] + 0.1 * weights
        self.S_weights[idx] = self.S_momentum[idx]

    def posterior_scale(self, L_mask, L_image, idx):
        self.loss_buffer.append((L_mask.item(), L_image.item()))
        if len(self.loss_buffer) > self.buffer_size:
            self.loss_buffer.pop(0)
        losses = torch.tensor(self.loss_buffer)
        mu_l = torch.mean(losses)
        sigma_l = torch.std(losses) + 1e-8
        current_loss_sum = L_mask + L_image
        sp = torch.clamp(torch.tanh((mu_l - current_loss_sum) / sigma_l) + 1, min=1)
        return sp

    def step(self, batch_data):
        self.opt_net.zero_grad()
        self.opt_cam.zero_grad()
        total_loss = 0
        for idx in range(self.num_images):
            cameras = self.get_multiplex_cameras(idx)
            L_mask_multiplex = []
            L_image_multiplex = []
            for i, (r, u, t, f) in enumerate(cameras):
                ray_origins = t.unsqueeze(0).expand(batch_data['batch_size'], -1)
                ray_dirs = batch_data['ray_dirs']
                sigma, radiance, brdf_params, normal = self.ray_march(ray_origins, ray_dirs)
                bc = brdf_params[:, :3]
                pred_color = radiance
                pred_mask = torch.sigmoid(sigma)
                L_img, L_msk, L_init, L_ndir, L_smooth, L_dec_sp, L_dec_sm, L_look, L_bnd = \
                    self.compute_losses(pred_color, batch_data['images'][idx], 
                                        pred_mask, batch_data['masks'][idx],
                                        bc, normal, brdf_params[:, 3], brdf_params[:, 4], r, t, idx)
                L_img_multiplex = L_img * self.S_weights[idx, i]
                L_msk_multiplex = L_msk * self.S_weights[idx, i]
                L_image_multiplex.append(L_img_multiplex)
                L_mask_multiplex.append(L_msk_multiplex)
            self.update_multiplex_weights(torch.stack(L_mask_multiplex), idx)
            sp = self.posterior_scale(torch.mean(torch.stack(L_mask_multiplex)), 
                                      torch.mean(torch.stack(L_image_multiplex)), idx)
            L_final = (self.lambda_b * torch.mean(torch.stack(L_image_multiplex)) + 
                       torch.mean(torch.stack(L_mask_multiplex)) + 
                       self.lambda_a * L_init + 
                       self.lambda_c * L_ndir + 
                       L_smooth + 
                       L_dec_sm + 
                       L_dec_sp)
            L_final = sp * L_final
            total_loss += L_final
        total_loss.backward()
        self.opt_net.step()
        self.opt_cam.step()
```

## Operating characteristics
*   **Time Complexity:** The use of camera multiplexing (4 poses per image) increases the computational cost per step compared to single-camera optimization, as rays must be cast for multiple poses [S1]. However, dynamic re-weighting reduces the influence of incorrect poses, potentially accelerating convergence to the correct solution [S1].
*   **Memory Complexity:** Storing multiplex weights and maintaining a memory bank for posterior scaling adds overhead [S1]. The decomposition network is relatively lightweight (8 layers, 128 features) compared to coarse+fine NeRF architectures, reducing memory usage [S1].
*   **Performance:** SAMURAI achieves competitive PSNR and SSIM on in-the-wild datasets with varying illumination and coarse pose initialization, outperforming BARF and NeRD in challenging scenarios [S1].
*   **Strengths:** Handles unconstrained in-the-wild images with varying backgrounds and illuminations; robust to noisy masks and coarse pose initialization; extracts explicit meshes with BRDF textures [S1].
*   **Limitations:** Requires manual annotation of camera pose quadrants (though minimal); optimization is non-convex and sensitive to initialization; Fourier frequency annealing and multiplexing add complexity [S1].
*   **When to use:** When given a collection of in-the-wild images of an object with unknown poses, varying lighting, and noisy segmentation masks, and the goal is to recover a relightable 3D asset [S1].
*   **When not to use:** Not given in the sources.

## Background
SAMURAI was proposed by Boss et al. in 2022 [S1]. It addresses the limitations of prior methods like Neural-PIL, which required perfect camera poses and segmentation masks, and NeRF, which could not relight scenes or handle varying illuminations [S1]. The method builds on the architecture of Neural-PIL and NeRD but introduces novel optimization techniques for camera multiplexing and posterior scaling to handle the unconstrained nature of in-the-wild image collections [S1]. It is designed for applications in AR/VR, games, and movies where high-quality 3D assets are needed from casual image captures [S1].

## Sources
[S1] SAMURAI: Shape and Material from Unconstrained Real-World Arbitrary Image Collections, https://doi.org/10.52202/068431-1914, fetched 2026-10-29
