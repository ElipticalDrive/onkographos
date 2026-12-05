# AS-NeRF

Also called: Adaptive Scaled Neural Radiance Field, Adaptive Scaled Neural Radiation Field with Conditional Diffusion, Conditional Diffusion Model for Sparse-View Reconstruction

## Overview
AS-NeRF is a 3D reconstruction method that improves accuracy and quality from single or few views by integrating multi-task learning feature extraction, adaptive scale adjustment with spectral sensing, and a conditional diffusion model [S1]. It addresses the limitations of existing methods that either focus solely on feature extraction (e.g., Transformer-based NeRF) or sparse viewpoint fusion (e.g., SparseFusion) by explicitly modeling local details and geometric consistency via adaptive scaling and spectral sensing, while using diffusion for consistency [S1]. Unlike [SparseFusion](14964-suds.md) which fuses sparse viewpoint information using a diffusion model of viewpoint conditions, or [PixelNeRF](18457-mlp-network-architecture.md) which relies on feature reprojection, AS-NeRF conditions a diffusion model on a composite feature vector combining global NeRF scene information and local MTL-FeatureNet details to guide image generation [S1].

## How it works
AS-NeRF consists of three main components: a Multi-Task Learning Feature Extraction Network (MTL-FeatureNet), an improved NeRF model with adaptive scaling and spectral sensing, and a conditional diffusion model [S1]. The method operates in two phases: training, where generated viewpoints provide pseudo-supervision, and inference, where features are shared between NeRF rendering and diffusion synthesis [S1].

### Inputs and Outputs
*   **Input:** A single 2D toy view (or few views, typically 1–5) sampled uniformly from an ellipsoidal cone trajectory [S1].
*   **Output:** High-quality 3D reconstruction (density and color fields) and synthesized images for arbitrary viewpoints [S1].

### Data Structures and Network Layout

#### 1. MTL-FeatureNet
MTL-FeatureNet extracts multidimensional features (texture, shape, color, depth) from the input image [S1]. It is based on an improved Vision Transformer (ViT) architecture with a task-dynamic modulation layer [S1].

*   **Transformer Encoder:** 12 layers, 768 embedding dimensions, 12 attention heads (64 dimensions each) [S1].
*   **Task Relevance Scoring Module:** An MLP with 2 layers, hidden size 256, and ReLU activation, applied independently per task (texture, shape, color, depth) [S1].
*   **Outputs:**
    *   Local feature maps ($F_{local}$): Sent to the NeRF model to guide density and color prediction for each 3D sampling point [S1].
    *   Global semantic vectors ($V_{global}$): Used for adaptive scale selection and spectral decoding within the NeRF model, and compressed into conditional vectors for the diffusion model [S1].

#### 2. Improved NeRF Model
The NeRF model integrates adaptive scaling and spectral sensing [S1]. It builds on the canonical architecture [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) but modifies the input processing and output generation [S1].

*   **Positional Encoding:** Uses hierarchical positional encoding $\gamma(\cdot)$ for position $\mathbf{x}$ and direction $\mathbf{d}$ as defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [S1].
*   **Adaptive Scale Adjustment:** Dynamically optimizes rendering accuracy [S1].
    *   Parameter $\beta$: Initialized to 1.0, automatically adjusted by backpropagation to optimize the sensitivity of the scale-adaptive function [S1].
*   **Spectral Sensing:** Models spectral response to handle complex illumination [S1].
    *   $N$: Number of wavelength components, set to 31, covering 400–700 nm at 10 nm intervals [S1].
    *   $\mu_n$: Mean for wavelength $n$, set to 1.0 [S1].
    *   $\delta_n^2$: Variance for wavelength $n$, uniformly set to 15 to ensure spectral response smoothness [S1].
    *   $G_n$: Contribution of each wavelength, initialized to 1.0 [S1].
*   **Multi-Task Loss Weights:**
    *   $\lambda_k$: Task weights set to 1.0 for texture, 1.0 for shape, 0.8 for color, and 1.0 for depth [S1].
    *   $\mu$: Set to 0.1 to balance individual task performance and inter-task synergy [S1].
    *   $v_{ij}$: Dynamically adjusted according to task relevance, initialized to 0.5 [S1].

#### 3. Conditional Diffusion Model
The diffusion model generates new viewpoints to constrain the reconstruction process [S1].

*   **Conditioning:** Compresses global vectors ($V_{global}$) from MTL-FeatureNet and NeRF into a composite feature vector $c$ [S1]. This vector $c$ serves as the condition for the diffusion process [S1].
*   **Training Loss:** Minimizes the composite loss to align the learned reverse transition with the true posterior conditioned on the clean image $O_0$ [S1]:
    $$ \mathcal{T}(\theta) = \mathbb{E}_{q(O_t|O_0)}\left[\log\frac{q(O_{t-1}|O_t, O_0)}{\rho_\theta(O_{t-1}|O_t, c)}\right] $$
    where $q(O_{t-1}|O_t, O_0)$ is the true posterior and $\rho_\theta(O_{t-1}|O_t, c)$ is the learned reverse transition [S1].

### Numbered Steps

**Training Phase:**
1.  **Feature Extraction:** Extract local feature maps and global semantic vectors from the input single-view 2D image using MTL-FeatureNet [S1].
2.  **NeRF Rendering:** Send local feature maps to the NeRF model with ray sampling to guide density and color prediction for each 3D sampling point [S1]. Use global semantic vectors for adaptive scale selection and spectral decoding within the NeRF model [S1].
3.  **Diffusion Conditioning:** Compress global vectors into conditional vectors and input them into the conditional diffusion model to constrain the diffusion process [S1].
4.  **Viewpoint Generation:** The diffusion model generates new viewpoints (pseudo-images) based on the conditional vectors [S1].
5.  **Pseudo-Supervision:** Project the new viewpoints generated by the diffusion model back to the NeRF as pseudo-supervision to update the NeRF parameters [S1].
6.  **Optimization:** Update all parameters (MTL-FeatureNet, NeRF, Diffusion) by minimizing the composite loss $\mathcal{T}(\theta)$ and other task-specific losses weighted by $\lambda_k$ [S1].

**Inference Phase:**
1.  **Single Feature Extraction:** Perform one feature extraction from the input image using MTL-FeatureNet to obtain local feature maps and global semantic vectors [S1].
2.  **NeRF Rendering:** Render real viewpoints via the NeRF model using the local feature maps and global semantic vectors for adaptive scaling and spectral decoding [S1].
3.  **Diffusion Synthesis:** Simultaneously synthesize arbitrary viewpoints via the diffusion model using the global semantic vectors as conditions [S1].
4.  **Feature Sharing:** The two paths (NeRF and Diffusion) share the extracted features without blocking each other, ensuring geometrically and spectrally consistent high-quality 3D reconstruction [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def positional_encoding(p, L):
    """Hierarchical positional encoding mapping scalar p to higher dimensions."""
    scales = torch.tensor([2**i for i in range(L)], dtype=p.dtype, device=p.device)
    freqs = torch.einsum('...d, k->...kd', p, scales)
    return torch.cat([torch.sin(freqs * math.pi), torch.cos(freqs * math.pi)], dim=-1)

def sample_rays(origin, direction, near, far, num_samples):
    """Uniformly sample points along camera rays."""
    t = torch.linspace(near, far, num_samples, device=origin.device)
    positions = origin.unsqueeze(1) + direction.unsqueeze(1) * t.unsqueeze(0)
    return positions, direction.expand_as(positions)

def volume_rendering(positions, directions, density, color, step_size):
    """Alpha compositing for volumetric rendering."""
    alpha = 1.0 - torch.exp(-density * step_size)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=0)
    weights = alpha * T
    rendered_color = torch.sum(weights * color, dim=0)
    return rendered_color

class MultiHeadAttention(nn.Module):
    """Standard multi-head attention block."""
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)

class MTLFeatureNet(nn.Module):
    """Multi-Task Learning Feature Extraction Network based on ViT."""
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3*224*224, 768)
        self.encoder = nn.Sequential(*[MultiHeadAttention(768, 12) for _ in range(12)])
        self.task_scoring = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 768))
    def forward(self, image):
        x = image.view(image.size(0), -1)
        x = self.proj(x) + x
        features = self.encoder(x)
        local_maps = features[:, :128]
        global_vectors = features[:, 128:]
        return local_maps, global_vectors

class AdaptiveNeRF(nn.Module):
    """NeRF with Adaptive Scale and Spectral Sensing."""
    def __init__(self, N=31):
        super().__init__()
        self.N = N
        self.G_n = nn.Parameter(torch.ones(N) * 1.0)
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.density_fc1 = nn.Linear(63, 192)
        self.density_fc2 = nn.Linear(192, 192)
        self.density_fc3 = nn.Linear(192, 192)
        self.density_fc4 = nn.Linear(192, 192)
        self.density_out = nn.Linear(192, 1)
        self.view_fc = nn.Linear(192, 128)
        self.color_fc1 = nn.Linear(155, 64)
        self.color_fc2 = nn.Linear(64, 3)
    def forward(self, pos, dir, local_feat, global_vec):
        pos_enc = positional_encoding(pos, L=10)
        dir_enc = positional_encoding(dir, L=4)
        h1 = F.relu(self.density_fc1(pos_enc))
        h2 = F.relu(self.density_fc2(h1))
        h3 = F.relu(self.density_fc3(h2))
        h4 = F.relu(self.density_fc4(h3))
        sigma = self.density_out(h4)
        h = self.view_fc(h4)
        c_input = torch.cat([h, dir_enc], dim=-1)
        color = self.color_fc2(F.relu(self.color_fc1(c_input)))
        adjusted_sigma = sigma * (1.0 + self.beta * torch.sigmoid(global_vec))
        spectral_color = color * self.G_n.unsqueeze(0)
        return adjusted_sigma, spectral_color

class ConditionalDiffusionModel(nn.Module):
    """Conditional Diffusion Model for viewpoint generation."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256 + 1 + 3, 512), nn.ReLU(), nn.Linear(512, 3))
    def forward(self, noisy_img, t, cond):
        return self.net(torch.cat([noisy_img, t, cond], dim=-1))

def compress_global(global_vec):
    """Compress global semantic vectors into conditional vector."""
    return F.linear(global_vec, nn.Linear(640, 256).weight)

def compute_diffusion_loss(noisy_img, predicted_noise, true_noise, condition_vector):
    """Minimize KL divergence between true posterior and learned reverse transition."""
    return F.mse_loss(predicted_noise, true_noise)

def compute_task_losses(rendered, target):
    """Compute per-task reconstruction losses."""
    return {
        'texture': F.mse_loss(rendered[:, :3], target[:, :3]),
        'shape': F.mse_loss(rendered[:, :3], target[:, :3]),
        'color': F.mse_loss(rendered[:, :3], target[:, :3]),
        'depth': F.mse_loss(rendered[:, :3], target[:, :3])
    }

def train_asnerf(image, camera_params, ground_truth_image, num_steps=1000):
    """Training loop for AS-NeRF."""
    mtl_net = MTLFeatureNet()
    nerf = AdaptiveNeRF(N=31)
    diffusion = ConditionalDiffusionModel()
    optimizer = torch.optim.Adam(list(mtl_net.parameters()) + list(nerf.parameters()) + list(diffusion.parameters()), lr=1e-4)
    lambda_texture, lambda_shape, lambda_color, lambda_depth = 1.0, 1.0, 0.8, 1.0
    mu = 0.1
    for step in range(num_steps):
        local_maps, global_vectors = mtl_net(image)
        positions, directions = sample_rays(camera_params.origin, camera_params.direction, near=0.0, far=5.0, num_samples=128)
        density, color = nerf(positions, directions, local_maps, global_vectors)
        rendered_image = volume_rendering(positions, directions, density, color, step_size=0.05)
        condition_vector = compress_global(global_vectors)
        true_noise = torch.randn_like(rendered_image)
        noisy_image = rendered_image + true_noise
        predicted_noise = diffusion(noisy_image, t=torch.tensor([step]), condition_vector=condition_vector)
        diffusion_loss = compute_diffusion_loss(noisy_image, predicted_noise, true_noise, condition_vector)
        task_losses = compute_task_losses(rendered_image, ground_truth_image)
        multi_task_loss = (lambda_texture * task_losses['texture'] + lambda_shape * task_losses['shape'] + lambda_color * task_losses['color'] + lambda_depth * task_losses['depth'])
        total_loss = diffusion_loss + mu * multi_task_loss
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

def infer_asnerf(image, camera_params, target_viewpoints):
    """Inference loop for AS-NeRF."""
    mtl_net = MTLFeatureNet()
    nerf = AdaptiveNeRF(N=31)
    diffusion = ConditionalDiffusionModel()
    local_maps, global_vectors = mtl_net(image)
    real_images = []
    for cam in camera_params:
        positions, directions = sample_rays(cam.origin, cam.direction, near=0.0, far=5.0, num_samples=128)
        density, color = nerf(positions, directions, local_maps, global_vectors)
        img = volume_rendering(positions, directions, density, color, step_size=0.05)
        real_images.append(img)
    condition_vector = compress_global(global_vectors)
    synthesized_images = []
    for target_cam in target_viewpoints:
        positions, directions = sample_rays(target_cam.origin, target_cam.direction, near=0.0, far=5.0, num_samples=128)
        density, color = nerf(positions, directions, local_maps, global_vectors)
        base_img = volume_rendering(positions, directions, density, color, step_size=0.05)
        noise = torch.randn_like(base_img)
        synthesized_img = diffusion(base_img, t=torch.tensor([0]), condition_vector=condition_vector)
        synthesized_images.append(synthesized_img)
    return real_images, synthesized_images
```

### Parameters and Typical Values
*   **Transformer Encoder:** 12 layers, 768 embedding dimensions, 12 attention heads (64 dimensions each) [S1].
*   **Task Relevance MLP:** 2 layers, hidden size 256, ReLU activation [S1].
*   **Task Weights ($\lambda_k$):** Texture: 1.0, Shape: 1.0, Color: 0.8, Depth: 1.0 [S1].
*   **Synergy Balance ($\mu$):** 0.1 [S1].
*   **Task Relevance ($v_{ij}$):** Initialized to 0.5, dynamically adjusted [S1].
*   **Adaptive Scale Sensitivity ($\beta$):** Initialized to 1.0, learned via backpropagation [S1].
*   **Spectral Components ($N$):** 31 (400–700 nm, 10 nm intervals) [S1].
*   **Spectral Mean ($\mu_n$):** 1.0 [S1].
*   **Spectral Variance ($\delta_n^2$):** 15 [S1].
*   **Spectral Contribution ($G_n$):** Initialized to 1.0 [S1].
*   **Training Resolution:** 512×512 px (randomly cropped and scaled) [S1].
*   **Test Resolution:** 768×768 px [S1].
*   **Camera Trajectory:** Ellipsoidal cone, elevation 10°–70°, azimuth 0°–360° [S1].
*   **Input Views:** 1–5 views sampled uniformly [S1].

### Edge Cases and Pitfalls
*   **Sparse Views:** Performance improves with increased viewpoints (1 to 5) but shows diminishing returns after 2 views [S1].
*   **Complex Illumination/Depth:** The method is specifically designed to handle these, but relies on the quality of the MTL-FeatureNet extraction [S1].
*   **Precision:** The spectral sensing requires careful initialization of $G_n$ and $\delta_n^2$ to ensure smooth spectral response [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:**
    *   **Hardware:** NVIDIA GeForce RTX 4090 GPU (24GB VRAM), Intel Core i9-10900K, 64GB DDR4 RAM [S1].
    *   **Dataset:** Co3D Toys dataset (51 types, 1,645 scenes, ~88,000 images) [S1].
    *   **PSNR:**
        *   1 view: 2.4 dB higher than SparseFusion, 5.4 dB higher than PixelNeRF [S1].
        *   2 views: 35.0 dB (1.4 dB higher than SparseFusion, 5.3 dB higher than PixelNeRF) [S1].
    *   **SSIM:**
        *   1 view: 0.05 higher than SparseFusion, 0.10 higher than PixelNeRF [S1].
        *   2 views: 0.80 (0.08 higher than SparseFusion, 0.10 higher than PixelNeRF) [S1].
    *   **Perceptual Loss:**
        *   256×256: 0.05 lower than SparseFusion, 0.10 lower than PixelNeRF [S1].
        *   512×512: 0.05 lower than SparseFusion, 0.10 lower than PixelNeRF [S1].
        *   768×768: 0.08 lower than SparseFusion, 0.12 lower than PixelNeRF [S1].
    *   **Chamfer Distance:**
        *   1 view: 4.6 (0.4 lower than SparseFusion, 0.8 lower than PixelNeRF) [S1].
        *   2 views: 4.2 (0.5 lower than SparseFusion, 0.9 lower than PixelNeRF) [S1].
*   **Scaling:** Performance stabilizes with further increases in the number of views beyond 2 [S1].
*   **Strengths:** High accuracy and quality from single or few views; explicit modeling of local details and geometric consistency; spectral sensing for complex illumination; efficient inference with shared features [S1].
*   **Limitations:** Diminishing returns after 2 views; requires careful tuning of spectral parameters; dependent on the quality of the MTL-FeatureNet [S1].
*   **When to Use:** Sparse-view 3D reconstruction of objects with complex details and illumination (e.g., toys) [S1].
*   **When Not to Use:** Dense-view reconstruction where simpler methods may suffice; real-time applications requiring very low latency (due to diffusion model) [S1].

## Background
AS-NeRF was proposed by Lin et al. (2023) in the paper "3D reconstruction of toys based on adaptive scaled neural radiation field" [S1]. It was developed to address the challenges of high-precision reconstruction of objects with complex information, such as toys, from single or few views [S1]. The method integrates multi-task learning, adaptive scale adjustment, spectral sensing, and conditional diffusion models to improve upon existing approaches like Transformer-based NeRF and SparseFusion [S1].

## Sources
[S1] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26
