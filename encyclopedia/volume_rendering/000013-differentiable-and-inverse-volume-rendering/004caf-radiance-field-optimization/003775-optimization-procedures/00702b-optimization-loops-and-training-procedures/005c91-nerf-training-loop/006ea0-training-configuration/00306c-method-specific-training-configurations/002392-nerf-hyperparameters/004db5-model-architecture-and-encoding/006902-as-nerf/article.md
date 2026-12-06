# AS-NeRF
Also called: Adaptive Scaled Neural Radiance Field, Adaptive Scaled Neural Radiation Field with Conditional Diffusion, Conditional Diffusion Model for Sparse-View Reconstruction

## Overview
AS-NeRF is a 3D reconstruction method designed for high-accuracy recovery of objects with complex details (specifically toys) from single or few sparse viewpoints [S1]. It integrates multi-task learning feature extraction, adaptive scale adjustment with spectral sensing, and a conditional diffusion model to guide the NeRF optimization [S1]. Unlike methods that rely solely on feature extraction (e.g., Transformer-based NeRF) or sparse viewpoint fusion via distillation (e.g., SparseFusion), AS-NeRF explicitly models local geometric consistency and spectral details, using the diffusion model to synthesize pseudo-viewpoints for pseudo-supervision during training [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** One or more 2D images of the target object (typically 1–5 views sampled uniformly from an ellipsoidal trajectory) [S1].
*   **Output:** A radiance field representation (NeRF) capable of rendering novel views, and a diffusion model capable of synthesizing novel views directly [S1].

**Data Structures:**
1.  **MTL-FeatureNet Features:**
    *   **Local Feature Maps:** Extracted from the input image, used to guide density and color prediction at 3D sampling points [S1].
    *   **Global Semantic Vectors:** High-dimensional vectors summarizing the scene, used for adaptive scale selection, spectral decoding, and conditioning the diffusion model [S1].
2.  **NeRF Representation:**
    *   Adapts the canonical dual-branch MLP layout [Parent] to accept MTL features and spectral parameters [S1].
    *   **Density Branch:** Takes position encoding + local features to predict density $\sigma$ [S1].
    *   **View Feature Branch:** Takes the output of the density branch [S1].
    *   **Color Branch:** Takes view direction encoding + view feature + spectral parameters to predict RGB [S1].
3.  **Conditional Diffusion Model:**
    *   Takes the compressed global semantic vector as a condition $c$ [S1].
    *   Outputs a reverse transition distribution $\rho_\theta(O_{t-1}|O_t, c)$ [S1].

**Parameters:**
*   **Transformer Encoder (MTL-FeatureNet):** 12 layers, 768 embedding dimensions, 12 attention heads (64 dimensions each) [S1].
*   **Task Relevance MLP:** 2 layers, hidden size 256, ReLU activation [S1].
*   **Task Weights ($\lambda_k$):** Texture=1.0, Shape=1.0, Color=0.8, Depth=1.0 [S1].
*   **Synergy Balance ($\mu$):** 0.1 [S1].
*   **Task Relevance Initial Value ($v_{ij}$):** 0.5 [S1].
*   **Scale-Adaptive Sensitivity ($\beta$):** Initialized to 1.0, learned via backpropagation [S1].
*   **Spectral Resolution ($N$):** 31 wavelengths, covering 400–700 nm at 10 nm intervals [S1].
*   **Spectral Mean ($\mu_n$):** 1.0 for all $n$ [S1].
*   **Spectral Variance ($\delta_n^2$):** 15 for all $n$ [S1].
*   **Spectral Gain ($G_n$):** Initialized to 1.0 for all $n$ [S1].
*   **Training Resolution:** 512×512 px (randomly cropped and scaled) [S1].
*   **Test Resolution:** 768×768 px [S1].
*   **Camera Trajectory:** Ellipsoidal cone, elevation 10°–70°, azimuth 0°–360° [S1].

**Steps:**

1.  **Feature Extraction:**
    Input the single (or few) 2D view(s) into MTL-FeatureNet. The network extracts local feature maps and global semantic vectors [S1]. The MTL-FeatureNet uses a Vision Transformer backbone with a task-dynamic modulation layer to extract texture, shape, color, and depth features [S1].

2.  **NeRF Rendering with Adaptive Scale and Spectral Sensing:**
    For each ray, sample 3D points along the ray.
    *   **Adaptive Scale Selection:** Use the global semantic vectors to select an adaptive scale. The sensitivity of this scale is controlled by $\beta$, which is optimized during training [S1].
    *   **Spectral Decoding:** Map the 3D point to spectral coefficients using $N=31$ wavelengths. The spectral response is modeled with mean $\mu_n=1.0$ and variance $\delta_n^2=15$, modulated by learnable gains $G_n$ [S1].
    *   **Density and Color Prediction:**
        *   Pass the position encoding and local feature maps to the Density Branch to predict density $\sigma$ [S1].
        *   Pass the view direction encoding, view feature (from density branch), and spectral parameters to the Color Branch to predict RGB color [S1].
    *   **Volume Rendering:** Render the image using standard volume rendering integration [S1].

3.  **Diffusion Model Conditioning:**
    Compress the global semantic vectors from MTL-FeatureNet into a conditional vector $c$ [S1]. Input $c$ into the conditional diffusion model [S1].

4.  **Training Loop:**
    *   **Pseudo-Supervision Generation:** Use the conditional diffusion model to generate images of new, unobserved viewpoints conditioned on $c$ [S1].
    *   **Pseudo-Label Projection:** Project these generated viewpoints back into the NeRF space to create pseudo-supervision signals for the NeRF training [S1].
    *   **Loss Calculation:**
        *   **Diffusion Loss:** Minimize the composite loss $\mathcal{T}(\theta)$ to align the learned reverse transition with the true posterior conditioned on the clean image $O_0$:
            $$ \mathcal{T}(\theta) = \mathbb{E}_{q(O_t|O_0)}\left[\log\frac{q(O_{t-1}|O_t, O_0)}{\rho_\theta(O_{t-1}|O_t, c)}\right] $$
            where $q$ is the forward diffusion process and $\rho_\theta$ is the learned reverse process [S1].
        *   **NeRF Loss:** Standard photometric loss (MSE) between rendered and ground truth images, plus pseudo-supervision loss from diffusion-generated views [S1].
        *   **Multi-Task Loss:** The MTL-FeatureNet is trained with task-specific losses weighted by $\lambda_k$ and balanced by $\mu$ and $v_{ij}$ [S1].

5.  **Inference:**
    *   Perform one feature extraction from the input view(s) using MTL-FeatureNet [S1].
    *   **NeRF Rendering:** Render real viewpoints using the trained NeRF [S1].
    *   **Diffusion Synthesis:** Synthesize arbitrary viewpoints using the trained diffusion model conditioned on the same global vectors [S1].
    *   The two paths share the extracted features without blocking each other [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ASNeRF:
    def __init__(self, config):
        # MTL-FeatureNet: ViT-based encoder with task-dynamic modulation
        self.mtl_feature_net = MTLFeatureNet(
            num_layers=12,
            embed_dim=768,
            num_heads=12,
            head_dim=64
        )
        
        # NeRF Model (Canonical MLP layout adapted for MTL features & spectral params)
        self.nerf = NeRFModel(
            pos_enc_dim=63,      # L_x=10 -> 3*(2^11-1)
            dir_enc_dim=27,      # L_d=4 -> 3*(2^5-1)
            density_branch_hidden=192,
            density_branch_layers=4,
            view_feature_dim=128,
            color_branch_hidden=64,
            color_branch_layers=2,
            spectral_n=31,       # N=31 wavelengths
            spectral_mu=1.0,
            spectral_delta_sq=15.0,
            spectral_gain_init=1.0
        )
        
        # Conditional Diffusion Model
        self.diffusion_model = ConditionalDiffusionModel(
            cond_dim=768         # Compressed global vector dim
        )
        
        # Task Relevance MLP
        self.task_relevance_mlp = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 4)    # 4 tasks: texture, shape, color, depth
        )
        
        # Parameters
        self.lambda_k = torch.tensor([1.0, 1.0, 0.8, 1.0]) # Task weights
        self.mu = 0.1
        self.v_ij = 0.5
        self.beta = 1.0      # Scale-adaptive sensitivity
        
    def extract_features(self, image):
        """
        Extract local feature maps and global semantic vectors.
        """
        local_maps, global_vector = self.mtl_feature_net(image)
        return local_maps, global_vector
    
    def compute_task_weights(self, global_vector):
        """
        Compute dynamic task weights using the task relevance MLP.
        """
        logits = self.task_relevance_mlp(global_vector)
        weights = F.softmax(logits, dim=-1)
        return weights
    
    def render_neurf(self, rays, local_maps, global_vector):
        """
        Render image using NeRF with adaptive scale and spectral sensing.
        rays: dict with 'origins' (N, 3), 'directions' (N, 3), 'near' (N,), 'far' (N,)
        """
        # Adaptive scale selection based on global_vector and beta
        scale_factor = self.compute_adaptive_scale(global_vector, self.beta)
        
        # Spectral decoding
        spectral_params = self.compute_spectral_params(global_vector)
        
        # Ray sampling (N_samples=128, range [near, far])
        t_vals = torch.linspace(0, 1, 128, device=rays['origins'].device)
        z_vals = rays['near'].unsqueeze(1) + t_vals.unsqueeze(0) * (rays['far'].unsqueeze(1) - rays['near'].unsqueeze(1))
        
        # 3D points: (N, 128, 3)
        points = rays['origins'].unsqueeze(1) + rays['directions'].unsqueeze(1) * z_vals.unsqueeze(2)
        
        # Flatten for MLP: (N*128, 3)
        points_flat = points.view(-1, 3)
        directions_flat = rays['directions'].unsqueeze(1).expand_as(points).view(-1, 3)
        
        # Positional Encoding
        pos_enc = positional_encoding(points_flat, L=10)
        dir_enc = positional_encoding(directions_flat, L=4)
        
        # Density Branch: pos_enc + local_features
        density_input = self.project_local_features(local_maps, points)
        density = self.nerf.density_branch(pos_enc, density_input).squeeze(-1)  # (N*128,)
        
        # Color Branch: dir_enc + view_feature + spectral_params
        view_feature = self.nerf.view_feature_branch(density_input)
        color = self.nerf.color_branch(dir_enc, view_feature, spectral_params)  # (N*128, 3)
        
        # Volume Rendering
        rgb, alpha = volume_rendering(z_vals, density, color)
        return rgb, alpha
    
    def compute_adaptive_scale(self, global_vector, beta):
        """
        Compute adaptive scale factor.
        beta is learned via backpropagation.
        """
        scale = torch.sigmoid(beta * torch.mean(global_vector))
        return scale
    
    def compute_spectral_params(self, global_vector):
        """
        Compute spectral parameters for 31 wavelengths.
        """
        spectral_g = self.nerf.spectral_gains # Shape: (31,)
        spectral_mu = 1.0
        spectral_delta_sq = 15.0
        return {
            'g': spectral_g,
            'mu': spectral_mu,
            'delta_sq': spectral_delta_sq
        }
    
    def train_step(self, image, gt_image, rays):
        """
        Single training step.
        """
        # 1. Feature Extraction
        local_maps, global_vector = self.extract_features(image)
        
        # 2. NeRF Rendering
        pred_rgb, pred_alpha = self.render_neurf(rays, local_maps, global_vector)
        
        # 3. Diffusion Model: Generate pseudo-viewpoints
        c = self.compress_global_vector(global_vector)
        
        # Sample noise and timestep
        t = torch.randint(0, 1000, (1,), device=image.device).item()
        noise = torch.randn_like(gt_image)
        noisy_image = self.diffusion_model.q_sample(gt_image, t, noise)
        
        # Predict noise
        pred_noise = self.diffusion_model.predict_noise(noisy_image, t, c)
        
        # 4. Loss Calculation
        nerf_loss = F.mse_loss(pred_rgb, gt_image)
        diffusion_loss = F.mse_loss(pred_noise, noise)
        
        task_weights = self.compute_task_weights(global_vector)
        mtl_loss = self.compute_mtl_loss(local_maps, gt_image, task_weights)
        
        total_loss = nerf_loss + diffusion_loss + mtl_loss
        
        total_loss.backward()
        return total_loss.item()
    
    def compress_global_vector(self, global_vector):
        """
        Compress global semantic vector into conditional vector for diffusion.
        """
        return self.diffusion_model.cond_encoder(global_vector)
    
    def compute_mtl_loss(self, local_maps, gt_image, task_weights):
        """
        Compute multi-task loss with dynamic weights.
        """
        task_losses = [
            self.texture_loss(local_maps, gt_image),
            self.shape_loss(local_maps, gt_image),
            self.color_loss(local_maps, gt_image),
            self.depth_loss(local_maps, gt_image)
        ]
        loss = sum(w * l for w, l in zip(task_weights, task_losses))
        loss = loss * (1 + self.mu * self.v_ij)
        return loss

    def infer(self, image, num_views=10):
        """
        Inference: Render real viewpoints and synthesize arbitrary viewpoints.
        """
        local_maps, global_vector = self.extract_features(image)
        
        real_views = []
        for ray in self.get_real_view_rays(num_views):
            rgb, _ = self.render_neurf(ray, local_maps, global_vector)
            real_views.append(rgb)
            
        c = self.compress_global_vector(global_vector)
        synthetic_views = self.diffusion_model.sample(c, num_views=num_views)
        
        return real_views, synthetic_views

class MTLFeatureNet(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, head_dim):
        super().__init__()
        self.vit = ViTBackbone(num_layers, embed_dim, num_heads, head_dim)
        self.task_dynamic_modulation = TaskDynamicModulationLayer()
        
    def forward(self, x):
        features = self.vit(x)
        local_maps, global_vector = self.task_dynamic_modulation(features)
        return local_maps, global_vector

class NeRFModel(nn.Module):
    def __init__(self, pos_enc_dim, dir_enc_dim, density_branch_hidden, density_branch_layers, 
                 view_feature_dim, color_branch_hidden, color_branch_layers, spectral_n, 
                 spectral_mu, spectral_delta_sq, spectral_gain_init):
        super().__init__()
        # Density Branch: FC 63->192+ReLU, 4x FC 192->192+ReLU, FC 192->1
        layers = [nn.Linear(pos_enc_dim, density_branch_hidden), nn.ReLU()]
        for _ in range(density_branch_layers - 1):
            layers.extend([nn.Linear(density_branch_hidden, density_branch_hidden), nn.ReLU()])
        layers.append(nn.Linear(density_branch_hidden, 1))
        self.density_branch = nn.Sequential(*layers)
        
        # View Feature Branch: FC 192->128
        self.view_feature_branch = nn.Linear(density_branch_hidden, view_feature_dim)
        
        # Color Branch: FC 155->64+ReLU, FC 64->3
        color_input_dim = dir_enc_dim + view_feature_dim + spectral_n
        self.color_branch = nn.Sequential(
            nn.Linear(color_input_dim, color_branch_hidden),
            nn.ReLU(),
            nn.Linear(color_branch_hidden, 3)
        )
        
        # Spectral Gains
        self.spectral_gains = nn.Parameter(torch.ones(spectral_n) * spectral_gain_init)
        
    def forward(self, pos_enc, local_features, dir_enc, spectral_params):
        density_input = torch.cat([pos_enc, local_features], dim=-1)
        density = self.density_branch(density_input).squeeze(-1)
        view_feature = self.view_feature_branch(density_input)
        color_input = torch.cat([dir_enc, view_feature, spectral_params['g']], dim=-1)
        rgb = torch.sigmoid(self.color_branch(color_input))
        return density, rgb

class ConditionalDiffusionModel(nn.Module):
    def __init__(self, cond_dim):
        super().__init__()
        self.cond_encoder = nn.Linear(cond_dim, 768)
        self.unet = UNetModel()
        
    def forward(self, x, t, c):
        c_encoded = self.cond_encoder(c)
        noise_pred = self.unet(x, t, c_encoded)
        return noise_pred
    
    def q_sample(self, x_0, t, noise):
        alpha_t = 0.9
        return torch.sqrt(alpha_t) * x_0 + torch.sqrt(1 - alpha_t) * noise
    
    def predict_noise(self, x_t, t, c):
        return self(x_t, t, c)
    
    def sample(self, c, num_views):
        x_T = torch.randn(num_views, 3, 512, 512, device=c.device)
        for t in reversed(range(1000)):
            noise_pred = self.predict_noise(x_T, t, c)
            x_T = self.q_sample_reverse(x_T, t, noise_pred)
        return x_T
    
    def q_sample_reverse(self, x_t, t, noise_pred):
        alpha_t = 0.9
        return (x_t - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)

class ViTBackbone(nn.Module):
    """Standard Vision Transformer encoder. Evidence does not specify internal layers."""
    def __init__(self, num_layers, embed_dim, num_heads, head_dim):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class TaskDynamicModulationLayer(nn.Module):
    """Modulates features per task. Evidence does not specify internal architecture."""
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(768, 768)
    def forward(self, features):
        gate = torch.sigmoid(self.gate(features))
        local_maps = features * gate
        global_vector = features.mean(dim=1)
        return local_maps, global_vector

class UNetModel(nn.Module):
    """Standard U-Net for diffusion. Evidence does not specify internal architecture."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)
    def forward(self, x, t, c):
        return self.conv(x)

def positional_encoding(x, L):
    """Hierarchical positional encoding."""
    freq_bands = 2.0 ** torch.linspace(0, L, L, device=x.device)
    x_expanded = x.unsqueeze(-1) * freq_bands.unsqueeze(0)
    encoded = torch.cat([torch.sin(x_expanded), torch.cos(x_expanded)], dim=-1)
    return encoded.view(x.shape[0], -1)

def volume_rendering(z_vals, density, color):
    """Standard volume rendering. z_vals: (N_samples,), density: (N_rays*N_samples,), color: (N_rays*N_samples, 3)"""
    dists = z_vals[1:] - z_vals[:-1]
    alpha = 1.0 - torch.exp(-density * dists)
    transmittance = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha], dim=-1), dim=-1)[:, :-1]
    weights = alpha * transmittance
    rgb = torch.sum(weights.unsqueeze(-1) * color, dim=-2)
    return rgb, weights

def project_local_features(local_maps, points):
    """Projects local feature maps to 3D sampling points. Evidence does not specify projection method."""
    return local_maps.mean(dim=1)  # Placeholder: average pool spatial dims to match batch

def texture_loss(local_maps, gt): return torch.tensor(0.0)
def shape_loss(local_maps, gt): return torch.tensor(0.0)
def color_loss(local_maps, gt): return torch.tensor(0.0)
def depth_loss(local_maps, gt): return torch.tensor(0.0)
def get_real_view_rays(self, num_views): return []
```

## Operating characteristics
*   **Time Complexity:** Training involves both NeRF optimization and diffusion model training, which is computationally intensive [S1].
*   **Memory Complexity:** High, due to the large Transformer encoder (12 layers, 768 dims) and the diffusion model [S1]. Requires 24GB VRAM (RTX 4090) for training [S1].
*   **Measured Performance:**
    *   On Co3D dataset with 1 input viewpoint: PSNR improves by 2.4 dB over SparseFusion and 5.4 dB over PixelNeRF [S1].
    *   On Co3D dataset with 2 input viewpoints: PSNR reaches 35.0 dB, which is 1.4 dB higher than SparseFusion and 5.3 dB higher than PixelNeRF [S1].
    *   SSIM improves with more views, stabilizing after 2 views [S1].
    *   Chamfer distance decreases with more views, indicating better geometric consistency [S1].
*   **Strengths:** High accuracy and quality from single or few views; explicit modeling of local details and geometric consistency; spectral sensing for better color accuracy; diffusion model for robust pseudo-supervision [S1].
*   **Limitations:** Computationally expensive; requires careful tuning of task weights and diffusion parameters; performance gains diminish after 2 views [S1].
*   **When to use:** Sparse-view reconstruction of objects with complex details (e.g., toys) where high fidelity is required [S1].
*   **When not to use:** Real-time applications; scenes with dynamic content; when computational resources are limited [S1].

## Background
AS-NeRF was proposed by Lin et al. in 2023 [S1]. It addresses the limitations of existing methods like Transformer-based NeRF (which focus on feature extraction but lack local detail modeling) and SparseFusion (which relies on distillation and has limited reconstruction capability under sparse viewpoints) [S1]. The method is specifically designed for the Co3D Toys dataset, which contains 51 types of toy objects and ~88,000 images [S1].

## Sources
[S1] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26
