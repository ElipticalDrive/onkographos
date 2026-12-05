# Gaussian Splatting in Style


## Overview
Gaussian Splatting in Style (GSS) is a method for stylizing complex 3D scenes by learning a mapping between 3D Gaussian primitives and a queried style image, generating novel views conditioned on an input style while preserving geometric consistency [S1]. Unlike post-processing approaches that apply 2D stylization to rendered images, GSS predicts view-independent RGB colors for each Gaussian based on a style latent code, ensuring 3D consistency across arbitrary viewpoints [S1]. It distinguishes itself from siblings like [Anisotropic Reflective Spherical 3D Gaussian Splatting](17311-anisotropic-reflective-spherical-3d-gaussian-splatting.md) and [Spec-Gaussian](17362-spec-gaussian.md) by decoupling geometry optimization from appearance learning, allowing for dynamic style transfer without retraining the scene geometry [S1].

## How it works
GSS builds on [3D Gaussian Splatting](17310-3d-gaussian-splatting.md) by replacing the fixed color attribute with a learnable 3D Color module. The method operates in two phases: a geometry warm-up phase and a style transfer training phase.

### Inputs and Outputs
*   **Inputs:**
    *   Training views: Set of images $I_{gt}$ with corresponding camera poses.
    *   Style images: A dataset of diverse style images (e.g., from WikiArt) [S1].
    *   Scene representation: 3D Gaussians defined by mean position $\mu$, covariance $\Sigma$, opacity $\alpha$, and base attributes.
*   **Outputs:**
    *   Stylized novel views $I_{gen}$ conditioned on a specific style image.
    *   Optimized 3D Gaussian parameters (geometry) and 3D Color module weights.

### Data Structures
The core data structure remains the 3D Gaussian primitive, but the color attribute is replaced by a reference to the 3D Color module.

**3D Gaussian Primitive:**
*   $\mu \in \mathbb{R}^3$: Mean position.
*   $\Sigma \in \mathbb{R}^{3 \times 3}$: Covariance matrix (parameterized as rotation $R$ and scale $S$).
*   $\alpha \in [0, 1]$: Opacity.
*   *Note:* The standard spherical harmonic (SH) color coefficients are removed or ignored in favor of the 3D Color module output [S1].

**3D Color Module:**
*   **Input:** Concatenated tensor of Gaussian mean positions $\mu$ and style latent code $z_{style}$.
*   **Architecture:**
    1.  **Multi-Resolution Hash Grid (MHG):** Encodes $\mu$.
        *   Resolution: 16 levels.
        *   Feature vector length per level: 2.
        *   Hash grid mapping: $h(\mu) \rightarrow \mathbb{R}^{16 \times 2}$ [S1].
    2.  **Fully Connected (FC) Layer:** Encodes $z_{style}$.
        *   Input: Latent code from pretrained encoder.
        *   Output: Feature vector matching MHG dimensionality for concatenation.
    3.  **Concatenation:** $f_{concat} = \text{Concat}(h(\mu), f_{FC}(z_{style}))$.
    4.  **MLP:** Predicts RGB color.
        *   Structure: 2 fully connected layers.
        *   Neurons per layer: 64.
        *   Activation: ReLU (standard for MLPs, implied by [S1] context of standard MLP usage).
        *   Output: $\hat{c} \in \mathbb{R}^3$ (RGB color).

**2D Stylization Module (Guide Generator):**
*   **Encoder:** Pretrained VGG network [S1].
*   **Normalization:** Adaptive Instance Normalization (AdaIN) layer [S1].
*   **Decoder:** Convolutional decoder [S1].
*   **Input:** Style image $I_{style}$ and Ground Truth view $I_{gt}$.
*   **Output:** 2D stylized image $I_{style2d}$.

### Numbered Steps

1.  **Geometry Warm-up (First 3000 iterations):**
    *   Initialize 3D Gaussians using vanilla 3DGS [S1].
    *   Train the scene geometry ($\mu, \Sigma, \alpha$) using standard 3DGS loss functions on unstyled training views.
    *   The 3D Color module is not active or trained during this phase to establish geometric consistency [S1].

2.  **Style Encoding:**
    *   For each style image $I_{style}$, pass it through a pretrained image encoder to obtain a latent code $z_{style}$ [S1].

3.  **2D Guide Generation:**
    *   Pass the style image $I_{style}$ and the corresponding ground truth view $I_{gt}$ through the pretrained VGG encoder to extract features [S1].
    *   Apply AdaIN and the convolutional decoder to these features to generate the 2D stylized guide image $I_{style2d}$ [S1].

4.  **3D Color Prediction:**
    *   For each Gaussian $j$ in the scene:
        *   Retrieve mean position $\mu_j$.
        *   Retrieve style latent code $z_{style}$.
        *   Compute $f_{MHG}(\mu_j)$ using the Multi-Resolution Hash Grid.
        *   Compute $f_{FC}(z_{style})$ using the Fully Connected layer.
        *   Concatenate: $f_{concat} = \text{Concat}(f_{MHG}(\mu_j), f_{FC}(z_{style}))$.
        *   Pass $f_{concat}$ through the MLP to predict color $\hat{c}_j$ [S1].

5.  **Rendering:**
    *   Render the scene using the standard 3DGS alpha-compositing pipeline, using the predicted colors $\hat{c}_j$ instead of fixed colors or SH coefficients [S1].
    *   Output the generated stylized view $I_{gen}$ [S1].

6.  **Loss Calculation:**
    *   Compute the Guide Loss $L_g$ between the 2D guide $I_{style2d}$ and the rendered view $I_{gen}$ [S1]:
        $$ L_g = ||I_{style2d} - I_{gen}|| $$
    *   *Note:* The source specifies $L_g$ as the primary loss term. Standard 3DGS losses (L1, D-SSIM) are typically applied to $I_{gen}$ against $I_{gt}$ to preserve content, though the source explicitly highlights $L_g$ for style transfer [S1].

7.  **Optimization:**
    *   Update 3D Gaussian parameters and 3D Color module weights using the Adam optimizer [S1].
    *   Learning rate: $1e-4$ [S1].
    *   Total training iterations for the color module: 150,000 [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class MultiResolutionHashGrid(nn.Module):
    def __init__(self, num_levels=16, level_channels=2):
        super().__init__()
        self.num_levels = num_levels
        self.level_channels = level_channels
        # Initialize hash grid parameters (simplified representation)
        self.grids = nn.ParameterList([
            nn.Parameter(torch.randn(2**16, level_channels)) for _ in range(num_levels)
        ])
    
    def forward(self, positions):
        # positions: (N, 3)
        # Hash positions to grid indices and interpolate features
        # This is a conceptual implementation of the MHG lookup
        features = []
        for level in range(self.num_levels):
            # Hash function h maps position to index
            indices = hash_function(positions, level) 
            # Gather features from the grid
            grid_features = self.grids[level][indices]
            features.append(grid_features)
        return torch.cat(features, dim=-1) # (N, num_levels * level_channels)

class StyleEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Pretrained encoder (e.g., VGG-based or similar)
        # Returns latent code z
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            # ... deeper layers ...
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 256) # Example latent dim
        )
    
    def forward(self, style_image):
        return self.encoder(style_image)

class VGGFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # Pretrained VGG for feature extraction
        self.vgg = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # ... standard VGG layers ...
        )
    
    def forward(self, x):
        return self.vgg(x)

class AdaIN(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, content_feat, style_feat):
        # Compute mean and std of content and style features
        # Apply AdaIN normalization
        # Simplified: return normalized features
        return (content_feat - content_feat.mean()) / (content_feat.std() + 1e-5) * style_feat.std() + style_feat.mean()

class ConvDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Tanh() # Output RGB
        )
    
    def forward(self, x):
        return self.decoder(x)

class MLP(nn.Module):
    def __init__(self, input_dim=16*2 + 256, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dim, 3) # RGB output
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

class GaussianSplattingInStyle:
    def __init__(self, gaussians, style_images, gt_views):
        self.gaussians = gaussians # List of Gaussian objects with mu, sigma, alpha
        self.style_images = style_images
        self.gt_views = gt_views
        
        # Initialize modules
        self.mhg = MultiResolutionHashGrid(num_levels=16, level_channels=2)
        self.style_encoder = StyleEncoder()
        self.vgg_extractor = VGGFeatureExtractor()
        self.adain = AdaIN()
        self.conv_decoder = ConvDecoder()
        self.color_mlp = MLP()
        
        # Optimizer
        self.optimizer = optim.Adam(
            list(self.mhg.parameters()) + 
            list(self.color_mlp.parameters()),
            lr=1e-4
        )
        
        # Warm-up phase
        self.warmup_iterations = 3000
        self.style_training_iterations = 150000

    def render_gaussians(self, gaussians, camera_params):
        # Standard 3DGS rasterization and alpha compositing
        # Returns rendered image I_gen
        # Note: Colors are obtained from self.get_colors(gaussians)
        pass

    def get_colors(self, gaussians, style_latent):
        # Extract mean positions
        mu = torch.stack([g.mu for g in gaussians]) # (N, 3)
        
        # MHG encoding
        mu_features = self.mhg(mu) # (N, 32)
        
        # Style latent encoding (FC layer is part of MLP input prep)
        # In the source, latent codes are fed into an FC layer before concatenation
        # Assuming the FC layer is integrated into the MLP or a separate linear layer
        # For simplicity, we assume the MLP input includes the processed latent
        # The source says: "latent codes are fed into an FC layer before concatenating"
        # We will model this as a linear projection of the latent code
        style_latent_proj = nn.Linear(style_latent.shape[-1], 32) # Match MHG dim
        style_features = style_latent_proj(style_latent) # (N, 32) or (1, 32) broadcasted
        
        # Concatenate
        combined = torch.cat([mu_features, style_features], dim=-1) # (N, 64)
        
        # MLP prediction
        colors = self.color_mlp(combined) # (N, 3)
        return colors

    def generate_2d_guide(self, style_image, gt_view):
        # VGG feature extraction
        style_feat = self.vgg_extractor(style_image)
        gt_feat = self.vgg_extractor(gt_view)
        
        # AdaIN
        styled_feat = self.adain(gt_feat, style_feat)
        
        # Decoder
        guide_image = self.conv_decoder(styled_feat)
        return guide_image

    def train_warmup(self):
        # Train geometry only, no style module
        for i in range(self.warmup_iterations):
            # Standard 3DGS training loop
            # Minimize L1/SSIM between rendered view and GT view
            # Update mu, sigma, alpha
            pass

    def train_style(self):
        for i in range(self.style_training_iterations):
            # Select a style image and a GT view
            style_img = random.choice(self.style_images)
            gt_view = random.choice(self.gt_views)
            
            # Encode style
            style_latent = self.style_encoder(style_img)
            
            # Generate 2D guide
            guide_2d = self.generate_2d_guide(style_img, gt_view)
            
            # Get colors for all Gaussians
            colors = self.get_colors(self.gaussians, style_latent)
            
            # Render scene with new colors
            rendered_view = self.render_gaussians(self.gaussians, camera_params)
            
            # Compute Guide Loss
            loss = torch.norm(guide_2d - rendered_view)
            
            # Backpropagate
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def render_stylized_view(self, style_image, camera_params):
        # Inference: No training
        style_latent = self.style_encoder(style_image)
        colors = self.get_colors(self.gaussians, style_latent)
        # Temporarily assign colors to Gaussians or pass to renderer
        # Render and return
        return self.render_gaussians(self.gaussians, camera_params)
```

### Parameters
*   **MHG Resolution:** 16 levels [S1].
*   **MHG Feature Vector Length:** 2 per level [S1].
*   **MLP Layers:** 2 fully connected layers [S1].
*   **MLP Neurons:** 64 per layer [S1].
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** $1e-4$ [S1].
*   **Warm-up Iterations:** 3000 [S1].
*   **Style Training Iterations:** 150,000 [S1].
*   **Hardware:** Nvidia A4500 GPU [S1].

### Edge Cases and Pitfalls
*   **2D Stylization Insufficiency:** Simply applying 2D stylization (AdaIN) to rendered novel views (GS-Ada) results in lower 3D consistency metrics compared to dedicated methods like GSS [S1].
*   **Over-smoothing:** Methods like StylizedNeRF may produce high consistency scores due to blurring and over-smoothing, which hides detail loss [S1].
*   **Style Aggressiveness:** Methods like ARF may transfer style too aggressively, leading to loss of scene information and neglect of far-away objects [S1].
*   **Geometry Consistency:** The warm-up phase is critical; skipping it may result in poor geometric consistency [S1].

## Operating characteristics
*   **Time Complexity:** Training requires approximately 4 hours per scene on an Nvidia A4500 GPU [S1].
*   **Memory Complexity:** The MHG and MLP add memory overhead proportional to the number of Gaussians and the hash grid size. The source notes that scenes can have millions of Gaussians, necessitating the efficient MHG structure [S1].
*   **Rendering Performance:** GSS achieves an average of 157 FPS, approximately 4x faster than the second fastest method (LSNV at 40 FPS) [S1].
*   **Strengths:** High rendering speed, 3D consistency, ability to generalize to multiple styles without retraining geometry [S1].
*   **Limitations:** Requires a warm-up phase; style transfer is view-independent, which may limit certain view-dependent effects compared to neural radiance fields [S1].

## Background
Gaussian Splatting in Style (GSS) was introduced by A. Saroha et al. in a paper published in 2024 [S1]. It builds on the principles of 3D Gaussian Splatting [33, 38] and integrates concepts from neural style transfer, specifically AdaIN [27] and VGG-based feature extraction [72]. The method addresses the limitations of previous 3D stylization techniques like StylizedNeRF [28] and StyleRF [43], which suffer from blur or lack of consistency, and explicit methods like ARF [87] which are style-specific [S1].

## Sources
[S1] Gaussian Splatting in Style, https://doi.org/10.1007/978-3-031-85187-2_15, fetched 2026-10-26
