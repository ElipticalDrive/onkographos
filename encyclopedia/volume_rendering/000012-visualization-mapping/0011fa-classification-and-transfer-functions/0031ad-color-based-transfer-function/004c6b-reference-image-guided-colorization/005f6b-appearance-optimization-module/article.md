# Appearance Optimization Module

Also called: AppOpt, Appearance Refinement

## Overview
The Appearance Optimization Module is a learnable component that refines Gaussian splat colors by predicting per-image color offsets based on viewing geometry and image identity [S1, unofficial]. It outputs a color offset that is added to the base splat colors [S1, unofficial]. It differs from sibling methods by using differentiable optimization to learn image-specific embeddings and a color correction head rather than relying on pre-defined statistical mappings or histogram matching [G]. It builds on [Reference Image Guided Colorization](13231-reference-image-guided-colorization.md) [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Splat features with dimensionality `feature_dim` [S1, unofficial]. Image ID (integer index identifying the target view) [S1, unofficial]. Viewing direction vector $\mathbf{v}$, computed as the difference between the splat mean position and the camera center [S1, unofficial]. SH degree (scalar or vector) [S1, unofficial].
*   **Outputs:** A color offset vector $\Delta \mathbf{c}$ of size 3 (RGB) [S1, unofficial].

**Data Structures:**
*   **Embeddings:** A learnable tensor `embeds` storing per-image embedding vectors [S1, unofficial].
*   **Color Head:** A neural network module `color_head` that maps concatenated inputs to a 3-dimensional offset vector [S1, unofficial].

**Parameters:**
*   `feature_dim`: Dimensionality of input splat features. Set to 32 if `cfg.app_opt` is enabled, otherwise `None` [S1, unofficial].
*   `cfg.app_embed_dim`: Dimensionality of the per-image embedding vectors [S1, unofficial].
*   `cfg.app_opt_lr`: Base learning rate for the appearance optimizer. The actual learning rate is scaled by $\sqrt{\text{batch\_size}}$ for both embeddings and the color head, with an additional $\times 10.0$ multiplier applied to the embeddings in the reference implementation [S1, unofficial].
*   `cfg.app_opt_reg`: Weight decay applied to the appearance optimizer [S1, unofficial].

**Steps:**
1.  **Retrieve Embedding:** Look up the per-image embedding vector $\mathbf{e}$ from `embeds` using the image ID [S1, unofficial].
2.  **Compute Viewing Direction:** Calculate $\mathbf{v}$ as the difference between the splat mean position and the camera center [S1, unofficial].
3.  **Prepare Inputs:** Concatenate the splat features, $\mathbf{e}$, $\mathbf{v}$, and the SH degree into a single feature vector $\mathbf{x}$ [S1, unofficial].
4.  **Compute Offset:** Pass $\mathbf{x}$ through the `color_head` network to produce the raw color offset $\Delta \mathbf{c}_{\text{raw}}$ [S1, unofficial].
5.  **Apply Offset:** Add the computed offset to the base splat color $\mathbf{c}_{\text{base}}$:
    $$ \mathbf{c}_{\text{raw\_final}} = \mathbf{c}_{\text{base}} + \Delta \mathbf{c}_{\text{raw}} $$
6.  **Clamp Colors:** Apply a sigmoid activation function to clamp the final color to the range $[0, 1]$:
    $$ \mathbf{c}_{\text{final}} = \sigma(\mathbf{c}_{\text{raw\_final}}) $$
    where $\sigma(x) = \frac{1}{1 + e^{-x}}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

class AppearanceOptimizationModule(nn.Module):
    def __init__(self, feature_dim, app_embed_dim, n_images, cfg):
        super().__init__()
        self.feature_dim = feature_dim
        self.app_embed_dim = app_embed_dim
        # Learnable per-image embeddings
        self.embeds = nn.Parameter(torch.randn(n_images, app_embed_dim))
        # Color head: maps concatenated features to 3D color offset
        # Input dim = feature_dim + app_embed_dim + 3 (viewing dir) + 1 (SH degree)
        # Hidden layer dimensions are not specified in the sources [G]
        input_dim = feature_dim + app_embed_dim + 3 + 1
        self.color_head = nn.Linear(input_dim, 3)
        # Pitfall: Zero-initialize the last layer to ensure zero initial offset
        nn.init.zeros_(self.color_head.weight)
        nn.init.zeros_(self.color_head.bias)
        # Optimizer setup per reference implementation
        self.app_optimizers = [
            torch.optim.Adam(self.embeds.parameters(), lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size) * 10.0, weight_decay=cfg.app_opt_reg),
            torch.optim.Adam(self.color_head.parameters(), lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size))
        ]

    def forward(self, splat_features, image_ids, viewing_directions, sh_degree):
        # 1. Retrieve embeddings
        embeddings = self.embeds[image_ids]
        # 2. Prepare inputs
        # Expand SH degree to match batch dimension if necessary
        if sh_degree.dim() == 0:
            sh_degree = sh_degree.expand(splat_features.size(0))
        sh_degree = sh_degree.unsqueeze(1).float()
        x = torch.cat([splat_features, embeddings, viewing_directions, sh_degree], dim=-1)
        # 3. Compute offset
        delta_c_raw = self.color_head(x)
        return delta_c_raw

def apply_appearance_optimization(base_colors, module_output):
    # 4. Apply Offset
    raw_final = base_colors + module_output
    # 5. Clamp Colors
    final_colors = torch.sigmoid(raw_final)
    return final_colors
```

**Edge Cases and Pitfalls:**
*   **Initial Bias:** If the color head is not zero-initialized, the first render will have non-zero offsets, potentially biasing the optimization process [S1, unofficial].
*   **Precision:** The use of sigmoid activation ensures colors remain in $[0, 1]$, but gradients may vanish for extreme values [G].
*   **Boundary Conditions:** Viewing directions should be normalized if the network expects unit vectors, though the source does not explicitly state this [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Requires storing $N_{\text{images}} \times D_{\text{embed}}$ for embeddings and the parameters of the color head [G].
*   **Measured Performance:** Not given in the sources. [S1, unofficial]
*   **Scaling:** Embedding size scales with the number of views [G].
*   **Strengths:** Differentiable, allowing end-to-end optimization [G].
*   **Limitations:** Requires training and additional learnable parameters [G].
*   **When to use:** Not given in the sources. [S1, unofficial]
*   **When not:** Not given in the sources. [S1, unofficial]

## Background
The Appearance Optimization Module originates from the AugSplat repository [S1, unofficial]. It is designed to refine Gaussian splat colors using per-image embeddings and viewing directions [S1, unofficial].

## Sources
[S1] llazzaroni/AugSplat, https://github.com/llazzaroni/AugSplat, fetched 2026-10-27 (unofficial)
