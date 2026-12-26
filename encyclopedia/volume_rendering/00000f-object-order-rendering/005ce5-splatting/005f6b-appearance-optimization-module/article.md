# Appearance Optimization Module

Also called: AppOpt, Appearance Refinement

## Overview
The Appearance Optimization Module is a learnable component that refines Gaussian splat colors using per-image embeddings and viewing directions, outputting a color offset added to the base splat colors [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Splat features, image IDs, viewing directions (computed as splat mean positions minus camera centers), and SH degree [S1, unofficial].
*   **Output:** A color offset vector that is added to the base splat colors [S1, unofficial].

**Data Structures:**
1.  **Per-Image Embeddings:** A learnable tensor `embeds` with dimension `cfg.app_embed_dim` [S1, unofficial].
2.  **Color Head:** A neural network mapping concatenated inputs to a 3D offset [S1, unofficial]. The final layer weights and biases are zero-initialized to ensure the initial appearance output is zero, avoiding bias in the first render [S1, unofficial].

**Parameters:**
*   `feature_dim`: Dimensionality of splat features; set to 32 if `cfg.app_opt` is enabled, otherwise `None` [S1, unofficial].
*   `cfg.app_embed_dim`: Dimensionality of per-image embeddings [S1, unofficial].
*   `cfg.app_opt_lr`: Base learning rate for appearance optimization [S1, unofficial].
*   `cfg.app_opt_reg`: Weight decay applied to the appearance optimizer [S1, unofficial].
*   `cfg.batch_size`: Batch size used for learning rate scaling [S1, unofficial].

**Steps:**
1.  Compute the color offset by passing splat features, image IDs, viewing directions, and SH degree to the module [S1, unofficial].
2.  Add the module output to the base splat colors: $\mathbf{c}_{\text{raw}} = \mathbf{c}_{\text{base}} + \Delta \mathbf{c}$ [S1, unofficial].
3.  Apply sigmoid activation to clamp colors to $[0, 1]$: $\mathbf{c}_{\text{final}} = \sigma(\mathbf{c}_{\text{raw}})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class AppearanceOptimizationModule(nn.Module):
    def __init__(self, feature_dim: int, embed_dim: int, n_images: int):
        super().__init__()
        self.feature_dim = feature_dim
        self.embed_dim = embed_dim
        
        # Per-image embeddings
        self.embeds = nn.Parameter(torch.randn(n_images, embed_dim))
        
        # Color Head: Maps concatenated inputs to 3D offset
        # Not given in the sources: exact hidden layer dimensions and activation functions [G]
        input_dim = feature_dim + embed_dim + 3 + 1  # features + embed + view_dir(3) + sh_degree(1)
        self.color_head = nn.Linear(input_dim, 3)
        
        # Zero-initialize the last layer to ensure initial output is zero [S1, unofficial]
        nn.init.zeros_(self.color_head.weight)
        nn.init.zeros_(self.color_head.bias)

    def forward(self, splat_features: torch.Tensor, image_ids: torch.Tensor, 
                viewing_dirs: torch.Tensor, sh_degree: int) -> torch.Tensor:
        # 1. Embedding Lookup
        embeddings = self.embeds[image_ids]
        
        # 2. Feature Concatenation
        # Encode SH degree as a scalar feature
        sh_feature = torch.full((splat_features.shape[0], 1), float(sh_degree), device=splat_features.device)
        
        # Concatenate: features, embedding, viewing dir, sh_degree
        combined = torch.cat([splat_features, embeddings, viewing_dirs, sh_feature], dim=-1)
        
        # 3. Offset Computation
        offset = self.color_head(combined)
        return offset

def apply_appearance_optimization(base_colors: torch.Tensor, app_module: AppearanceOptimizationModule, 
                                  splat_features: torch.Tensor, image_ids: torch.Tensor, 
                                  viewing_dirs: torch.Tensor, sh_degree: int) -> torch.Tensor:
    # 1. Compute color offset by passing splat features, image IDs, viewing directions, and SH degree to the module [S1, unofficial]
    offset = app_module(splat_features, image_ids, viewing_dirs, sh_degree)
    
    # 2. Add the module output to the base splat colors
    raw_colors = base_colors + offset
    
    # 3. Apply sigmoid activation to clamp colors to [0, 1]
    final_colors = torch.sigmoid(raw_colors)
    return final_colors
```

**Edge Cases and Pitfalls:**
*   **Initial Bias:** If the Color Head is not zero-initialized, the first render will be biased by the random initialization. The last layer weights and biases must be set to zero [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Optimization:** Uses two Adam optimizers. The embedding optimizer uses learning rate `cfg.app_opt_lr * \sqrt{\text{cfg.batch\_size}} * 10.0` with weight decay `cfg.app_opt_reg`. The color head optimizer uses learning rate `cfg.app_opt_lr * \sqrt{\text{cfg.batch\_size}}` [S1, unofficial].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
*   **Origin:** Not given in the sources.
*   **History and Development:** Not given in the sources.
*   **Usage:** Not given in the sources.

## Sources
[S1] llazzaroni/AugSplat, https://github.com/llazzaroni/AugSplat, fetched 2026-10-27 (unofficial)
