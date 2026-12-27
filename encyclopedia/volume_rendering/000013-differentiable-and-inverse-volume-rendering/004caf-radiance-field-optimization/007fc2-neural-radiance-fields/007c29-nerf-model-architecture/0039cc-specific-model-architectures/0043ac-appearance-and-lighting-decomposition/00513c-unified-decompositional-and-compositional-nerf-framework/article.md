# Unified Decompositional and Compositional NeRF Framework

## Overview
This method disentangles foreground objects from background environments in a radiance field to enable editable novel view synthesis [S1]. It sets itself apart from sibling methods like [DE-NeRF](8677-de-nerf.md) and [Ref-NeRF](10843-ref-nerf.md) by jointly optimizing separate background and object radiance fields within a unified framework, using 3D one-hot density regularization and Gumbel-Softmax activation to prevent background collapse, while employing residual radiance composition for fine-stage refinement [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera poses, image observations, and ray origins/directions [S1].
*   **Outputs:** Composited novel view images and decomposed background and object radiance fields [S1].

**Data Structures:**
The model consists of a shared backbone and three heads, all implemented as Multi-Layer Perceptrons (MLPs) [S1].
1.  **Shared Backbone:** A 4-layer MLP. Input: encoded position $\gamma(\mathbf{x})$ and encoded direction $\gamma(\mathbf{d})$. Output: a generic implicit scene feature vector $\mathbf{f}$ of dimension 256 [S1].
2.  **Background Head:** A 3-layer MLP. Input: $\mathbf{f}$. Output: density and color predictions for the background radiance field [S1].
3.  **Object Head:** A 3-layer MLP. Input: $\mathbf{f}$. Output: density and color predictions for the object radiance field [S1].
4.  **Guidance Head:** A 3-layer MLP. Input: $\mathbf{f}$. Output: density and color predictions for the guidance radiance field [S1]. Used for coarse sampling guidance in the fine stage [S1].
The one-hot regularization and activation module contains no learnable parameters [S1].

**Positional Encoding:**
Coordinates $\mathbf{x}$ are encoded with 10 frequency levels. Ray directions $\mathbf{d}$ are encoded with 4 frequency levels [S1].

**Algorithm Steps:**
1.  **Coarse Stage:**
    *   Sample points $\mathbf{x}_i$ along rays [G].
    *   Compute features $\mathbf{f}_i$ via the Shared Backbone [S1].
    *   Predict background and object density and color values via their respective heads [S1].
    *   Compute Gumbel-Softmax weights $w_i$ based on density uncertainty (see Formulas) [S1].
    *   Composite density $\sigma_i = w_i \sigma_{b,i} + (1-w_i) \sigma_{o,i}$ and color $\mathbf{c}_i = w_i \mathbf{c}_{b,i} + (1-w_i) \mathbf{c}_{o,i}$ [S1].
    *   Render coarse image using standard volumetric rendering [G].
    *   Apply 3D one-hot density regularization loss on background density to constrain uncertain regions [S1].
    *   Apply 2D in-painting pseudo supervision on the background field [S1].
2.  **Fine Stage:**
    *   Use the Guidance Head to predict guidance density and color for coarse sampling guidance [S1].
    *   Sample additional points based on guidance [S1].
    *   Re-predict background and object density and color values [S1].
    *   Composite using Gumbel-Softmax weights [S1].
    *   **Residual Composition:** The guidance radiance field is merged as residual information during the fine stage to refine the output [S1].

**Formulas:**
*   **Gumbel-Softmax Activation:**
    To prevent the background from collapsing to black when directly adding fields, Gumbel-Softmax is used to produce one-hot weights $w$ [S1].
    $$
    w = \text{Softmax}\left(\frac{\text{logit} + \mathbf{g}}{\tau}\right)
    $$
    where $\mathbf{g}$ is Gumbel noise, $\tau$ is temperature, and logit derives from density uncertainty [S1]. The exact logit formulation is not specified in the source [S1]. The composited values are:
    $$
    \sigma = w \sigma_b + (1-w) \sigma_o
    $$
    $$
    \mathbf{c} = w \mathbf{c}_b + (1-w) \mathbf{c}_o
    $$
*   **Volumetric Rendering:**
    $$
    C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
    $$ [G].

**Parameters:**
*   Backbone layers: 4.
*   Head layers: 3.
*   Feature dimension: 256.
*   Positional encoding levels: 10 for coordinates, 4 for directions.
*   Training: End-to-end from scratch. No voxel feature initialization or geometric initialization [S1].

**Pitfalls:**
*   **Background Collapse:** Directly adding local object/background radiance fields without Gumbel-Softmax weights causes the background field to collapse to all black [S1].
*   **Extrapolation Failure:** Disabling 2D in-painting pseudo supervision significantly degrades extrapolation capability in 3D regions occupied by foreground objects [S1].
*   **Quality Degradation:** Removing residual radiance composition degrades both overall qualitative metrics and background decomposition quality [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def positional_encoding(x, num_frequencies):
    """Standard positional encoding with sinusoidal functions."""
    freq_bands = 2.0 ** torch.linspace(0, num_frequencies - 1, num_frequencies).to(x.device)
    x_expanded = x.unsqueeze(-1) * freq_bands.unsqueeze(0)
    encoded = torch.cat([torch.sin(x_expanded), torch.cos(x_expanded)], dim=-1)
    return encoded.view(*x.shape[:-1], -1)

def gumbel_softmax(logits, tau=1.0, hard=False):
    """Gumbel-Softmax sampling for one-hot weights."""
    gumbels = -torch.empty_like(logits).exponential_().log()
    gumbels = (logits + gumbels) / tau
    y_soft = F.softmax(gumbels, dim=-1)
    if hard:
        index = y_soft.max(-1, keepdim=True)[1]
        y_hard = torch.zeros_like(logits).scatter_(-1, index, 1.0)
        return y_hard - y_soft.detach() + y_soft
    return y_soft

def volumetric_render(x, d, sigma, color):
    """Iterative volumetric rendering along rays."""
    # Correct delta calculation: distance between consecutive samples along the ray
    deltas = torch.norm(x[:, 1:] - x[:, :-1], dim=-1, keepdim=True)
    # Append a large value for the last segment
    deltas = torch.cat([deltas, torch.full((deltas.shape[0], 1, 1), 1e10, device=x.device)], dim=1)
    # Project deltas onto ray direction to get scalar step sizes
    deltas = torch.sum(deltas * d.unsqueeze(1), dim=-1, keepdim=True)
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha[:, :-1]], dim=1), dim=1)
    weights = T * alpha
    color_out = torch.sum(weights.unsqueeze(-1) * color, dim=1)
    return color_out

class SharedBackbone(nn.Module):
    def __init__(self, in_dim=256, out_dim=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.ReLU(),
            nn.Linear(out_dim, out_dim), nn.ReLU(),
            nn.Linear(out_dim, out_dim), nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )
    def forward(self, x_enc, d_enc):
        input_feat = torch.cat([x_enc, d_enc], dim=-1)
        return self.layers(input_feat)

class Head(nn.Module):
    def __init__(self, in_dim=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256)
        )
        self.color_layer = nn.Linear(256, 3)
        self.density_layer = nn.Linear(256, 1)
    def forward(self, features):
        h = self.layers(features)
        return self.color_layer(h), self.density_layer(h)

class UnifiedDecompositionalNeRF(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SharedBackbone()
        self.bg_head = Head()
        self.obj_head = Head()
        self.guidance_head = Head()

    def forward(self, x, d, samples_per_ray=64, fine_samples_per_ray=48):
        x_enc = positional_encoding(x, num_frequencies=10)
        d_enc = positional_encoding(d, num_frequencies=4)

        # Coarse Stage
        features = self.backbone(x_enc, d_enc)
        c_bg, s_bg = self.bg_head(features)
        c_obj, s_obj = self.obj_head(features)

        # Logit formulation for Gumbel-Softmax not specified in source [S1]
        logits = s_bg - s_obj
        w = gumbel_softmax(logits, tau=1.0, hard=False)

        s_coarse = w * s_bg + (1 - w) * s_obj
        c_coarse = w * c_bg + (1 - w) * c_obj

        color_coarse = volumetric_render(x, d, s_coarse, c_coarse)

        # Fine Stage
        c_guide, s_guide = self.guidance_head(features)

        # Resampling based on guidance is not fully specified in the source [S1].
        x_fine = x
        x_enc_fine = positional_encoding(x_fine, num_frequencies=10)

        features_fine = self.backbone(x_enc_fine, d_enc)
        c_bg_fine, s_bg_fine = self.bg_head(features_fine)
        c_obj_fine, s_obj_fine = self.obj_head(features_fine)

        w_fine = gumbel_softmax(s_bg_fine - s_obj_fine, tau=1.0, hard=False)
        s_fine = w_fine * s_bg_fine + (1 - w_fine) * s_obj_fine
        c_fine = w_fine * c_bg_fine + (1 - w_fine) * c_obj_fine

        # Residual Composition: Guidance field merged as residual information [S1]
        # Exact residual merging formula is not specified in the source [S1].
        c_final = c_fine + c_guide

        color_fine = volumetric_render(x_fine, d, s_fine, c_final)

        return color_coarse, color_fine, s_bg, s_obj
```

## Operating characteristics
*   **Complexity:** Time complexity is dominated by the MLP evaluations for the backbone and three heads per sample. Memory complexity is low as it uses MLPs rather than voxel grids, avoiding the initialization overhead mentioned in the source [S1].
*   **Performance:** On the ScanNet dataset, the method achieves higher PSNR and SSIM than ObjectNeRF and ObjectSDF (e.g., 26.1349 PSNR vs 25.2640 for ObjectNeRF) [S1].
*   **Strengths:** Effective scene decomposition; prevents background collapse; good extrapolation capability with in-painting supervision [S1].
*   **Limitations:** Requires careful tuning of Gumbel-Softmax temperature; ablation shows significant quality drop if residual composition or in-painting supervision is removed [S1].
*   **When to use:** When explicit background/foreground separation is required for novel view synthesis [S1].
*   **When not to use:** When decomposition is unnecessary or geometric initialization is preferred [S1].

## Background
The method was introduced in "Learning Unified Decompositional and Compositional NeRF for Editable Novel View Synthesis" [S1]. It addresses limitations in prior works like ObjectNeRF [37] and ObjectSDF [35] by providing a unified framework that avoids voxel feature initialization [S1].

## Sources
[S1] Learning Unified Decompositional and Compositional NeRF for Editable Novel View Synthesis, https://arxiv.org/abs/2308.02840v1, fetched 2026-10-26
