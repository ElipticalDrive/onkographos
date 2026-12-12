# Unified Decompositional and Compositional NeRF

Also called: Joint decomposition and composition framework, Two-stage NeRF for joint decomposition and composition, UDC-NeRF, Unifed decompositional and compositional NeRF

## Overview
Unified Decompositional and Compositional NeRF (UDC-NeRF) is a framework for joint scene decomposition and composition that learns disentangled object-level and scene-level implicit representations to enable both novel view synthesis and semantic scene editing [S1]. Unlike sibling methods such as [ObjectNeRF](12006-object-neRF.md) which maintain separate networks for global and local branches without modeling their interactions, UDC-NeRF unites these tasks in a single pipeline where a coarse global field guides the sampling for fine-grained local decomposition [S1]. It addresses the ambiguity of occluded background regions through 2D inpainting pseudo-supervision and enforces exclusive object activation via 3D one-hot density regularization [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ multi-view posed images $\{x_i, i \in [1, N]\}$ and their corresponding instance semantic masks $\{s_{ij}, i \in [1, N], j \in [1, K+1]\}$ for a static scene [S1]. $K$ is the number of object instances; the background is treated as an additional instance with index 1 [S1].
*   **Outputs:** A composited radiance field $(c_{comp}, \sigma_{comp})$ for novel view synthesis, and individual object radiance fields $(c^k_{object}, \sigma^k_{object})$ for editing [S1].

**Data Structures:**
*   **Shared Backbone:** A 4-layer Multi-Layer Perceptron (MLP) [S1].
    *   Input: 3D point coordinate $p=(x,y,z)$ and view direction $d$ [S1].
    *   Output: Generic implicit scene feature vector $f$ with dimension 256 [S1].
    *   Positional Encoding: 10 levels for coordinates, 4 levels for ray directions [S1].
*   **Guidance Head:** Several MLPs following the backbone [S1].
    *   Output: Global guidance color $c_{guidance}$ and density $\sigma_{guidance}$ [S1].
*   **Object/Background Heads:** Separate 3-layer MLPs [S1].
    *   Input: Feature $f$ concatenated with learnable object codes (one per instance) [S1].
    *   Output: Color $c^i_{object}$ and density $\sigma^i_{object}$ for instance $i$ [S1].
*   **Learnable Codes:** A set of vectors, one for each of the $K$ objects and the background [S1].

**Algorithm Steps:**

1.  **Coarse Stage (Guidance):**
    *   Sample points along camera rays.
    *   Pass points and directions through the Shared Backbone to get $f$.
    *   Pass $f$ through the Guidance Head to predict $c_{guidance}$ and $\sigma_{guidance}$ [S1].
    *   Use the distribution of $\sigma_{guidance}$ to guide point sampling for the Fine Stage (coarse-to-fine sampling) [S1].

2.  **Fine Stage (Decomposition):**
    *   For each sampled point $p$ and direction $d$, compute generic feature $f$ using the Shared Backbone [S1].
    *   For each instance $i \in \{1, \dots, K+1\}$ (where 1 is background):
        *   Concatenate $f$ with the learnable code for instance $i$.
        *   Pass the concatenation to the corresponding Head (Background Head for $i=1$, Object Head for $i>1$) [S1].
        *   Predict local color $c^i_{object}$ and density $\sigma^i_{object}$ [S1].
    *   Apply ReLU to $\sigma^i_{object}$ to ensure positivity during rendering [S1].

3.  **Composition Module:**
    *   **Gumbel-Softmax Activation:** Calculate soft probability $p_i$ for each instance $i$ to determine which branch is active [S1]:
        $$ p_i = \frac{\exp((\sigma^i_{object} + g_i)/\tau)}{\sum_j \exp((\sigma^j_{object} + g_j)/\tau)} $$
        where $g_i$ are i.i.d. samples from Gumbel(0,1) and temperature $\tau = 0.1$ [S1].
    *   **One-Hot Weights:** Compute composition weights $M_{obj}$ using a stop-gradient operation to allow backpropagation through $P$ while enforcing one-hot selection [S1]:
        $$ M_{obj} = f_h(\arg\max[g_i + \log \sigma^i_{object}]) - f_{sp}(P) + P $$
        where $f_h$ is the one-hot function and $f_{sp}$ is the stop-gradient operator [S1].
    *   **Composited Radiance:** Combine the local fields using the weights:
        $$ c_{comp} = \sum_{i=1}^{K+1} M_{obj}^i c^i_{object}, \quad \sigma_{comp} = \sum_{i=1}^{K+1} M_{obj}^i \sigma^i_{object} $$
        [S1].

4.  **Residual Composition:**
    *   Combine the composited radiance $(c_{comp}, \sigma_{comp})$ with the coarse guidance residual $(c_{guidance}, \sigma_{guidance})$ using point-wise average pooling [S1]:
        $$ c_{final} = \text{AvgPool}(c_{comp}, c_{guidance}), \quad \sigma_{final} = \text{AvgPool}(\sigma_{comp}, \sigma_{guidance}) $$
        [S1].
    *   Render final image using standard volume rendering with $(c_{final}, \sigma_{final})$ [S1].

**Loss Functions:**

1.  **3D One-Hot Density Regularization:**
    *   Define binary occupancy mask $M_c$ for points where foreground objects (indices $2 \dots K+1$) have the largest density:
        $$ M_c = [\arg\max([\sigma^2_{object}, \dots, \sigma^{K+1}_{object})] > 1] $$
        [S1].
    *   Regularize the background density ($i=1$) at these points to be near zero:
        $$ L_{one-hot} = M_c \|\sigma^1_{object} - \sigma_0\|^2_2 $$
        where $\sigma_0 = -0.01$ [S1].

2.  **2D In-Painting Pseudo Supervision:**
    *   Identify uncertain background regions $M^1_b(r)$ (occluded by foreground objects) using a pre-trained Lama inpainting model to generate pseudo-color $C^1_{pseudo}(r)$ [S1].
    *   Compute loss for background pixels:
        $$ L_{color\_pseudo} = M^1_b(r) \|\hat{C}^1_{object}(r) - C^1_{pseudo}(r)\|^2_2 $$
        where $M^1_b(r)$ is a spatial weight map (value 0.05 for uncertain regions) [S1].

3.  **Object Consistency Loss:**
    *   Render intermediate local object color $\hat{C}^k_{object}(r)$ and opacity $\hat{O}^k_{object}(r)$ for each instance $k$:
        $$ \hat{C}^k_{object}(r) = \sum_{i=1}^N T^k_i (1 - \exp(-\sigma^k_{object} \delta_i)) c^k_{object} $$
        $$ \hat{O}^k_{object}(r) = \sum_{i=1}^N T^k_i (1 - \exp(-\sigma^k_{object} \delta_i)) $$
        $$ T^k_i = \exp(-\sum_{j=1}^{i-1} \sigma^k_{object} \delta_j) $$
        [S1].
    *   Apply color and opacity losses weighted by semantic masks $M_o(r)^k$ (object) and $M_b(r)^1$ (background):
        $$ L_{object} = \sum_{k=1}^{K+1} M_o(r)^k \|\hat{C}^k_{object}(r) - C(r)\|^2_2 + \lambda_b M_b(r)^1 \|\hat{O}^1_{object}(r) - M_o(r)^1\|^2_2 $$
        [S1].

4.  **Composition Loss:**
    *   Standard color loss $L_{comp}$ on the final rendered pixels [S1].

5.  **Overall Loss:**
    $$ L_{overall} = L_{comp} + \lambda_1 L_{object} + \lambda_2 L_{color\_pseudo} + \lambda_3 L_{one-hot} $$
    where $\lambda_1, \lambda_2, \lambda_3$ are balancing weights [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class UDCNeRF:
    def __init__(self, num_objects, hidden_dim=256):
        # Shared Backbone: 4-layer MLP
        self.backbone = nn.Sequential(
            nn.Linear(hidden_dim + 15, hidden_dim), # 15 = 3 coords + 3 dir * 4 enc levels? 
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Guidance Head: 3-layer MLP
        self.guidance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4) # 3 color + 1 density
        )
        
        # Object/Background Heads: Separate 3-layer MLPs
        # Input: hidden_dim + code_dim
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim + 256, hidden_dim), # Assuming code dim 256
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 4) # 3 color + 1 density
            ) for _ in range(num_objects + 1) # Index 0 is background
        ])
        
        # Learnable object codes
        self.codes = nn.Parameter(torch.randn(num_objects + 1, 256))
        
        # Hyperparameters
        self.tau = 0.1
        self.sigma_0 = -0.01
        self.lambda_b = 1.0 # From L_object formula

    def positional_encoding(self, x, num_levels=10):
        # Standard NeRF PE implementation
        # Returns concatenated sin/cos frequencies
        pass

    def forward(self, rays_o, rays_d, semantic_masks, pseudo_colors=None, pseudo_masks=None):
        # rays_o: [N_rays, 3], rays_d: [N_rays, 3]
        # semantic_masks: [N_rays, K+1] (one-hot or soft masks per ray point? 
        # Note: Source uses 2D spatial masks M_o(r) for loss, implying ray-level aggregation)
        
        # 1. Coarse Stage
        # Sample coarse points (implementation of coarse-to-fine sampling omitted for brevity)
        # Assume we have coarse points p_coarse, dirs d_coarse
        p_coarse_enc = self.positional_encoding(p_coarse, levels=10)
        d_coarse_enc = self.positional_encoding(d_coarse, levels=4)
        f_coarse = self.backbone(torch.cat([p_coarse_enc, d_coarse_enc], dim=-1))
        guidance_out = self.guidance_head(f_coarse)
        c_guidance = guidance_out[:, :3]
        sigma_guidance = F.relu(guidance_out[:, 3:])
        
        # Use sigma_guidance to sample fine points (standard NeRF sampling)
        # Assume we have fine points p_fine, dirs d_fine
        p_fine_enc = self.positional_encoding(p_fine, levels=10)
        d_fine_enc = self.positional_encoding(d_fine, levels=4)
        f_fine = self.backbone(torch.cat([p_fine_enc, d_fine_enc], dim=-1))
        
        # 2. Fine Stage Decomposition
        local_colors = []
        local_densities = []
        
        for i in range(len(self.heads)):
            code = self.codes[i]
            # Broadcast code to batch size
            code_batch = code.unsqueeze(0).expand(f_fine.size(0), -1)
            head_input = torch.cat([f_fine, code_batch], dim=-1)
            head_out = self.heads[i](head_input)
            c_obj = head_out[:, :3]
            sigma_obj = F.relu(head_out[:, 3:])
            local_colors.append(c_obj)
            local_densities.append(sigma_obj)
            
        local_colors = torch.stack(local_colors, dim=1) # [N_rays, K+1, 3]
        local_densities = torch.stack(local_densities, dim=1) # [N_rays, K+1, N_samples]
        
        # 3. Composition
        # Gumbel-Softmax
        # Add noise for Gumbel distribution
        noise = torch.distributions.gumbel.Gumbel(0, 1).sample(local_densities.shape).to(local_densities.device)
        # Soft probability
        logits = local_densities + noise
        soft_probs = F.softmax(logits / self.tau, dim=1) # [N_rays, K+1, N_samples]
        
        # One-hot weights
        # argmax on (log sigma + gumbel)
        # Note: source uses argmax[g_i + log sigma]. Since we added noise to sigma for softmax,
        # we need to be careful. Source Eq 6: fh(argmax[g_i + log sigma]) - fsp(P) + P
        # Let's compute argmax indices
        # We need g_i for argmax. Re-sample or use same noise? Source implies same g_i.
        # log sigma might be -inf if sigma is 0. Add epsilon.
        log_sigma = torch.log(local_densities + 1e-6)
        argmax_indices = torch.argmax(log_sigma + noise, dim=1, keepdim=True) # [N_rays, 1, N_samples]
        
        one_hot_mask = F.one_hot(argmax_indices.squeeze(1), num_classes=len(self.heads)).float() # [N_rays, K+1, N_samples]
        
        # Stop gradient on soft_probs for the subtraction term
        M_obj = one_hot_mask - soft_probs.detach() + soft_probs
        
        # Composited radiance
        # local_colors: [N_rays, K+1, N_samples, 3]
        # M_obj: [N_rays, K+1, N_samples]
        # Need to expand M_obj for color
        M_obj_color = M_obj.unsqueeze(-1).expand_as(local_colors)
        
        c_comp = torch.sum(M_obj_color * local_colors, dim=1) # [N_rays, N_samples, 3]
        sigma_comp = torch.sum(M_obj * local_densities, dim=1) # [N_rays, N_samples]
        
        # 4. Residual Composition
        # Average pooling on color and density
        # Note: sigma_guidance and c_guidance must be sampled at same points as fine stage
        c_final = (c_comp + c_guidance) / 2.0
        sigma_final = (sigma_comp + sigma_guidance) / 2.0
        
        # Render
        # Standard volume rendering
        # T_i = exp(-sum_{j<i} sigma * delta)
        # C = sum T_i * (1 - exp(-sigma_i * delta_i)) * c_i
        pass

    def compute_loss(self, c_final, sigma_final, rays_o, rays_d, gt_colors, semantic_masks, pseudo_colors, pseudo_masks):
        # L_comp
        L_comp = F.mse_loss(c_final, gt_colors)
        
        # L_object
        # Render intermediate local objects
        # ... (rendering logic for each k) ...
        # L_object = sum_k M_o(r)^k || C_hat^k - C ||^2 + lambda_b M_b(r)^1 || O_hat^1 - M_o(r)^1 ||^2
        # Note: M_o(r)^k is 2D mask. Need to map ray indices to pixel indices.
        # Assuming ray indices correspond to pixels for simplicity in this snippet
        L_object = 0.0
        for k in range(len(self.heads)):
            # Render C_hat^k, O_hat^k
            # ...
            # Mask application
            mask_k = semantic_masks[:, k] # [N_rays]
            if k == 0: # Background
                # Opacity loss term
                # L_obj += lambda_b * mask_b * || O_hat^1 - M_o^1 ||^2
                pass
            else:
                # Color loss term
                # L_obj += mask_k * || C_hat^k - C ||^2
                pass
        
        # L_color_pseudo
        # L_color_pseudo = M_b^1(r) || C_hat^1 - C_pseudo ||^2
        L_color_pseudo = 0.0
        if pseudo_colors is not None:
            # Render C_hat^1
            # ...
            mask_b = pseudo_masks[:, 0] # Background pseudo mask
            L_color_pseudo = torch.mean(mask_b * (C_hat_1 - pseudo_colors)**2)
            
        # L_one_hot
        # M_c = [argmax(sigma_2...sigma_K+1) > 1]
        # L_one_hot = M_c * || sigma_1 - sigma_0 ||^2
        sigma_objs = torch.stack([local_densities[:, i] for i in range(1, len(self.heads))], dim=1) # [N_rays, K, N_samples]
        max_sigma_fg = torch.max(sigma_objs, dim=1).values # [N_rays, N_samples]
        sigma_bg = local_densities[:, 0] # [N_rays, N_samples]
        
        # Argmax > 1 check: if max_fg > sigma_bg? 
        # Source: argmax([sigma^1...sigma^K+1]) > 1. 
        # This means the index of max density is NOT 1 (background).
        # So if max is from objects, M_c = 1.
        # We can check if sigma_bg is NOT the max.
        # Or simpler: M_c = 1 if sigma_bg < max(sigma_fg)
        M_c = (sigma_bg < max_sigma_fg).float()
        
        L_one_hot = torch.mean(M_c * (sigma_bg - self.sigma_0)**2)
        
        L_overall = L_comp + 1.0 * L_object + 1.0 * L_color_pseudo + 1.0 * L_one_hot # Weights lambda_1,2,3 assumed 1 for example
        return L_overall
```

## Operating characteristics
*   **Time Complexity:** Two-stage rendering increases computational overhead compared to single-stage NeRF due to the guidance head and multiple object heads [S1].
*   **Memory Complexity:** Requires storing $K+1$ sets of radiance field parameters (heads) and $K+1$ learnable codes [S1].
*   **Strengths:** Enables joint novel view synthesis and semantic editing (removal, addition, duplication, rotation) in a unified pipeline [S1]. Handles occluded background regions better than methods without inpainting supervision [S1].
*   **Limitations:** Relies on semantic masks for supervision [S1]. Performance depends on the quality of the pre-trained inpainting model (Lama) for pseudo-supervision [S1].
*   **When to use:** When both high-fidelity novel view synthesis and semantic object-level editing are required [S1].
*   **When not to use:** If only novel view synthesis is needed, simpler methods like [NeRF](10000-nerf.md) are more efficient. If semantic masks are unavailable, unsupervised methods like [Fig-NeRF](12006-fig-nerf.md) might be preferred.

## Background
UDC-NeRF was proposed in 2023 by the authors of "Learning Unified Decompositional and Compositional NeRF for Editable Novel View Synthesis" [S1]. It addresses the limitations of [ObjectNeRF](12006-object-neRF.md), which learns separate networks for global and local branches without modeling their interactions [S1]. The method builds on the principles of [Object Decomposition and Composition](14518-object-decomposition-and-composition.md) by unifying decomposition and composition into a single optimization framework [S1].

## Sources
[S1] Learning Unified Decompositional and Compositional NeRF for Editable Novel View Synthesis, https://arxiv.org/abs/2308.02840v1, fetched 2026-10-26
