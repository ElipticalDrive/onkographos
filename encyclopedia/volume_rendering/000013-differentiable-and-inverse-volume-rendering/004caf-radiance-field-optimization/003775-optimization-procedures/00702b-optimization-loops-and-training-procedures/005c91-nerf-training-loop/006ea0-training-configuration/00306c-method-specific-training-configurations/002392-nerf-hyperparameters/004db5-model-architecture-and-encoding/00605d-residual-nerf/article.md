# Residual-NeRF

Also called: Residual-NeRF-S (ablation variant)

## Overview
Residual-NeRF is a method for improving depth perception and training speed for transparent objects in mostly static scenes by leveraging a static scene prior [S1]. It solves the problem of inaccurate depth estimation for transparent objects, where standard volume rendering fails due to multiple surfaces radiating light along a ray [S1]. Unlike methods that require pre-defined spatial areas or fusion techniques (e.g., Block-NeRF, NeRFusion), Residual-NeRF uses a learned Mixnet to adaptively blend a pre-trained background NeRF and a residual NeRF at every point in space without spatial partitioning [S1].

## How it works
Residual-NeRF consists of three neural networks: a Background NeRF ($\Phi_{bg}$), a Residual NeRF ($\Phi_{res}$), and a Mixnet ($\Phi_{mix}$) [S1]. The method operates in two distinct training phases followed by a rendering phase [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Training images without transparent objects ($I_{bg}$) for $\Phi_{bg}$ [S1].
    *   Training images with transparent objects ($I_{res}$) for $\Phi_{res}$ and $\Phi_{mix}$ [S1].
    *   Ray parameters: origin, direction, and sampled points along the ray defined by position $\mathbf{x} = (x, y, z)$ and view direction $(\theta, \phi)$ [S1].
*   **Outputs:**
    *   $\Phi_{bg}$: Background density $\sigma_{bg}$ and pre-activation color $\mathbf{c}'_{bg}$ [S1].
    *   $\Phi_{res}$: Residual density $\sigma_{res}$ and pre-activation color $\mathbf{c}'_{res}$ [S1].
    *   $\Phi_{mix}$: Mixing weight $\beta \in [0, 1]$ [S1].
    *   Final rendered color $\hat{C}(r)$ and depth $\hat{D}(r)$ [S1].

### Data Structures and Layout
The architecture relies on three Multi-Layer Perceptrons (MLPs) [S1]:
1.  **Background NeRF ($\Phi_{bg}$):** Takes encoded position and view direction as input. Outputs $\sigma_{bg}$ and $\mathbf{c}'_{bg}$ [S1].
2.  **Residual NeRF ($\Phi_{res}$):** Takes encoded position and view direction as input. Outputs $\sigma_{res}$ and $\mathbf{c}'_{res}$ [S1].
3.  **Mixnet ($\Phi_{mix}$):** Takes encoded position as input. Outputs scalar $\beta$ [S1].

The implementation uses Torch-NGP, which employs a multi-resolution hash grid for encoding [S1]. The positional encoding $h(\cdot)$ maps coordinates to a high-dimensional feature space [S1].

### Numbered Steps

**Phase 1: Background Prior Learning**
1.  Train $\Phi_{bg}$ using images $I_{bg}$ of the scene without transparent objects [S1].
2.  Freeze $\Phi_{bg}$ weights for subsequent phases [S1].

**Phase 2: Residual and Mixnet Learning**
3.  Train $\Phi_{res}$ and $\Phi_{mix}$ using images $I_{res}$ of the scene with transparent objects [S1].
4.  During training, $\Phi_{bg}$ is not updated [S1].

**Phase 3: Rendering**
5.  For a query ray $r$, sample $N$ points along the ray [S1].
6.  For each point $i$, query $\Phi_{bg}$ and $\Phi_{res}$ to obtain $\sigma_{bg,i}, \mathbf{c}'_{bg,i}$ and $\sigma_{res,i}, \mathbf{c}'_{res,i}$ [S1].
7.  Query $\Phi_{mix}$ using the encoded position of point $i$ to obtain mixing weight $\beta_i$ [S1].
8.  Compute combined density $\sigma_{comb,i}$ and combined pre-activation color $\mathbf{c}'_{comb,i}$ using Equations 5 and 6 [S1].
9.  Compute accumulated transmittance $T_i$ [S1].
10. Render final color $\hat{C}(r)$ using Equation 5 [S1].
11. Estimate depth $\hat{D}(r)$ using the thresholding method described in Equation 4 and parameter $m$ [S1].

### Formulas

**Mixing Weight:**
The mixing weight $\beta$ is the sigmoid output of the Mixnet MLP applied to the encoded position $h(x, y, z)$ [S1]:
$$ \beta = S(\Phi_{mix}(h(x, y, z))) $$
where $S(x)$ is the sigmoid function:
$$ S(x) = \frac{1}{1 + e^{-x}} $$

**Combined Properties:**
The combined density is a linear interpolation of background and residual densities weighted by $\beta$ [S1]:
$$ \sigma_{comb} = (1 - \beta)\sigma_{bg} + \beta\sigma_{res} $$

The combined pre-activation color $\mathbf{c}'_{bg+res}$ is a sigmoid-weighted sum of the background and residual pre-activation colors [S1]:
$$ \mathbf{c}'_{bg+res} = S((1.0 - \beta)\mathbf{c}'_{bg} + \beta\mathbf{c}'_{res}) $$

**Rendering Equation:**
The final color $\hat{C}(r)$ is computed by integrating along the ray [S1]:
$$ \hat{C}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_{comb,i} \delta_i)) \mathbf{c}_{comb,i} $$
where $\mathbf{c}_{comb,i} = S(\mathbf{c}'_{bg+res,i})$ is the final color after sigmoid activation, $\delta_i$ is the segment length, and $T_i$ is the accumulated transmittance [S1]:
$$ T_i = \exp \left( -\sum_{j=1}^{i-1} \sigma_{comb,j} \delta_j \right) $$

**Depth Estimation:**
Standard depth estimation is inaccurate for transparent objects [S1]. Instead, the depth is estimated by finding the closest point to the camera where the combined density $\sigma_i$ exceeds a threshold $m$ [S1]:
$$ \hat{D}(r) = t_n \quad \text{where } n = \min \{ i \mid \sigma_i \ge m \} $$
If no such point exists, the depth is undefined or handled via fallback logic [G].

### Parameters
*   **$m$:** Tunable parameter for depth estimation threshold. It defines the minimum density $\sigma_i \ge m$ for the closest point to the camera [S1].
    *   Typical value: 3.0 for synthetic Blender scenes [S1].
    *   Tuned per real environment [S1].
    *   Tuning procedure: Start from 0.0, increase until no more holes in depth maps disappear; further increases lead to noise [S1].
*   **$\beta$:** Mixing weight, implicitly constrained to $[0, 1]$ via sigmoid activation [S1].

### Edge Cases and Pitfalls
*   **Transparent Objects:** Standard depth estimation fails because multiple surfaces radiate light along the ray [S1].
*   **Holes and Hallucinations:** Perceived holes in depth maps can lead to robot collisions, while hallucinating non-existent surfaces may lead to no available grasp location [S1].
*   **Mixnet Necessity:** Without the Mixnet (using simple addition, referred to as Residual-NeRF-S), the residual NeRF must deduce the background NeRF's predictions in previously empty regions, leading to unpredictable behavior, significant noise in view reconstruction, and poor depth maps [S1].
*   **Empty Regions:** The background NeRF is not updated during residual training, so it provides a static prior. The residual NeRF learns only the changes [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class Sigmoid(nn.Module):
    def forward(self, x):
        return 1.0 / (1.0 + torch.exp(-x))

class ResidualNeRF:
    def __init__(self, phi_bg, phi_res, phi_mix, hash_grid):
        """
        phi_bg: Background NeRF MLP (outputs sigma_bg, c_prime_bg)
        phi_res: Residual NeRF MLP (outputs sigma_res, c_prime_res)
        phi_mix: Mixnet MLP (outputs beta_logit)
        hash_grid: Multi-resolution hash grid encoder
        """
        self.phi_bg = phi_bg
        self.phi_res = phi_res
        self.phi_mix = phi_mix
        self.hash_grid = hash_grid
        self.sigmoid = Sigmoid()
        # Freeze background network
        for param in self.phi_bg.parameters():
            param.requires_grad = False

    def encode_position(self, x, y, z):
        """Encode 3D position using hash grid"""
        return self.hash_grid(x, y, z)

    def encode_direction(self, theta, phi):
        """Encode view direction"""
        return self.hash_grid(theta, phi)

    def get_background_features(self, pos_enc, dir_enc):
        """Query Background NeRF"""
        return self.phi_bg(pos_enc, dir_enc)

    def get_residual_features(self, pos_enc, dir_enc):
        """Query Residual NeRF"""
        return self.phi_res(pos_enc, dir_enc)

    def get_mixing_weight(self, pos_enc):
        """Query Mixnet"""
        beta_logit = self.phi_mix(pos_enc)
        return self.sigmoid(beta_logit)

    def render_ray(self, ray_origins, ray_directions, t_near, t_far, num_samples):
        """
        Render a batch of rays using Residual-NeRF
        """
        # Sample points along rays
        t_vals = torch.linspace(t_near, t_far, num_samples)
        # Shape: (batch_size, num_samples, 3)
        points = ray_origins.unsqueeze(1) + ray_directions.unsqueeze(1) * t_vals.unsqueeze(2)
        
        # Encode positions and directions
        pos_enc = self.encode_position(points[..., 0], points[..., 1], points[..., 2])
        dir_enc = self.encode_direction(ray_directions[..., 0], ray_directions[..., 1])
        
        # Query Background NeRF
        sigma_bg, c_prime_bg = self.get_background_features(pos_enc, dir_enc)
        
        # Query Residual NeRF
        sigma_res, c_prime_res = self.get_residual_features(pos_enc, dir_enc)
        
        # Query Mixnet
        beta = self.get_mixing_weight(pos_enc)
        
        # Compute combined density and pre-activation color
        sigma_comb = (1.0 - beta) * sigma_bg + beta * sigma_res
        c_prime_comb = self.sigmoid((1.0 - beta) * c_prime_bg + beta * c_prime_res)
        
        # Compute final color after sigmoid activation
        c_comb = self.sigmoid(c_prime_comb)
        
        # Compute transmittance and accumulated color
        deltas = t_vals[:, 1:] - t_vals[:, :-1]
        deltas = torch.cat([deltas, torch.zeros_like(deltas[:, -1:])], dim=1)
        
        sigma_delta = sigma_comb * deltas
        exp_neg_sigma_delta = torch.exp(-sigma_delta)
        
        # T_i = exp(-sum_{j=1}^{i-1} sigma_j * delta_j)
        transmittance = torch.cumprod(exp_neg_sigma_delta, dim=1)
        transmittance = torch.cat([torch.ones_like(transmittance[:, :1]), transmittance[:, :-1]], dim=1)
        
        # Weight = T_i * (1 - exp(-sigma_i * delta_i))
        weights = transmittance * (1.0 - exp_neg_sigma_delta)
        
        # Color = sum(weights * c_comb)
        color = torch.sum(weights.unsqueeze(-1) * c_comb, dim=1)
        
        # Depth estimation using threshold m
        m = 3.0 # Typical value for Blender scenes
        mask = sigma_comb >= m
        indices = torch.argmax(mask, dim=1)
        any_mask = torch.any(mask, dim=1)
        depth = torch.where(any_mask, t_vals[torch.arange(t_vals.size(0)), indices], torch.tensor(float('nan')))
        
        return color, depth

    def train_step(self, images, poses, phi_bg, phi_res, phi_mix, optimizer):
        """
        Train Residual NeRF and Mixnet
        phi_bg is frozen
        """
        # Ray sampling based on poses is not specified in the sources [G]
        # pred_color, pred_depth = self.render_ray(...)
        
        # Compute loss against ground truth images
        # The exact loss function formulation is not specified in the sources [G]
        # loss = torch.mean((pred_color - images) ** 2)
        
        optimizer.zero_grad()
        # loss.backward()
        # optimizer.step()
        return 0.0
```

## Operating characteristics
*   **Time Complexity:** Training speed is improved compared to training a single NeRF from scratch for the full scene, as the background is pre-trained [S1]. However, it requires training two additional networks ($\Phi_{res}$ and $\Phi_{mix}$) [S1].
*   **Memory Complexity:** Requires storing parameters for three MLPs ($\Phi_{bg}, \Phi_{res}, \Phi_{mix}$) and the hash grid [S1].
*   **Performance:** On synthetic data, Residual-NeRF achieves 46.1% lower RMSE and 29.5% lower MAE compared to baselines (NeRF, Dex-NeRF) [S1].
    *   RMSE on 'Bowl' scene: NeRF 0.1900, Dex-NeRF 0.1065, Residual-NeRF 0.0699 [S1].
    *   MAE on 'Bowl' scene: NeRF 0.1453, Dex-NeRF 0.0195, Residual-NeRF 0.0140 [S1].
*   **Strengths:** Reduces ambiguity in depth perception for transparent objects; speeds up training by leveraging a static prior; does not require pre-defined spatial areas for mixing [S1].
*   **Limitations:** Requires access to images of the scene without the transparent object for background training; performance depends on the quality of the background prior; sensitive to the threshold parameter $m$ for depth estimation [S1].
*   **When to use:** Depth perception and grasp planning for transparent objects in mostly static scenes (e.g., robot work areas) [S1].

## Background
Residual-NeRF was proposed by Ichnowski et al. in 2024 [S1]. It addresses the challenges of dexterous manipulation of transparent objects, where common depth sensors struggle [S1]. The method builds on the observation that robot work areas are often static and opaque, allowing a background NeRF to serve as a strong prior [S1]. It is implemented using Torch-NGP (PyTorch version of InstantNGP) with multi-resolution hash grids [S1].

## Sources
[S1] Residual-NeRF: Learning Residual NeRFs for Transparent Object Manipulation, https://doi.org/10.1109/icra57147.2024.10611224, fetched 2026-10-26
