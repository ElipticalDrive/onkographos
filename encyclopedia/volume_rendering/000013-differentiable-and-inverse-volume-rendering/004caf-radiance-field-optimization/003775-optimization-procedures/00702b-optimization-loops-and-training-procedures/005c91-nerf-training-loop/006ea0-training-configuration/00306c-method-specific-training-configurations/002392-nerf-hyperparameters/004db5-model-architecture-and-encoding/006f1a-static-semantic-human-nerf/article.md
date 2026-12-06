# Static Semantic Human NeRF

Also called: H-NeRF (static)

## Overview
Static Semantic Human NeRF (H-NeRF) is a neural rendering method that co-learns a volumetric radiance field for free-viewpoint rendering and a signed distance function (SDF) for 3D geometric reconstruction of a static human subject [S1, unofficial]. It solves the problem of poor generalization and ambiguous opacity fields in sparse-view human NeRFs by leveraging an implicit parametric human model (imGHUM) as a geometric prior [S1, unofficial]. Unlike standard NeRF which relies solely on photometric consistency, H-NeRF enforces semantic and geometric constraints via coupling losses that align the radiance field's opacity with the SDF's zero-isosurface, ensuring accurate human geometry and clean background separation [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   A video sequence of a human in motion observed by $N_c$ calibrated cameras. Let $I_{t}^{c} \in \mathbb{R}^{w \times h \times 3}$ be the image from camera $c$ at frame $t$, where $c=1,\dots,N_c$ and $t=1,\dots,N_t$ [S1, unofficial].
*   Binary foreground human masks $M_{t}^{c} \in \{0,1\}^{w \times h}$ for each image, obtained via a segmentation method [S1, unofficial].
*   Temporally consistent imGHUM latent shape code $\beta$ and pose codes $(\theta_t, T_t)$ for each frame, obtained by optimizing an imGHUM-equivalent parametric replica under multi-view keypoint and body segmentation losses [S1, unofficial].

**Outputs:**
*   Rendered RGB images for novel viewpoints [S1, unofficial].
*   A signed distance field $\hat{d}(\mathbf{x})$ representing the geometry of the dressed human subject [S1, unofficial].

### Data Structures

**1. 3D Bounding Box ($\mathcal{B}$):**
A 3D axis-aligned bounding box defined around the detected person [S1, unofficial].
*   $\mathcal{B} = [\mathbf{S}_-, \mathbf{S}_+]$ [S1, unofficial].
*   $\mathbf{S}_-$ and $\mathbf{S}_+$ are the minimal and maximal coordinates of the human body surface $S$ (from imGHUM) plus a spatial margin [S1, unofficial].
*   Indicator function $b(\mathbf{x}_i)$:
    $$ b(\mathbf{x}_i) = \begin{cases} 1 & \text{if } \mathbf{x}_i \in \mathcal{B} \\ 0 & \text{otherwise} \end{cases} $$ [S1, unofficial].

**2. Radiance Field Network ($F_\omega$):**
Standard NeRF architecture (see [Model Architecture and Encoding](13550-model-architecture-and-encoding.md)) [S1, unofficial].
*   Input: Position $\mathbf{x}$, View direction $\mathbf{v}$.
*   Output: Volume density $\sigma(\mathbf{x})$ and RGB color $\mathbf{c}(\mathbf{x}, \mathbf{v})$ [S1, unofficial].

**3. Residual SDF Network ($\Delta H_\omega$):**
A lightweight MLP mapping position to residual distance [S1, unofficial].
*   Input: Position $\mathbf{x}$.
*   Output: Residual distance $\Delta d(\mathbf{x})$ [S1, unofficial].

**4. Composite SDF ($\hat{d}$):**
*   Base SDF from imGHUM: $d(\mathbf{x} | \beta, \theta, T)$ [S1, unofficial].
*   Composite SDF: $\hat{d}(\mathbf{x}) = d(\mathbf{x} | \beta, \theta, T) + \Delta d(\mathbf{x})$ [S1, unofficial].

### Parameters
*   $\eta$: Weight for the background term in $\mathcal{L}_{\text{blend}}$. Set to $1$ when no other geometry than the person is inside $\mathcal{B}$. Tune down if the assumption is violated (e.g., person standing on a floor) [S1, unofficial].
*   $\gamma$: Controls the sharpness of the pseudo-alpha boundary in the Sigmoid function [S1, unofficial].
*   $\lambda$: Controls the sharpness of the coupling between NeRF density and pseudo-alpha in $\mathcal{L}_{\text{geom}}$ [S1, unofficial].
*   $\sigma_h$: Threshold for NeRF volume density in $\mathcal{L}_{\text{geom}}$ [S1, unofficial].
*   $\psi$: ReLU activation function used in $\mathcal{L}_{\text{reg}}$ [S1, unofficial].

### Numbered Steps

1.  **Preprocessing:**
    *   For each image $I_{t}^{c}$, compute binary foreground mask $M_{t}^{c}$ using a segmentation method [S1, unofficial].
    *   Optimize imGHUM parameters $(\beta, \theta_t, T_t)$ for each frame to obtain temporally consistent pose and shape [S1, unofficial].
    *   Define the 3D bounding box $\mathcal{B}$ based on the imGHUM surface $S$ and a spatial margin [S1, unofficial].

2.  **Network Forward Pass (for a ray $\mathbf{r}$):**
    *   Sample $N$ points $\mathbf{x}_i$ along the ray $\mathbf{r}$ [S1, unofficial].
    *   For each point $\mathbf{x}_i$:
        *   Compute NeRF output: $(\sigma(\mathbf{x}_i), \mathbf{c}(\mathbf{x}_i, \mathbf{v})) = F_\omega(\mathbf{x}_i, \mathbf{v})$ [S1, unofficial].
        *   Compute imGHUM SDF: $d_{\text{imGHUM}}(\mathbf{x}_i) = d(\mathbf{x}_i | \beta, \theta, T)$ [S1, unofficial].
        *   Compute residual SDF: $\Delta d(\mathbf{x}_i) = \Delta H_\omega(\mathbf{x}_i)$ [S1, unofficial].
        *   Compute composite SDF: $\hat{d}(\mathbf{x}_i) = d_{\text{imGHUM}}(\mathbf{x}_i) + \Delta d(\mathbf{x}_i)$ [S1, unofficial].
        *   Compute pseudo-alpha: $\dot{\alpha}(\mathbf{x}_i) = \phi(\gamma \hat{d}(\mathbf{x}_i))$, where $\phi$ is the Sigmoid function [S1, unofficial].

3.  **Rendering:**
    *   **Standard Rendering (Test Time):** Use learned NeRF alpha $\alpha(\mathbf{x}_i)$ (derived from $\sigma$) for volumetric rendering to support transparency and complex geometry like hair [S1, unofficial].
        $$ \mathbf{C}(\mathbf{r}) = \sum_{i=1}^N \alpha(\mathbf{x}_i) \prod_{j < i} (1 - \alpha(\mathbf{x}_j)) \mathbf{c}(\mathbf{x}_i, \mathbf{v}) $$ [S1, unofficial].
    *   **Masked Rendering (Training Loss $\mathcal{L}_{\text{mask}}$):** Use indicator $b(\mathbf{x}_i)$ to mask points outside $\mathcal{B}$ [S1, unofficial].
        $$ \tilde{\mathbf{C}}(\mathbf{r}) = \sum_{i=1}^N b(\mathbf{x}_i) \alpha(\mathbf{x}_i) \prod_{j < i} (1 - b(\mathbf{x}_j) \alpha(\mathbf{x}_j)) \mathbf{c}(\mathbf{x}_i, \mathbf{v}) $$ [S1, unofficial].
    *   **Blended Rendering (Training Loss $\mathcal{L}_{\text{blend}}$):** Replace NeRF alpha $\alpha(\mathbf{x}_i)$ with pseudo-alpha $\dot{\alpha}(\mathbf{x}_i)$ for points inside $\mathcal{B}$ [S1, unofficial]. Let $\hat{\alpha}(\mathbf{x}_i) = \dot{\alpha}(\mathbf{x}_i)$ if $b(\mathbf{x}_i)=1$, else $\hat{\alpha}(\mathbf{x}_i) = \alpha(\mathbf{x}_i)$ [S1, unofficial].
        $$ \hat{\mathbf{C}}(\mathbf{r}) = \sum_{i=1}^N \hat{\alpha}(\mathbf{x}_i) \prod_{j < i} (1 - \hat{\alpha}(\mathbf{x}_j)) \mathbf{c}(\mathbf{x}_i, \mathbf{v}) $$ [S1, unofficial].

4.  **Loss Computation:**
    *   **Reconstruction Loss:**
        $$ \mathcal{L}_{\text{rec}} = \sum_{\mathbf{r} \in \mathcal{R}} \|\bar{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|_1 $$
        where $\bar{\mathbf{C}}(\mathbf{r})$ is the observed pixel color [S1, unofficial].
    *   **Mask Loss:** Enforces that rendered color outside $\mathcal{B}$ is zero (background) within the human mask [S1, unofficial].
        $$ \mathcal{L}_{\text{mask}} = \sum_{\mathbf{r} \in \mathcal{R}} \| M(\mathbf{r}) (\bar{\mathbf{C}}(\mathbf{r}) - \tilde{\mathbf{C}}(\mathbf{r})) \|_1 $$ [S1, unofficial].
    *   **Blend Loss:** Couples the radiance field with the SDF. The first term forces the rendered color within the human mask to come from the SDF-based surface. The second term forces the background color (outside mask) to come from the SDF-based surface (assuming no other geometry in $\mathcal{B}$) [S1, unofficial].
        $$ \mathcal{L}_{\text{blend}} = \sum_{\mathbf{r} \in \mathcal{R}} \left( \| M(\mathbf{r}) (\bar{\mathbf{C}}(\mathbf{r}) - \hat{\mathbf{C}}(\mathbf{r})) \|_1 + \eta \| (1 - M(\mathbf{r})) (\bar{\mathbf{C}}(\mathbf{r}) - \hat{\mathbf{C}}(\mathbf{r})) \|_1 \right) $$ [S1, unofficial].
    *   **Geometric Coupling Loss:** Couples the NeRF surface boundary with the SDF zero-isosurface using Binary Cross Entropy (BCE) [S1, unofficial].
        $$ \mathcal{L}_{\text{geom}}(\mathbf{r}) = \sum_{i=1}^N b(\mathbf{x}_i) \text{BCE}(\phi(\lambda(\sigma_h - \sigma(\mathbf{x}_i))), \dot{\alpha}(\mathbf{x}_i)) $$ [S1, unofficial].
    *   **Segmentation Loss:** Ensures that if a pixel is inside the human mask, at least one ray intersection has a non-positive SDF value [S1, unofficial].
        $$ \mathcal{L}_{\text{seg}} = \sum_{\mathbf{r} \in \mathcal{R}} \text{BCE}(M(\mathbf{r}), \hat{d}_{\min}(\mathbf{r})) $$
        where $\hat{d}_{\min}(\mathbf{r}) = \min_{i} \hat{d}(\mathbf{x}_i)$ [S1, unofficial].
    *   **Eikonal Loss:** Enforces that the composite SDF $\hat{d}$ is approximately a signed distance function [S1, unofficial].
        $$ \mathcal{L}_{\text{eik}}(\mathbf{r}) = \sum_{i=1}^N b(\mathbf{x}_i) (\|\nabla_{\mathbf{x}_i} \hat{d}(\mathbf{x}_i)\|_2 - 1)^2 $$ [S1, unofficial].
    *   **Regularization Loss:** Regularizes the residual distance $\Delta d$ to be non-positive, ensuring the imGHUM surface lies within the reconstructed geometry and personalized details are on top of the skin surface [S1, unofficial].
        $$ \mathcal{L}_{\text{reg}} = \|\psi(\Delta d)\|_1 $$ [S1, unofficial].

5.  **Optimization:**
    *   Minimize the total loss: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rec}} + \mathcal{L}_{\text{mask}} + \mathcal{L}_{\text{blend}} + \mathcal{L}_{\text{geom}} + \mathcal{L}_{\text{seg}} + \mathcal{L}_{\text{eik}} + \mathcal{L}_{\text{reg}}$ [S1, unofficial].
    *   Optimize parameters $\omega$ of $F_\omega$ and $\Delta H_\omega$ using gradient descent [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))

def binary_cross_entropy(input, target):
    return F.binary_cross_entropy(input, target)

def compute_sdf_gradient(sdf_output, x):
    grad_outputs = torch.ones_like(sdf_output)
    gradients = torch.autograd.grad(
        outputs=sdf_output,
        inputs=x,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    return gradients

class StaticSemanticHumanNeRF:
    def __init__(self, nerf_net, residual_sdf_net, imghum_model, device='cpu'):
        self.nerf_net = nerf_net
        self.residual_sdf_net = residual_sdf_net
        self.imghum_model = imghum_model
        self.device = device
        self.gamma = 10.0
        self.lambda_val = 10.0
        self.sigma_h = 5.0
        self.eta = 1.0
        self.bounding_box_min = None
        self.bounding_box_max = None

    def set_bounding_box(self, min_coords, max_coords):
        self.bounding_box_min = torch.tensor(min_coords, device=self.device)
        self.bounding_box_max = torch.tensor(max_coords, device=self.device)

    def indicator_function(self, x):
        inside_min = torch.all(x >= self.bounding_box_min, dim=-1)
        inside_max = torch.all(x <= self.bounding_box_max, dim=-1)
        return (inside_min & inside_max).float()

    def forward(self, rays_o, rays_d, imghum_params, masks, num_samples=128):
        N_rays = rays_o.shape[0]
        t_vals = torch.linspace(0.0, 1.0, num_samples, device=self.device)
        z_vals = t_vals.unsqueeze(0).expand(N_rays, -1)
        rays_d_exp = rays_d.unsqueeze(1).expand(N_rays, num_samples, -1)
        rays_o_exp = rays_o.unsqueeze(1).expand(N_rays, num_samples, -1)
        x_samples = rays_o_exp + z_vals.unsqueeze(-1) * rays_d_exp

        N_rays, N_samples = x_samples.shape[:2]
        x_flat = x_samples.view(-1, 3)

        sigma, color = self.nerf_net(x_flat, rays_d_exp.view(-1, 3))
        sigma = sigma.view(N_rays, N_samples, 1)
        color = color.view(N_rays, N_samples, 3)

        d_imghum = self.imghum_model.compute_sdf(x_flat, imghum_params)
        d_imghum = d_imghum.view(N_rays, N_samples, 1)

        d_residual = self.residual_sdf_net(x_flat)
        d_residual = d_residual.view(N_rays, N_samples, 1)

        d_hat = d_imghum + d_residual

        dot_alpha = sigmoid(self.gamma * d_hat)

        b = self.indicator_function(x_samples)
        b = b.view(N_rays, N_samples, 1)

        dists = z_vals[:, 1:] - z_vals[:, :-1]
        dists = torch.cat([dists, torch.tensor([1e10], device=self.device).expand(N_rays, 1)], dim=-1)
        alpha = 1.0 - torch.exp(-sigma * dists)

        alpha_masked = b * alpha

        alpha_blended = torch.where(b > 0.5, dot_alpha, alpha)

        def render(alpha_variant):
            alpha_flat = alpha_variant.squeeze(-1)
            ones = torch.ones(N_rays, 1, device=self.device)
            alpha_padded = torch.cat([ones, 1.0 - alpha_flat], dim=1)
            T = torch.cumprod(alpha_padded[:, :-1], dim=1)
            weights = alpha_flat * T
            return torch.sum(weights.unsqueeze(-1) * color, dim=1)

        C_rec = render(alpha)
        C_masked = render(alpha_masked)
        C_blended = render(alpha_blended)

        C_rec = C_rec.view(N_rays, 3)
        C_masked = C_masked.view(N_rays, 3)
        C_blended = C_blended.view(N_rays, 3)

        masks_flat = masks.view(-1, 1).float()

        return {
            'C_rec': C_rec,
            'C_masked': C_masked,
            'C_blended': C_blended,
            'd_hat': d_hat,
            'sigma': sigma,
            'dot_alpha': dot_alpha,
            'b': b,
            'x_samples': x_samples,
            'masks_flat': masks_flat,
            'd_residual': d_residual
        }

    def compute_losses(self, outputs, observed_colors):
        C_rec = outputs['C_rec']
        C_masked = outputs['C_masked']
        C_blended = outputs['C_blended']
        d_hat = outputs['d_hat']
        sigma = outputs['sigma']
        dot_alpha = outputs['dot_alpha']
        b = outputs['b']
        x_samples = outputs['x_samples']
        masks_flat = outputs['masks_flat']
        d_residual = outputs['d_residual']

        L_rec = torch.sum(torch.abs(observed_colors - C_rec))

        L_mask = torch.sum(torch.abs(masks_flat * (observed_colors - C_masked)))

        term1 = torch.sum(torch.abs(masks_flat * (observed_colors - C_blended)))
        term2 = torch.sum(torch.abs((1 - masks_flat) * (observed_colors - C_blended)))
        L_blend = term1 + self.eta * term2

        sigma_pred = sigmoid(self.lambda_val * (self.sigma_h - sigma))
        L_geom = torch.sum(b * binary_cross_entropy(sigma_pred, dot_alpha))

        d_min = torch.min(d_hat, dim=1)[0]
        d_min_prob = sigmoid(-d_min)
        L_seg = torch.sum(binary_cross_entropy(masks_flat.squeeze(), d_min_prob))

        d_hat_flat = d_hat.view(-1, 1)
        x_flat = x_samples.view(-1, 3)
        grad_d = compute_sdf_gradient(d_hat_flat, x_flat)
        grad_norm = torch.norm(grad_d, dim=1, keepdim=True)
        L_eik = torch.sum(b.view(-1, 1) * (grad_norm - 1.0)**2)

        L_reg = torch.sum(F.relu(d_residual))

        return {
            'L_rec': L_rec,
            'L_mask': L_mask,
            'L_blend': L_blend,
            'L_geom': L_geom,
            'L_seg': L_seg,
            'L_eik': L_eik,
            'L_reg': L_reg
        }
```

### Edge Cases and Pitfalls
*   **Background Geometry:** If the person is standing on a floor or other geometry inside $\mathcal{B}$, setting $\eta=1$ in $\mathcal{L}_{\text{blend}}$ will cause artifacts. $\eta$ must be tuned down [S1, unofficial].
*   **Transparency:** During test time, the method relies on learned NeRF alpha $\alpha$ rather than pseudo-alpha $\dot{\alpha}$ to support transparency effects like hair [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Accurate 3D geometric reconstruction of humans, robust to sparse views and background separation, supports transparency and complex geometry (hair) at test time [S1, unofficial].
*   **Limitations:** Requires pre-computed imGHUM fits (pose and shape) for all training frames, requires binary foreground masks for all training images, sensitive to the choice of $\eta$ if background geometry is present inside $\mathcal{B}$ [S1, unofficial].
*   **When to Use:** When accurate 3D geometry and clean background separation are required for human subjects, especially with sparse views [S1, unofficial].
*   **When Not to Use:** For dynamic scenes (use dynamic variants), or when pre-computed human models are not available [S1, unofficial].

## Background
H-NeRF was introduced in the paper "H-NeRF: Neural Radiance Fields for Rendering and Temporal Reconstruction of Humans in Motion" [S1, unofficial]. It builds upon the original NeRF framework [18457, 18459] and integrates implicit human models (imGHUM) to address the limitations of standard NeRF in human reconstruction, such as poor generalization and ambiguous opacity fields [S1, unofficial]. The method was developed to enable both high-quality free-viewpoint rendering and accurate 3D geometric reconstruction of humans from video sequences [S1, unofficial].

## Sources

[S1] H-NeRF: Neural Radiance Fields for Rendering and Temporal Reconstruction of Humans in Motion, https://doi.org/10.48550/arxiv.2110.13746, fetched 2026-10-26 (unofficial)
