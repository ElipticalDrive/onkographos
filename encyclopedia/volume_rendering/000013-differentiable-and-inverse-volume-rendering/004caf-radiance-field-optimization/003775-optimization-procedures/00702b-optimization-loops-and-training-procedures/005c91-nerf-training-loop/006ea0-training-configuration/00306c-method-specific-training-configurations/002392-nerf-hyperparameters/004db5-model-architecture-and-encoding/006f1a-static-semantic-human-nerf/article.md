# Static Semantic Human NeRF

Also called: H-NeRF (static)

## Overview
Static Semantic Human NeRF (H-NeRF) is a neural rendering method that co-learns a volumetric radiance field for free-viewpoint rendering and a signed distance function (SDF) for 3D geometric reconstruction of a static human subject [S1, unofficial]. It solves the problem of poor generalization and ambiguous opacity fields in standard NeRF when trained on sparse multi-view images of humans, by leveraging an implicit parametric human model (imGHUM) as a geometric prior [S1, unofficial]. Unlike generic NeRF variants, H-NeRF explicitly couples the radiance field's opacity with an SDF zero-isosurface, ensuring the learned geometry aligns with human anatomy while allowing residual details for clothing and hair [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A video sequence of a human observed by $N_c$ calibrated cameras. For each frame $t$ and camera $c$, the input includes the image $I^c_t$ and a binary foreground human mask $M^c_t$ obtained via a segmentation method [S1, unofficial]. Temporally consistent latent shape $\beta$ and pose codes $(\theta_t, T_t)$ are pre-computed by fitting an imGHUM-equivalent parametric replica to the multi-view data [S1, unofficial].
*   **Outputs:** Rendered RGB images for novel viewpoints and a signed distance field $\hat{d}$ representing the human surface geometry [S1, unofficial].

**Data Structures:**
1.  **Radiance Field Network ($F_\omega$):** Takes encoded position $\gamma(\mathbf{x})$ and view direction $\gamma(\mathbf{v})$ to output volume density $\sigma$ and RGB color $\mathbf{c}$ [S1, unofficial].
2.  **Residual SDF Network ($\Delta H_\omega$):** A lightweight network taking position $\mathbf{x}$ to output a residual distance $\Delta d$ [S1, unofficial].
3.  **3D Bounding Box ($\mathcal{B}$):** Defined by minimal and maximal coordinates $[S_H^-, S_H^+]$ of the human body surface $S$ plus a spatial margin [S1, unofficial].
4.  **Indicator Function ($b(\mathbf{x})$):** Returns 1 if $\mathbf{x} \in \mathcal{B}$, 0 otherwise [S1, unofficial].

**Parameters:**
*   $\eta$: Weight for background term in $L_{blend}$. Set to 1 when no other geometry than the person is inside $\mathcal{B}$; tune down if violated (e.g., person standing on floor) [S1, unofficial].
*   $\gamma$: Controls boundary sharpness in pseudo-alpha calculation [S1, unofficial].
*   $\lambda$: Controls sharpness in geometric coupling loss [S1, unofficial].
*   $\sigma_h$: Threshold for NeRF volume density in geometric coupling loss [S1, unofficial].

**Steps:**

1.  **Preprocessing:** For each training image, obtain the binary human mask $M^c_t$ and imGHUM latent codes $(\beta, \theta_t, T_t)$ [S1, unofficial]. Define the 3D bounding box $\mathcal{B}$ around the human body [S1, unofficial].

2.  **SDF Construction:** Compute the base SDF $d(\mathbf{x}|\beta, \theta, T)$ from the imGHUM model. Compute the residual SDF $\Delta d(\mathbf{x})$ from the residual network. The final SDF is:
    $$ \hat{d}(\mathbf{x}) = d(\mathbf{x}|\beta, \theta, T) + \Delta d(\mathbf{x}) $$
    [S1, unofficial]

3.  **Pseudo-Alpha Calculation:** For each sample point $\mathbf{x}_i$ on a ray, compute the pseudo-alpha value using the SDF:
    $$ \dot{\alpha}(\mathbf{x}_i) = \phi(\gamma \hat{d}(\mathbf{x}_i)) $$
    where $\phi$ is the Sigmoid function [S1, unofficial].

4.  **Rendering with Blended Alpha:** Compute the rendered color $\hat{\mathbf{C}}(\mathbf{r})$ using a blend of NeRF alpha $\alpha$ and pseudo-alpha $\dot{\alpha}$. For points inside $\mathcal{B}$, use $\dot{\alpha}$; otherwise, use $\alpha$. The formula provided in the source for $\hat{\mathbf{C}}(\mathbf{r})$ is partially obscured but described as replacing NeRF alpha with SDF-based pseudo alpha for points inside $\mathcal{B}$ [S1, unofficial].

5.  **Rendering with Masked Background:** Compute the rendered color $\tilde{\mathbf{C}}(\mathbf{r})$ by masking points outside $\mathcal{B}$:
    $$ \tilde{\mathbf{C}}(\mathbf{r}) = \sum_{i=1}^N b(\mathbf{x}_i) \alpha(\mathbf{x}_i) \prod_{j < i} (1 - b(\mathbf{x}_j) \alpha(\mathbf{x}_j)) \mathbf{c}(\mathbf{x}_i, \mathbf{v}) $$
    [S1, unofficial]

6.  **Loss Calculation:** Compute the total loss as the sum of the following terms:
    *   **Reconstruction Loss ($L_{rec}$):**
        $$ L_{rec} = \sum_{\mathbf{r} \in \mathcal{R}} \|\bar{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|_1 $$
        where $\mathbf{C}(\mathbf{r})$ is the standard NeRF rendered color [S1, unofficial].
    *   **Mask Loss ($L_{mask}$):**
        $$ L_{mask} = \sum_{\mathbf{r} \in \mathcal{R}} \|\mathbf{M}(\mathbf{r})(\bar{\mathbf{C}}(\mathbf{r}) - \tilde{\mathbf{C}}(\mathbf{r}))\|_1 $$
        [S1, unofficial]
    *   **Blend Loss ($L_{blend}$):**
        $$ L_{blend} = \sum_{\mathbf{r} \in \mathcal{R}} (\|\mathbf{M}(\mathbf{r})(\bar{\mathbf{C}}(\mathbf{r}) - \hat{\mathbf{C}}(\mathbf{r}))\|_1 + \eta\|(1 - \mathbf{M}(\mathbf{r}))(\bar{\mathbf{C}}(\mathbf{r}) - \hat{\mathbf{C}}(\mathbf{r}))\|_1) $$
        [S1, unofficial]
    *   **Geometric Coupling Loss ($L_{geom}$):**
        $$ L_{geom}(\mathbf{r}) = \sum_{i=1}^N b(\mathbf{x}_i) \text{BCE}(\phi(\lambda(\sigma_h - \sigma(\mathbf{x}_i))), \dot{\alpha}(\mathbf{x}_i)) $$
        Couples NeRF surface boundary with SDF zero-isosurface [S1, unofficial].
    *   **Segmentation Loss ($L_{seg}$):**
        $$ L_{seg} = \sum_{\mathbf{r} \in \mathcal{R}} \text{BCE}(\mathbf{M}(\mathbf{r}), \hat{d}_{\min}(\mathbf{r})) $$
        where $\hat{d}_{\min}(\mathbf{r})$ is the minimal signed distance for all sampled ray points [S1, unofficial].
    *   **Eikonal Loss ($L_{eik}$):**
        $$ L_{eik}(\mathbf{r}) = \sum_{i=1}^N b(\mathbf{x}_i) (\|\nabla_{\mathbf{x}_i} \hat{d}(\mathbf{x}_i)\|_2 - 1)^2 $$
        [S1, unofficial]
    *   **Regularization Loss ($L_{reg}$):**
        $$ L_{reg} = \|\psi(\Delta d)\|_1 $$
        where $\psi$ is ReLU. Ensures residual distance is non-positive [S1, unofficial].

7.  **Optimization:** Minimize the total loss with respect to network parameters $\omega$ using gradient descent [S1, unofficial].

8.  **Inference:** At test time, render using the standard volumetric radiance rendering with learned NeRF alpha values $\alpha$ to support transparency effects and complex geometry like hair [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class HNeRF:
    def __init__(self, radiance_net, sdf_residual_net, bounding_box, imghum_model):
        self.radiance_net = radiance_net
        self.sdf_residual_net = sdf_residual_net
        self.bounding_box = bounding_box # [SH_min, SH_max]
        self.imghum_model = imghum_model
        self.gamma_param = 10.0 # Sharpness for pseudo-alpha
        self.lambda_param = 10.0 # Sharpness for geom coupling
        self.sigma_h = 1.0 # Density threshold
        self.eta = 1.0 # Background weight

    def get_indicator(self, points):
        """Returns 1 if points are inside bounding box, 0 otherwise."""
        min_coords = self.bounding_box[0]
        max_coords = self.bounding_box[1]
        inside = torch.all((points >= min_coords) & (points <= max_coords), dim=-1)
        return inside.float()

    def compute_sdf(self, points, beta, theta, T):
        """Compute final SDF: imGHUM SDF + residual SDF."""
        # d_imghum is the SDF from the parametric model
        d_imghum = self.imghum_model.compute_sdf(points, beta, theta, T)
        d_residual = self.sdf_residual_net(points)
        return d_imghum + d_residual

    def compute_pseudo_alpha(self, sdf_values):
        """Compute pseudo-alpha from SDF."""
        return torch.sigmoid(self.gamma_param * sdf_values)

    def render_blended(self, points, colors, alphas_neural, view_dirs, indicator):
        """
        Render color using blended alpha.
        Inside B: use pseudo_alpha (computed externally).
        Outside B: use neural alpha.
        Note: The exact blending formula for alpha_hat is not fully specified in the source text,
        but it replaces neural alpha with pseudo alpha for points inside B.
        We assume a simple switch for implementation clarity based on description.
        """
        # This is a placeholder for the specific blending logic described as "replacing NeRF alpha with SDF-based pseudo alpha"
        # The source provides the formula for C_tilde but not explicitly for C_hat in equation form,
        # only describing the replacement. We assume standard volume rendering with modified alpha.
        pass 

    def compute_losses(self, rays, images, masks, beta, theta, T):
        """Compute all training losses."""
        # 1. Standard NeRF Rendering
        colors_neural, alphas_neural, depths = self.radiance_net.render_rays(rays)
        
        # 2. Masked Rendering (points outside B are zeroed)
        points = rays.sample_points()
        indicator = self.get_indicator(points)
        colors_masked = colors_neural * indicator.unsqueeze(-1)
        # Re-render with masked alphas for correct transparency accumulation
        # Simplified: assume render function accepts mask
        colors_masked = self.radiance_net.render_rays_masked(rays, indicator)

        # 3. SDF Computation
        sdf_values = self.compute_sdf(points, beta, theta, T)
        pseudo_alphas = self.compute_pseudo_alpha(sdf_values)

        # 4. Blended Rendering (points inside B use pseudo_alpha)
        # Construct blended alpha: pseudo_alpha inside B, neural alpha outside B
        blended_alphas = torch.where(indicator.unsqueeze(-1) > 0.5, pseudo_alphas.unsqueeze(-1), alphas_neural)
        colors_blended = self.radiance_net.render_rays_with_alpha(rays, blended_alphas)

        # 5. Loss Calculations
        # L_rec
        l_rec = torch.mean(torch.abs(images - colors_neural))

        # L_mask
        l_mask = torch.mean(torch.abs(masks * (images - colors_masked)))

        # L_blend
        l_blend_fg = torch.mean(torch.abs(masks * (images - colors_blended)))
        l_blend_bg = torch.mean(torch.abs((1 - masks) * (images - colors_blended)))
        l_blend = l_blend_fg + self.eta * l_blend_bg

        # L_geom
        # BCE between thresholded NeRF density and pseudo_alpha, only inside B
        density_target = torch.sigmoid(self.lambda_param * (self.sigma_h - self.radiance_net.get_density(rays)))
        l_geom = torch.mean(indicator * F.binary_cross_entropy(density_target, pseudo_alphas))

        # L_seg
        # BCE between mask and min SDF along ray
        min_sdf_per_ray = torch.min(sdf_values, dim=1).values
        l_seg = torch.mean(F.binary_cross_entropy(masks, torch.sigmoid(min_sdf_per_ray)))

        # L_eik
        # Gradient of SDF w.r.t position
        sdf_values.requires_grad_(True)
        grad_sdf = torch.autograd.grad(sdf_values.sum(), points, create_graph=True)[0]
        grad_norm = torch.norm(grad_sdf, dim=-1, keepdim=True)
        l_eik = torch.mean(indicator * (grad_norm - 1.0)**2)

        # L_reg
        d_residual = self.sdf_residual_net(points)
        l_reg = torch.mean(torch.relu(d_residual))

        return l_rec, l_mask, l_blend, l_geom, l_seg, l_eik, l_reg

    def train_step(self, rays, images, masks, beta, theta, T, optimizer):
        optimizer.zero_grad()
        losses = self.compute_losses(rays, images, masks, beta, theta, T)
        total_loss = sum(losses)
        total_loss.backward()
        optimizer.step()
        return total_loss.item()
```

**Edge Cases and Pitfalls:**
*   **Background Assumption:** The $L_{blend}$ loss assumes that all background color is formed from ray samples outside $\mathcal{B}$. If other geometry (e.g., floor) is inside $\mathcal{B}$, $\eta$ must be tuned down [S1, unofficial].
*   **Transparency:** During training, the model uses blended alpha to enforce geometry. However, at test time, it reverts to learned NeRF alpha to preserve transparency effects for hair and thin clothing [S1, unofficial].
*   **Residual Sign:** The regularization loss $L_{reg}$ forces the residual SDF to be non-positive, ensuring the imGHUM surface is inside the final geometry [S1, unofficial].

## Subtopics

### Dynamic Human NeRF
Extends H-NeRF to handle temporal reconstruction of humans in motion by incorporating temporal consistency and dynamic pose optimization [S1, unofficial].

### imGHUM
The implicit parametric human model used as a geometric prior. It provides a strong initial SDF for the human body, which is refined by the residual network [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is increased compared to standard NeRF due to the additional SDF network and complex loss terms (Eikonal, geometric coupling). Inference time is similar to standard NeRF as it uses the same radiance field structure [S1, unofficial].
*   **Memory Complexity:** Higher memory usage due to the additional residual SDF network and the need to store/impute imGHUM parameters [S1, unofficial].
*   **Strengths:** Accurate 3D geometric reconstruction of humans; robust to sparse views; handles complex geometry like hair via residual SDF; separates human from background effectively [S1, unofficial].
*   **Limitations:** Requires pre-computed imGHUM fits; sensitive to the bounding box definition and $\eta$ parameter; assumes static human for the static variant [S1, unofficial].
*   **When to Use:** When accurate 3D geometry and appearance of a static human are required from sparse multi-view images, and a parametric human model fit is available [S1, unofficial].
*   **When Not to Use:** For dynamic scenes without temporal extensions; for scenes with significant non-human geometry inside the bounding box without tuning $\eta$ [S1, unofficial].

## Background
H-NeRF was introduced in the paper "H-NeRF: Neural Radiance Fields for Rendering and Temporal Reconstruction of Humans in Motion" [S1, unofficial]. It builds upon the original NeRF framework [S1, unofficial] and integrates implicit human models (imGHUM) to address the specific challenges of human reconstruction, such as ambiguous opacity and lack of geometric constraints in sparse views [S1, unofficial]. The method was developed to enable both high-quality rendering and accurate 3D geometric reconstruction of humans [S1, unofficial].

## Sources
[S1] H-NeRF: Neural Radiance Fields for Rendering and Temporal Reconstruction of Humans in Motion, https://doi.org/10.48550/arxiv.2110.13746, fetched 2026-10-26 (unofficial)
