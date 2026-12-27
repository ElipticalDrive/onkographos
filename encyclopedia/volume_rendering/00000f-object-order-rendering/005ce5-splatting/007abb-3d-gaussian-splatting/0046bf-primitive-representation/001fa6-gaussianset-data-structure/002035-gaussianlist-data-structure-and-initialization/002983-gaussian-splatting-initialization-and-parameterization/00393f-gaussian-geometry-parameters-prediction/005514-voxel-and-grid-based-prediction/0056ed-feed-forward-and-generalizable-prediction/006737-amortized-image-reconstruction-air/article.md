# Amortized Image Reconstruction (AIR)

Also called: Self-Supervised Feed-Forward 2D Gaussian Splatting

## Overview
Amortized Image Reconstruction (AIR) is a self-supervised feed-forward framework that reconstructs images using 2D Gaussian splatting by amortizing iterative Gaussian fitting into a single network pass, thereby eliminating per-image test-time optimization [S1, unofficial]. Unlike methods that rely on handcrafted priors or require subsequent per-image refinement (e.g., Instant-GI, GaussianImage), AIR progressively predicts additional Gaussian primitives from reconstruction residuals in a stage-wise manner, activated only in under-reconstructed regions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A target image $I_{gt}$ [S1, unofficial].
*   **Output:** A set of 2D Gaussian primitives $G$ that reconstructs the input image [S1, unofficial].

**Data Structures:**
The primitive representation follows the 2D Gaussian splatting formulation [S1, unofficial]. The $n$-th primitive is parameterized by:
*   Center: $\mu_n \in \mathbb{R}^2$ [S1, unofficial].
*   Covariance: $\Sigma_n \in \mathbb{R}^{2\times2}$ [S1, unofficial]. To ensure positive definiteness, $\Sigma_n$ is expressed in rotation-scale form:
    $$ \Sigma_n = (R_n S_n) (R_n S_n)^T $$
    where $R_n$ is a 2D rotation matrix determined by an angle $\theta_n$, and $S_n = \text{diag}(s_{n1}, s_{n2})$ controls the Gaussian size [S1, unofficial].
*   Color: $c_n \in \mathbb{R}^3$ (absorbing opacity) [S1, unofficial].

**Rendering Equation:**
Since all Gaussians are defined on a common image plane, no depth ordering is required [S1, unofficial]. The color at pixel $p$ is computed as a weighted aggregation:
$$ C_p = \sum_{n \in N(p)} c_n \alpha_{n,p} $$
where $N(p)$ is the set of Gaussians covering pixel $p$, and the weight $\alpha_{n,p}$ is:
$$ \alpha_{n,p} = \exp \left( -\frac{1}{2} d_{n,p}^T \Sigma_n^{-1} d_{n,p} \right) $$
where $d_{n,p}$ is the offset from $\mu_n$ to pixel $p$ [S1, unofficial].

**Method Steps:**
The framework operates in two phases: Training (Predict–Optimize–Distill) and Inference (Stage-wise Residual Prediction) [S1, unofficial].

1.  **Stage-wise Residual Prediction (Inference):**
    *   Start with an empty Gaussian set $G_0 = \emptyset$ [S1, unofficial].
    *   For each stage $k=1, \dots, K$:
        *   Compute the current reconstruction residual $R_{resid} = I_{gt} - R(G_{k-1})$, where $R(\cdot)$ is the differentiable renderer [S1, unofficial].
        *   The neural network predictor $f_\theta$ takes the residual (and potentially the image) as input to predict a new set of Gaussian primitives $\Delta G_k$ [G].
        *   An explicit **Stage Control** mechanism activates new primitives only in under-reconstructed regions (where the residual error is high) [S1, unofficial].
        *   Update the accumulated set: $G_k = G_{k-1} \cup \Delta G_k$ [S1, unofficial].
    *   Final representation: $G^* = G_K$ [S1, unofficial].
    *   Apply an **image-adaptive quantizer** to compress the Gaussian storage without per-image post-optimization [S1, unofficial].

2.  **Predict–Optimize–Distill (POD) Training Strategy:**
    *   Direct supervision with rendering loss is unstable due to the under-constrained mapping from image space to Gaussian space [S1, unofficial].
    *   For each stage $k$ during training:
        *   The predictor outputs a stage-specific Gaussian primitive set $\Delta G_k$ [S1, unofficial].
        *   Create a detached copy of *this set* ($\Delta G_k$) and refine only the copy through a few differentiable rendering optimization steps (gradient descent on Gaussian parameters) to obtain a refined set $G_{refined}$ [S1, unofficial].
        *   Use $G_{refined}$ as a Gaussian-space regression target to supervise the original prediction $\Delta G_k$ [S1, unofficial]. This distills the optimization trajectory back into the predictor [S1, unofficial].
    *   After POD training stabilizes the multi-stage predictor, jointly finetune across all stages with direct rendering supervision on the whole Gaussian set $G_K$ [S1, unofficial].

**Optimization Objective:**
The goal is to estimate the optimal Gaussian set $G^*$ by minimizing the photometric reconstruction loss:
$$ G^* \in \arg \min_G L_{render}(R(G), I_{gt}) $$
To account for representation compactness, the smallest Gaussian set satisfying a prescribed fidelity target is sought:
$$ G^* \in \arg \min_G |G| \text{ s.t. } L_{render}(R(G), I_{gt}) \le \epsilon $$
where $|G|$ is the number of primitives and $\epsilon$ is the fidelity threshold [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def render(G, img_h, img_w):
    """Renders a Gaussian set G to an image using weighted aggregation."""
    I_render = torch.zeros(3, img_h, img_w, device=G['centers'].device)
    centers = G['centers']  # [N, 2]
    covs_inv = G['covs_inv']  # [N, 2, 2]
    colors = G['colors']  # [N, 3]

    y, x = torch.meshgrid(torch.arange(img_h), torch.arange(img_w), indexing='ij')
    pixels = torch.stack([x, y], dim=-1).float().to(centers.device)  # [H, W, 2]

    d = pixels.unsqueeze(0) - centers.unsqueeze(1)  # [N, H, W, 2]
    # Compute d^T Sigma^{-1} d efficiently
    d_cov = torch.matmul(d.unsqueeze(-2), covs_inv).squeeze(-2)  # [N, H, W, 2]
    alpha = torch.exp(-0.5 * torch.sum(d * d_cov, dim=3))  # [N, H, W]

    weights = alpha.unsqueeze(-1) * colors.unsqueeze(1).unsqueeze(1)  # [N, H, W, 3]
    I_render = torch.sum(weights, dim=0)  # [H, W, 3]
    return I_render.permute(2, 0, 1)  # [3, H, W]

def air_inference(image_gt, predictor, num_stages, img_h, img_w):
    """Reconstructs an image using AIR at inference time."""
    G_accumulated = {'centers': torch.empty(0, 2), 'covs_inv': torch.empty(0, 2, 2), 'colors': torch.empty(0, 3)}

    for k in range(1, num_stages + 1):
        I_render = render(G_accumulated, img_h, img_w)
        residual = image_gt - I_render
        # Predictor is a feed-forward network conditioned on the residual [G]
        delta_G = predictor(residual, stage=k)
        # Stage control implicitly handled by predictor or explicit mask [S1, unofficial]
        for k_key in delta_G.keys():
            G_accumulated[k_key] = torch.cat([G_accumulated[k_key], delta_G[k_key]], dim=0)

    # Image-adaptive quantizer applied for compact storage [S1, unofficial]
    # The exact quantization scheme is not detailed in the sources [S1, unofficial].
    return G_accumulated

def air_training_step(image_gt, predictor, optimizer_pred, num_opt_steps, lr_opt, num_stages, img_h, img_w):
    """One step of the Predict-Optimize-Distill training loop."""
    G_accumulated = {'centers': torch.empty(0, 2), 'covs_inv': torch.empty(0, 2, 2), 'colors': torch.empty(0, 3)}

    for k in range(1, num_stages + 1):
        I_render = render(G_accumulated, img_h, img_w)
        residual = image_gt - I_render
        delta_G = predictor(residual, stage=k)

        # Detached copy of the stage-specific set for optimization [S1, unofficial]
        G_opt = {k_key: v.detach().clone().requires_grad_(True) for k_key, v in delta_G.items()}

        I_opt = render(G_opt, img_h, img_w)
        loss_opt = F.l1_loss(I_opt, image_gt)

        for step in range(num_opt_steps):
            loss_opt.backward(retain_graph=True)
            with torch.no_grad():
                for k_key in G_opt.keys():
                    if G_opt[k_key].requires_grad:
                        G_opt[k_key] = G_opt[k_key] - lr_opt * G_opt[k_key].grad
                        G_opt[k_key].grad.zero_()
            I_opt = render(G_opt, img_h, img_w)
            loss_opt = F.l1_loss(I_opt, image_gt)

        # Distillation loss: match predicted delta_G to optimized increment [S1, unofficial]
        loss_distill = F.mse_loss(delta_G['centers'], G_opt['centers'])
        loss_distill += F.mse_loss(delta_G['covs_inv'], G_opt['covs_inv'])
        loss_distill += F.mse_loss(delta_G['colors'], G_opt['colors'])

        loss_distill.backward()
        optimizer_pred.step()
        optimizer_pred.zero_grad()

        for k_key in delta_G.keys():
            G_accumulated[k_key] = torch.cat([G_accumulated[k_key], delta_G[k_key]], dim=0)

    return G_accumulated
```

**Parameters:**
*   **Encoding Time:** 160–300 ms on Kodak and DIV2K datasets [S1, unofficial].
*   **Number of Stages:** Not given in the sources [S1, unofficial].
*   **Number of Optimization Steps in POD:** Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Unstable Optimization:** Direct supervision with rendering loss may lead to unstable optimization due to the highly under-constrained mapping from image space to Gaussian space [S1, unofficial]. The POD strategy mitigates this [S1, unofficial].
*   **Primitive Allocation:** Unlike Instant-GI, AIR does not rely on handcrafted priors (PPM, Floyd-Steinberg dithering, quadtree-based density estimation, Delaunay triangulation) for adaptive prediction of the number of Gaussians [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Encoding time is 160–300 ms on Kodak and DIV2K datasets [S1, unofficial]. This is substantially lower than GaussianImage and Image-GS, which require per-image iterative optimization [S1, unofficial].
*   **Memory Complexity:** Uses an image-adaptive quantizer for compact Gaussian storage without per-image post-optimization [S1, unofficial].
*   **Strengths:** Self-supervised, end-to-end, eliminates per-image test-time optimization, better reconstruction quality than representative Gaussian-based baselines [S1, unofficial].
*   **Limitations:** Requires training of the predictor and POD strategy; designed specifically for single-image 2D reconstruction [S1, unofficial].
*   **When to use:** When fast, high-quality image reconstruction is needed without per-image optimization overhead [S1, unofficial].
*   **When not to use:** When 2D image reconstruction is not the goal, as AIR is explicitly designed for single-image 2D reconstruction [S1, unofficial].

## Background
AIR was proposed by Yuesong Wang [S1, unofficial]. It addresses the limitations of existing 2D Gaussian image reconstruction methods that rely on costly per-image iterative optimization (e.g., GaussianImage, Image-GS) or handcrafted priors and semi-amortized refinement (e.g., Instant-GI) [S1, unofficial]. It builds on the concept of amortized optimization and learned iterative refinement [S1, unofficial].

## Sources
[S1] AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting, https://doi.org/10.48550/arXiv.2605.20820, fetched 2026-10-29 (unofficial)
