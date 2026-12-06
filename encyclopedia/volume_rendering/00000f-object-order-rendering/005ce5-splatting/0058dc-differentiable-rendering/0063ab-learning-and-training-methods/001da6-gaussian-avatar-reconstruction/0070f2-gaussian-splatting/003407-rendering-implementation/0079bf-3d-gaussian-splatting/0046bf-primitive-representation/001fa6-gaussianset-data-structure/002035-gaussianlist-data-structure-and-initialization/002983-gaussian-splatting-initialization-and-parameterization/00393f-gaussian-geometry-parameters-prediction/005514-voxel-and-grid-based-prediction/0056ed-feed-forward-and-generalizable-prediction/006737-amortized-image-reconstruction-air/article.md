# Amortized Image Reconstruction (AIR)

Also called: Self-Supervised Feed-Forward 2D Gaussian Splatting

## Overview
Amortized Image Reconstruction (AIR) is a self-supervised feed-forward framework that reconstructs images using 2D Gaussian splatting by amortizing iterative Gaussian fitting into a single network pass, eliminating per-image test-time optimization [S1, unofficial]. Unlike GaussianImage, which optimizes primitives independently for each image with costly per-image fitting, or Instant-GI, which relies on handcrafted priors and pseudo-labels requiring subsequent refinement, AIR predicts Gaussian representations directly at inference time through a stage-wise residual architecture [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A target image $I_{gt}$ [S1, unofficial].
*   **Output:** A set of 2D Gaussian primitives $G$ that reconstructs the input image [S1, unofficial].

**Data Structures:**
The primitive $n$ is parameterized by a 2D center $\mu_n \in \mathbb{R}^2$, a covariance matrix $\Sigma_n \in \mathbb{R}^{2\times2}$, and an RGB color $c_n \in \mathbb{R}^3$ absorbing opacity [S1, unofficial]. To ensure positive definiteness of $\Sigma_n$, it is expressed in rotation-scale form [S1, unofficial]:
$$ \Sigma_n = (R_n S_n) (R_n S_n)^T $$
where $R_n$ is a 2D rotation matrix determined by an angle $\theta_n$, and $S_n = \text{diag}(s_{n1}, s_{n2})$ controls the Gaussian size [S1, unofficial].

**Rendering Model:**
Since all Gaussians are defined on a common image plane, no depth ordering is required [S1, unofficial]. The color at pixel $p$ is computed as a weighted aggregation [S1, unofficial]:
$$ C_p = \sum_{n \in N(p)} c_n \alpha_{n,p} $$
where $N(p)$ is the set of Gaussians covering pixel $p$, and the weight $\alpha_{n,p}$ is defined as:
$$ \alpha_{n,p} = \exp \left( -\frac{1}{2} d_{n,p}^T \Sigma_n^{-1} d_{n,p} \right) $$
where $d_{n,p}$ is the offset from $\mu_n$ to pixel $p$ [S1, unofficial].

**Method Steps:**
The framework operates in two phases: Training and Inference [S1, unofficial].

1.  **Stage-wise Residual Prediction (Inference):**
    *   Start with an empty Gaussian set $G_0 = \emptyset$ [S1, unofficial].
    *   For each stage $k=1, \dots, K$:
        *   Compute the current reconstruction residual $R_{resid} = I_{gt} - R(G_{k-1})$, where $R(\cdot)$ is the differentiable renderer [S1, unofficial].
        *   The neural network predictor $f_\theta$ takes the residual (or features derived from it) and predicts a new set of Gaussian primitives $\Delta G_k$ [S1, unofficial].
        *   Accumulate the primitives: $G_k = G_{k-1} \cup \Delta G_k$ [S1, unofficial].
        *   An explicit **Stage Control** mechanism activates new primitives only in under-reconstructed regions [S1, unofficial].
    *   The final representation is $G_K$ [S1, unofficial].

2.  **Predict–Optimize–Distill (POD) Training:**
    *   Direct supervision with rendering loss is unstable due to the highly under-constrained mapping from image space to Gaussian space [S1, unofficial].
    *   For each stage $k$:
        *   The predictor outputs $\Delta G_k$ [S1, unofficial].
        *   Create a detached copy of the accumulated set $G_{k-1} \cup \Delta G_k$ [S1, unofficial].
        *   Refine this copy through a few differentiable rendering optimization steps (gradient descent on Gaussian parameters) to obtain a refined set $G_k^*$ [S1, unofficial].
        *   Use $G_k^*$ as a Gaussian-space regression target to supervise the original prediction $\Delta G_k$, updating the predictor parameters [S1, unofficial].
    *   After POD training stabilizes the multi-stage predictor, AIR is jointly finetuned across stages with direct rendering supervision on the whole Gaussian set [S1, unofficial].

3.  **Quantization:**
    *   The predictor is equipped with an image-adaptive quantizer for compact Gaussian storage without per-image post-optimization [S1, unofficial].

**Optimization Objective:**
The goal is to estimate the optimal Gaussian set $G^*$ by minimizing the photometric reconstruction loss [S1, unofficial]:
$$ G^* \in \arg \min_G L_{render}(I_{render}, I_{gt}) $$
where $I_{render} = R(G)$. To account for representation compactness, the smallest Gaussian set satisfying a prescribed fidelity target is sought [S1, unofficial]:
$$ G^* \in \arg \min_G |G| \text{ s.t. } L_{render}(R(G), I_{gt}) \le \epsilon $$

**Parameters:**
*   Encoding time: 160–300 ms on Kodak and DIV2K datasets [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
from typing import List, Tuple

class GaussianPrimitive:
    def __init__(self, mu: torch.Tensor, theta: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, color: torch.Tensor):
        self.mu = mu
        self.theta = theta
        self.s1 = s1
        self.s2 = s2
        self.color = color

    def get_covariance(self) -> torch.Tensor:
        R = torch.tensor([[torch.cos(self.theta), -torch.sin(self.theta)],
                          [torch.sin(self.theta),  torch.cos(self.theta)]])
        S = torch.diag(torch.cat([self.s1, self.s2]))
        return (R @ S) @ (R @ S).T

def render_gaussians(gaussians: List[GaussianPrimitive], image_shape: Tuple[int, int]) -> torch.Tensor:
    H, W = image_shape
    out_img = torch.zeros((H, W, 3), dtype=torch.float32)
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    coords = torch.stack([x.float(), y.float()], dim=-1)
    for g in gaussians:
        d = coords - g.mu.unsqueeze(0).unsqueeze(0)
        Sigma = g.get_covariance()
        Sigma_inv = torch.inverse(Sigma)
        quad = torch.sum(d.unsqueeze(-2) @ Sigma_inv @ d.unsqueeze(-1), dim=-1).squeeze(-1)
        alpha = torch.exp(-0.5 * quad)
        out_img += g.color.unsqueeze(0).unsqueeze(0) * alpha.unsqueeze(-1)
    return out_img

def air_inference(image: torch.Tensor, predictor: nn.Module, num_stages: int) -> List[GaussianPrimitive]:
    gaussians = []
    current_rendered = torch.zeros_like(image)
    for k in range(num_stages):
        residual = image - current_rendered
        new_primitives = predictor(residual)
        gaussians.extend(new_primitives)
        current_rendered = render_gaussians(gaussians, image.shape[:2])
    return gaussians

def air_pod_train_step(image: torch.Tensor, predictor: nn.Module, optimizer: torch.optim.Optimizer, num_opt_steps: int, current_gaussians: List[GaussianPrimitive]) -> List[GaussianPrimitive]:
    optimizer.zero_grad()
    residual = image - render_gaussians(current_gaussians, image.shape[:2])
    new_primitives = predictor(residual)
    accumulated = current_gaussians + new_primitives

    detached_params = [torch.tensor(g.mu.detach().cpu(), requires_grad=True) for g in accumulated]
    detached_colors = [torch.tensor(g.color.detach().cpu(), requires_grad=True) for g in accumulated]
    for _ in range(num_opt_steps):
        detached_gaussians = [GaussianPrimitive(p, torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), c) for p, c in zip(detached_params, detached_colors)]
        rendered_detached = render_gaussians(detached_gaussians, image.shape[:2])
        opt_loss = torch.nn.functional.mse_loss(rendered_detached, image)
        opt_loss.backward()
        with torch.no_grad():
            for p in detached_params: p -= 0.1 * p.grad
            for c in detached_colors: c -= 0.1 * c.grad

    refined_gaussians = [GaussianPrimitive(p, torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), c) for p, c in zip(detached_params, detached_colors)]
    reg_loss = sum(torch.nn.functional.mse_loss(p.mu, r.mu) + torch.nn.functional.mse_loss(p.color, r.color) for p, r in zip(new_primitives, refined_gaussians))
    loss = reg_loss
    loss.backward()
    optimizer.step()
    return current_gaussians + new_primitives
```

## Operating characteristics
*   **Time Complexity:** Encoding time is 160–300 ms on Kodak and DIV2K datasets [S1, unofficial]. This is substantially lower than GaussianImage and Image-GS [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Eliminates per-image test-time optimization; self-supervised; no handcrafted priors; compact storage via image-adaptive quantizer [S1, unofficial].
*   **Limitations:** Direct supervision with rendering loss may lead to unstable optimization, necessitating the POD strategy [S1, unofficial].
*   **When to use:** When fast, high-fidelity image reconstruction is needed without per-image optimization loops [S1, unofficial].

## Background
AIR was proposed by Yuesong Wang [S1, unofficial]. It addresses the limitations of existing 2D Gaussian image reconstruction methods that rely on costly per-image iterative optimization (e.g., GaussianImage, Image-GS) or handcrafted priors (e.g., Instant-GI) [S1, unofficial]. The method builds on the principles of amortized optimization and learned iterative refinement [S1, unofficial].

## Sources
[S1] AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting, https://doi.org/10.48550/arXiv.2605.20820, fetched 2026-10-29 (unofficial)
