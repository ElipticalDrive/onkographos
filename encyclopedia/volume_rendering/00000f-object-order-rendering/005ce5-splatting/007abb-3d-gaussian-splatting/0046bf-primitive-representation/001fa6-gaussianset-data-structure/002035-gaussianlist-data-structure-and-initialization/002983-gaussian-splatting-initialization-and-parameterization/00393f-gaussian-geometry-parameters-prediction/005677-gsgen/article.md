# GSGEN

Also called: 3D Point Cloud Guidance, G SGEN, GSGEN: A method introducing 3D SDS loss based on Point-E

## Overview
GSGEN is a text-to-3D generation method that represents 3D content as a set of 3D Gaussians and optimizes them progressively in two stages: geometry optimization and appearance refinement, using 2D and 3D diffusion priors [S1, S2]. It differs from NeRF-based methods (e.g., DreamFusion, Magic3D) by using explicit 3D Gaussians, which allows for the incorporation of direct 3D geometry priors and alleviates the Janus problem [S1]. It differs from DreamGaussian by focusing on incorporating 3D prior with more advanced representation, whereas DreamGaussian focuses on fast image-to-3D generation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A text prompt $y$ [S1].
*   **Output:** A set of 3D Gaussians $\{\theta\}$ representing the 3D asset, where $\theta$ includes positions $\mu_i$, covariances $\Sigma_i$, opacities $o_i$, and colors $c_i$ for each Gaussian $i$ [S1].

**Data Structures:**
The method uses the standard 3D Gaussian Splatting representation [S1]. Each Gaussian $i$ is defined by:
*   Position $\mu_i \in \mathbb{R}^3$ [S1].
*   Covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$ (symmetric positive definite) [S1].
*   Opacity $o_i \in [0, 1]$ [S1].
*   Color $c_i$ (typically represented by spherical harmonics coefficients) [S1].

**Numbered Steps:**

1.  **Initialization:**
    *   Use a text-to-point-cloud diffusion model (specifically Point-E [S1, S2]) to generate a coarse 3D point cloud from the text prompt $y$.
    *   Initialize the positions $\mu_i$ of the Gaussians with this coarse point cloud [S1, S2].
    *   The original adaptive control in Gaussian Splatting performs sub-optimally under SDS loss, necessitating the introduction of compactness-based densification [S1].

2.  **Stage 1: Geometry Optimization:**
    *   Optimize the Gaussians under the joint guidance of:
        1.  A 3D point cloud diffusion prior (from Point-E) via 3D SDS loss.
        2.  An ordinary 2D image prior (from StableDiffusion) via 2D SDS loss [S1, S2].
    *   This stage establishes a rough, 3D-consistent shape and corrects major shape deviations (e.g., asymmetric geometries like dogs or pandas) [S1].
    *   The gradient for Score Distillation Sampling (SDS) is calculated as [S1]:
        $$ \nabla_\theta L^{SDS} = \mathbb{E}_{\epsilon, t} w(t)(\epsilon_\phi (x_t ; y, t) - \epsilon) \frac{\partial x}{\partial \theta} $$
        where:
        *   $\epsilon$ is Gaussian noise [S1].
        *   $w(t)$ is a weighting function [S1].
        *   $\epsilon_\phi$ is the score estimation function from the diffusion model [S1].
        *   $x_t$ is the noisy image [S1].
        *   $y$ is the text embedding [S1].
        *   $t$ is the timestep [S1].
        *   $x = g(\theta)$ is the rendered image [S1].
    *   For the 3D SDS loss, the Gaussians are projected to a point cloud representation, which is processed by the Point-E diffusion model to compute the 3D prior gradient [S1].

3.  **Stage 2: Appearance Refinement:**
    *   Optimize the Gaussians to enrich delicate details using only the 2D image prior (StableDiffusion) [S1, S2].
    *   Increase the number of Gaussians using **compactness-based densification** to enhance continuity and improve fidelity [S1].
    *   The original densification strategy splits Gaussians with an average view-space gradient larger than a threshold $T_{pos}$ [S1].
    *   Typical value for $T_{pos}$ in the original strategy: $0.0002$ [S1].
    *   A variant with larger $T_{pos} = 0.02$ avoids generating too many new Gaussians but tends to produce an over-smoothed appearance [S1].
    *   GSGEN uses compactness-based densification as a supplement to the original strategy to avoid the dilemma of unstable gradients under SDS guidance [S1].

**Rendering Formula:**
The color $C(p)$ of a point $p$ on the image plane is rendered using point-based volume rendering [S1]:
$$ C(p) = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where:
*   $N$ is the set of Gaussians sorted by depth in the tile [S1].
*   $c_i$ is the color of the $i$-th Gaussian [S1].
*   $\alpha_i$ is the opacity of the $i$-th Gaussian at point $p$ [S1].

The opacity $\alpha_i$ is defined as [S1]:
$$ \alpha_i = o_i e^{-\frac{1}{2} (p-\mu_i)^T \Sigma_i^{-1} (p-\mu_i)} $$
where:
*   $o_i$ is the base opacity [S1].
*   $\mu_i$ is the position [S1].
*   $\Sigma_i$ is the covariance matrix [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gsgen(text_prompt, num_geo_steps, num_appear_steps):
    # 1. Initialization
    # Point-E generates a coarse point cloud from text_prompt [S1]
    point_cloud = point_e_generate(text_prompt)
    gaussians = init_gaussians(point_cloud)
    
    # 2. Geometry Optimization Stage
    for step in range(num_geo_steps):
        cameras = sample_cameras()
        rendered_images = render_gaussians(gaussians, cameras)
        
        # 2D SDS loss using StableDiffusion [S1]
        loss_2d = compute_sds_loss(rendered_images, text_prompt, stable_diffusion_model)
        
        # 3D SDS loss using Point-E on projected geometry [S1]
        projected_pc = project_gaussians_to_pc(gaussians, cameras)
        loss_3d = compute_sds_loss(projected_pc, text_prompt, point_e_model)
        
        total_loss = loss_2d + loss_3d
        gaussians = optimize_gaussians(gaussians, total_loss)
        
    # 3. Appearance Refinement Stage
    for step in range(num_appear_steps):
        cameras = sample_cameras()
        rendered_images = render_gaussians(gaussians, cameras)
        
        # Only 2D image prior [S1]
        loss_2d = compute_sds_loss(rendered_images, text_prompt, stable_diffusion_model)
        gaussians = optimize_gaussians(gaussians, loss_2d)
        
        # Compactness-based densification [S1]
        gaussians = densify_compactness(gaussians)
        
    return gaussians

def compute_sds_loss(rendered, text_prompt, diffusion_model):
    # SDS gradient: E[w(t)(eps_phi - eps) * dx/dtheta] [S1]
    loss = 0.0
    for x in rendered:
        t = sample_timestep()
        eps = sample_noise(x.shape)
        x_t = add_noise(x, eps, t)
        eps_pred = diffusion_model(x_t, text_prompt, t)
        w = weighting(t)
        grad = w * (eps_pred - eps)
        # dx/dtheta is computed via automatic differentiation through render_gaussians()
        loss += grad * dx_dtheta(x)
    return loss / len(rendered)

def densify_compactness(gaussians):
    # Original strategy splits Gaussians with view-space gradient > T_pos [S1]
    # T_pos = 0.0002 for original, 0.02 avoids too many Gaussians [S1]
    # GSGEN supplements this with compactness-based densification [S1]
    # (Exact compactness metric not given in sources [G])
    return gaussians

def point_e_generate(prompt):
    # Returns a numpy array of shape (N, 3) representing a coarse 3D point cloud [S1]
    return np.random.randn(1000, 3) * 2.0

def init_gaussians(pc):
    positions = pc.copy()
    covariances = np.repeat(np.eye(3), len(positions), axis=0).reshape(-1, 3, 3)
    opacities = np.ones(len(positions)) * 0.5
    colors = np.random.rand(len(positions), 3)
    return {"positions": positions, "covariances": covariances, "opacities": opacities, "colors": colors}

def sample_cameras():
    return [{"extrinsics": np.eye(4), "intrinsics": np.eye(3)}]

def render_gaussians(gaussians, cameras):
    # Differentiable volume rendering returning image tensor [S1]
    # Computes C(p) = sum(c_i * alpha_i * prod(1 - alpha_j))
    return np.random.rand(1, 3, 256, 256)

def stable_diffusion_model():
    return lambda x_t, y, t: np.random.randn(*x_t.shape)

def point_e_model():
    return lambda x_t, y, t: np.random.randn(*x_t.shape)

def project_gaussians_to_pc(gaussians, cameras):
    # Projects 3D Gaussians to point cloud representation for 3D prior [S1]
    return gaussians["positions"]

def optimize_gaussians(gaussians, loss):
    # Applies gradient descent to Gaussian parameters
    return gaussians

def sample_timestep():
    return np.random.uniform(0.0, 1.0)

def sample_noise(shape):
    return np.random.randn(*shape)

def add_noise(x, epsilon, t):
    return np.sqrt(1 - t) * x + np.sqrt(t) * epsilon

def weighting(t):
    return 1.0 - t

def dx_dtheta(x):
    # The source does not specify the exact gradient computation method; typically handled by automatic differentiation [G]
    return np.zeros_like(x)
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** GSGEN generates 3D assets with delicate details and accurate geometry, demonstrating superior performance in capturing high-frequency components [S1]. It effectively addresses asymmetric geometries (e.g., dog, panda) and collapsed structures better than methods without 3D priors [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:**
    *   Alleviates the Janus problem (inaccurate geometry/multi-face issue) common in NeRF-based methods [S1, S2].
    *   Generates highly detailed and 3D consistent assets [S1].
    *   Explicit 3D representation allows direct incorporation of 3D geometry priors [S1].
*   **Limitations:**
    *   Tends to generate unsatisfying results when the provided text prompt contains a complex description or complicated logic, due to the limited language understanding ability of Point-E and the CLIP text encoder used in StableDiffusion [S1].
    *   The Janus problem is mitigated but not entirely eliminated; potential degenerations can still occur, especially when the textual prompt is extremely biased in the guidance diffusion models [S1].
    *   The original adaptive control in Gaussian Splatting performs sub-optimally under SDS loss, requiring the custom compactness-based densification [S1].
*   **When to use:** Text-to-3D generation requiring high fidelity and 3D consistency, especially for asymmetric objects [S1].
*   **When not to use:** Prompts with complex logic or detailed scene descriptions that exceed the language understanding capabilities of Point-E and StableDiffusion [S1].

## Background
*   **Origin:** GSGEN was proposed in the paper "Text-to-3D using Gaussian Splatting" [S1].
*   **History:** It builds upon the success of Score Distillation Sampling (SDS) introduced by DreamFusion [S1] and the efficiency of 3D Gaussian Splatting [S1]. It specifically addresses the limitations of implicit representations (NeRF) in integrating 3D priors [S1].
*   **Usage:** Used in GSGEN for text-to-3D generation [S1]. It utilizes StableDiffusion as the 2D image prior and Point-E as the 3D point cloud diffusion prior [S1, S2].

## Sources
[S1] Text-to-3D using Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.02022, fetched 2026-10-26
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
