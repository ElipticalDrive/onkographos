# Probabilistic Diffusion Prior for 3D Reconstruction

Also called: NeuralLift-360 Objective Derivation, Pose Conditioned Latent Model, Probabilistic-Driven 3D Lifting

## Overview
This method reconstructs a 3D scene $\mathbf{V}$ from a single reference image $\mathbf{y}$ and a text description $\mathbf{z}$ by maximizing the log-posterior probability $p(\mathbf{V}|\mathbf{y},\mathbf{z})$ [S1]. It differs from standard NeRF optimization by explicitly modeling camera pose $\Phi$ as a latent variable to derive an Evidence Lower Bound (ELBO) that separates the optimization into a referenced loss (matching the input image) and a non-referenced loss (regularizing novel views via a diffusion prior) [S1]. Unlike [RealFusion](19239-realfusion.md) which uses Score Distillation Sampling (SDS) directly on the radiance field, this method formulates the guidance as a probabilistic objective derived from Bayes' rule, allowing for classifier-free guidance and specific camera sampling strategies [S1].

## How it works

### Inputs and Outputs
*   **Inputs:**
    *   Single reference image $\mathbf{y} \in \mathbb{R}^N$ [S1].
    *   Text description $\mathbf{z} \in \mathbb{R}^D$ [S1].
    *   Pre-trained text-to-image diffusion model $\epsilon_\theta(\cdot|\cdot)$ [S1].
    *   Pre-trained CLIP image encoder $F(\cdot)$ [S1].
    *   Monocular depth estimator $G(\cdot)$ [S1].
*   **Outputs:**
    *   3D scene representation $\mathbf{V}$ (parameterized as a NeRF or radiance volume) [S1].

### Data Structures
*   **Scene Representation $\mathbf{V}$:** A neural network (e.g., MLP) that takes a 3D coordinate $\mathbf{x}$ and viewing direction $\mathbf{d}$ as input and outputs volume density $\sigma(\mathbf{x})$ and color $\mathbf{c}$ (or albedo $\boldsymbol{\rho}$ and normal $\mathbf{n}$ if using lighting augmentation) [S1].
*   **Camera Pose $\Phi$:** A latent variable in $\mathbb{SO}(3) \times \mathbb{R}^3$ representing rotation and translation [S1].
*   **Diffusion State:** At timestep $t$, the noisy image $\mathbf{x}_t$ is computed from the clean rendered image $h(\mathbf{V}, \Phi)$ using forward diffusion process parameters $\alpha_t, \sigma_t$ [S1].

### Parameters
*   $\lambda$: Probability parameter for the Bernoulli switch $B$ in camera sampling strategy, controlling the balance between diffusion loss and reference likelihood [S1].
*   $\omega$: Guidance strength of the classifier in classifier-free guidance [S1].
*   $\sigma^2$: Variance parameter in the Gaussian likelihood $\mathcal{N}(h(\mathbf{V}, \Phi)|\mathbf{y}, \sigma^2 \mathbf{I})$ for reference image matching [S1].
*   $T$: Total number of diffusion timesteps.
*   $w(t)$: Time-dependent weighting coefficient for the diffusion loss [S1].
*   Typical values for $\lambda, \omega, \sigma^2$ are not given in the sources.

### Numbered Steps
1.  **Initialize** the scene representation $\mathbf{V}$ and set optimization hyperparameters $\lambda, \omega, \sigma^2$ [S1].
2.  **Sample Camera Pose:** At each training step, sample a Bernoulli random variable $B \sim \text{Bern}(\lambda)$ [S1].
    *   If $B=1$: Sample camera pose $\Phi$ uniformly over a unit sphere looking at the origin (object-centric assumption) [S1].
    *   If $B=0$: Set camera pose $\Phi = \Phi_0$, where $\Phi_0$ is the fixed pose associated with the reference image $\mathbf{y}$ [S1].
3.  **Render Scene:** Compute the rendered image $\hat{\mathbf{y}} = h(\mathbf{V}, \Phi)$ using volume rendering [S1].
    *   *Note:* If using Lighting Augmentation, render albedo $\boldsymbol{\rho}$ and normal $\hat{\mathbf{n}}$ instead of direct color [S1].
4.  **Compute Referenced Loss (if $B=0$):**
    *   Calculate the likelihood term assuming a Gaussian distribution: $p_\theta(h(\mathbf{V}, \Phi)|\mathbf{y}, \mathbf{z}, B = 0) = \mathcal{N}(h(\mathbf{V}, \Phi)|\mathbf{y}, \sigma^2 \mathbf{I})$ [S1].
    *   The loss contribution is proportional to $\|h(\mathbf{V}, \Phi_0) - \mathbf{y}\|_2^2$ [S1].
    *   *Optional Pseudo-Depth Supervision:* If $B=0$, also render depth $\mathbf{d}$ [S1]. Compute ranking loss $\mathcal{L}_{\text{ranking}}(\mathbf{d}, G(\mathbf{y}))$ where $G(\mathbf{y})$ is the estimated depth from the reference image [S1]. This acts as a regularization term $p(\mathbf{d}|\mathbf{y}) \propto \exp(-\mathcal{L}_{\text{ranking}})$ [S1].
5.  **Compute Non-Referenced Loss (if $B=1$):**
    *   This term approximates $\log p(h(\mathbf{V}, \Phi)|\mathbf{z})$ using a diffusion model surrogate [S1].
    *   Sample a noise vector $\epsilon \sim \mathcal{N}(0, \mathbf{I})$ and timestep $t$ [S1].
    *   Compute the noisy image $\mathbf{x}_t = \alpha_t h(\mathbf{V}, \Phi) + \sigma_t \epsilon$ [S1].
    *   Compute the score function $\epsilon_\theta(\mathbf{x}_t|\mathbf{y}, \mathbf{z})$ using classifier-free guidance (see Formula 34 below) [S1].
    *   Compute the diffusion loss $\mathcal{L}_{diff}$ (see Formula 30 below) [S1].
6.  **Aggregate Loss:** Combine the losses based on the Bernoulli switch:
    $$ \mathcal{L}_{total} \leq \lambda \mathcal{L}_{diff} + (1 - \lambda) \frac{1}{\sigma^2} \|h(\mathbf{V}, \Phi_0) - \mathbf{y}\|_2^2 $$
    *Note: The sources provide an upper bound inequality for the total objective [S1].*
7.  **Update:** Perform gradient descent on $\mathbf{V}$ to minimize $\mathcal{L}_{total}$ [S1].

### Formulas

**1. Log-Posterior Decomposition:**
$$ \log p(\mathbf{V} | \mathbf{y}, \mathbf{z}) = \log p(\mathbf{y} | \mathbf{V}, \mathbf{z}) + \log p(\mathbf{V} | \mathbf{z}) + \text{const.} \quad (16) $$
Where const. is the evidence term, a constant [S1].

**2. Likelihood with Latent Camera Pose:**
Introducing $\Phi$ as a latent variable:
$$ p(\mathbf{y} | \mathbf{V}, \mathbf{z}) = \int p(\mathbf{y} | \mathbf{V}, \Phi, \mathbf{z}) p(\Phi | \mathbf{V}, \mathbf{z}) d\Phi \quad (17) $$
Assuming $\Phi$ is independent of $\mathbf{z}$:
$$ = \int p(\mathbf{y} | \mathbf{V}, \Phi, \mathbf{z}) \frac{p(\mathbf{V} | \Phi, \mathbf{z}) p(\Phi)}{p(\mathbf{V} | \mathbf{z})} d\Phi \quad (19) $$

**3. ELBO Training Objective:**
$$ \mathcal{L} = -\mathbb{E}_{\Phi} \left[ \log p(\mathbf{y} | h(\mathbf{V}, \Phi), \mathbf{z}) + \log p(h(\mathbf{V}, \Phi) | \mathbf{z}) \right] \quad (23) $$
Where $h(\mathbf{V}, \Phi)$ is the rendering function. The first term is the **referenced loss** and the second is the **non-referenced loss** [S1].

**4. Diffusion Loss Surrogate:**
$$ \mathcal{L}_{diff} = - \sum_{t=1}^T w(t) \mathbb{E}_{\Phi, \epsilon} \left[ \|\epsilon_\theta(\alpha_t h(\mathbf{V}, \Phi) + \sigma_t \epsilon | \mathbf{y}, \mathbf{z}) - \epsilon\|_2^2 \right] \quad (30) $$
Where $\epsilon_\theta$ is the score function [S1].

**5. Classifier-Free Guidance Score:**
$$ \epsilon_\theta(\mathbf{x} | \mathbf{y}, \mathbf{z}) = \nabla \log p_\theta(\mathbf{y} | \mathbf{x}, \mathbf{z}) + (1 + \omega) \epsilon_\theta(\mathbf{x} | \mathbf{z}) - \omega \epsilon_\theta(\mathbf{x}) \quad (34) $$
Where $\omega$ is the guidance strength [S1].

**6. CLIP Similarity Guidance Term:**
The term $\nabla \log p_\theta(\mathbf{y} | \mathbf{x}, \mathbf{z})$ is implemented using CLIP embeddings:
$$ p_\theta(\mathbf{y} | \mathbf{x}_t, \mathbf{z}) \propto \exp \left[ -\phi \left( \frac{\mathbf{x}_t - \sigma_t \epsilon_\theta(\mathbf{x}_t | \mathbf{z})}{\alpha_t}, \mathbf{y} \right) \right] \quad (35) $$
With $\phi(\mathbf{x}, \mathbf{y}) = \langle \mathbf{x}, \mathbf{y} \rangle$ (inner product in CLIP space) [S1].
The gradient penalty becomes:
$$ \log p_\theta(\mathbf{y} | \mathbf{x}_t, \mathbf{z}) \propto - \left\langle F \left( \frac{\mathbf{x}_t - \sigma_t \epsilon_\theta(\mathbf{x}_t | \mathbf{z})}{\alpha_t} \right), F(\mathbf{y}) \right\rangle \quad (36) $$
Where $F(\cdot)$ is the CLIP image encoder [S1].

**7. Final Combined Objective:**
$$ \mathcal{L}_{total} \leq \lambda \mathcal{L}_{diff} + (1 - \lambda) \frac{1}{\sigma^2} \|h(\mathbf{V}, \Phi_0) - \mathbf{y}\|_2^2 \quad (40) $$

**8. Lighting Augmentation (Optional):**
Surface normal estimation:
$$ \hat{\mathbf{n}}(\mathbf{x}) = -\frac{\nabla \sigma(\mathbf{x})}{\|\nabla \sigma(\mathbf{x})\|} \quad (43) $$
Color rendering with diffuse shading:
$$ \mathbf{c} = \boldsymbol{\rho} \circ (\ell_\rho \circ \max(0, \mathbf{n} \cdot (\ell - \boldsymbol{\mu})/\|\ell - \boldsymbol{\mu}\|) + \ell_a) \quad (44) $$
Where $\ell$ is light direction, $\boldsymbol{\mu}$ is light position, $\ell_\rho$ is light color, $\ell_a$ is ambient light, and $\boldsymbol{\rho}$ is albedo [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def sample_unit_sphere_pose():
    # Sample theta in [0, 2pi], phi in [0, pi]
    theta = torch.rand(1) * 2 * torch.pi
    phi = torch.rand(1) * torch.pi
    # Position on unit sphere
    x = torch.sin(phi) * torch.cos(theta)
    y = torch.sin(phi) * torch.sin(theta)
    z = torch.cos(phi)
    # Camera looks at origin (0,0,0)
    return {'position': torch.tensor([x, y, z]), 'target': torch.tensor([0.0, 0.0, 0.0])}

def get_diffusion_params(t, T=1000):
    # Standard linear noise schedule [G]
    alpha_bar = 1.0 - torch.linspace(0, 1, T)[t]
    alpha_t = torch.sqrt(alpha_bar)
    sigma_t = torch.sqrt(1.0 - alpha_bar)
    return alpha_t, sigma_t

def ranking_loss(depth_pred, depth_est):
    # Pairwise ranking loss [G]
    idx = torch.randperm(depth_pred.numel())
    d1, d2 = depth_pred[idx[:len(idx)//2]], depth_pred[idx[len(idx)//2:]]
    e1, e2 = depth_est[idx[:len(idx)//2]], depth_est[idx[len(idx)//2:]]
    return F.mse_loss(d1 * e2, d2 * e1)

def get_reference_camera_pose():
    # Fixed pose associated with reference image [G]
    return {'position': torch.tensor([0.0, 0.0, 1.0]), 'target': torch.tensor([0.0, 0.0, 0.0])}

def diffusion_model_predict_noise(x, t, prompt):
    # Standard U-Net noise prediction network [G]
    # Returns epsilon_theta(x|prompt)
    pass

def probabilistic_diffusion_prior_step(
    V, y, z, diffusion_model, clip_encoder, depth_estimator,
    lambda_param, omega, sigma_sq, T, w
):
    # 1. Sample Bernoulli switch
    B = torch.bernoulli(torch.tensor(lambda_param)).item()

    if B == 1:
        # Sample camera pose on unit sphere
        Phi = sample_unit_sphere_pose()
        # Render scene
        rendered_img = V.render(Phi)

        # Sample timestep and noise
        t = torch.randint(0, T, (1,)).item()
        alpha_t, sigma_t = get_diffusion_params(t, T)
        epsilon = torch.randn_like(rendered_img)

        # Create noisy image
        x_t = alpha_t * rendered_img + sigma_t * epsilon

        # Compute unconditional score: epsilon_theta(x|z)
        eps_uncond = diffusion_model_predict_noise(x_t, t, z)

        # Reconstruct clean image estimate for CLIP guidance
        x_0_hat = (x_t - sigma_t * eps_uncond) / alpha_t

        # Compute CLIP embeddings
        emb_x = clip_encoder.encode(x_0_hat)
        emb_y = clip_encoder.encode(y)

        # Compute similarity: <F(x_0_hat), F(y)>
        similarity = torch.dot(emb_x.flatten(), emb_y.flatten())

        # Compute gradient of similarity w.r.t x_0_hat
        x_0_hat.requires_grad_(True)
        grad_sim = torch.autograd.grad(similarity, x_0_hat, retain_graph=True)[0]
        # Chain rule: d/dx_t = d/dx_0_hat * d(x_0_hat)/dx_t = grad_sim * (1/alpha_t)
        # Eq 36: log p(y|x,z) proportional to -<F(x_0), F(y)>
        grad_log_p_y_xz = -grad_sim / alpha_t

        # Compute unconditional score without text (epsilon_theta(x))
        eps_no_text = diffusion_model_predict_noise(x_t, t, "")

        # Combine according to Eq 34: epsilon_theta(x|y,z) = grad_log_p + (1+omega)*eps_uncond - omega*eps_no_text
        eps_cond = grad_log_p_y_xz + (1 + omega) * eps_uncond - omega * eps_no_text

        # Compute diffusion loss (Eq 30)
        loss_diff = -w[t] * F.mse_loss(eps_cond, epsilon)

        return loss_diff

    else: # B == 0
        Phi_0 = get_reference_camera_pose()
        rendered_img = V.render(Phi_0)

        # Reference likelihood loss (Eq 37, 40)
        loss_ref = (1.0 / sigma_sq) * F.mse_loss(rendered_img, y)

        # Pseudo-Depth Supervision
        depth_map = V.render_depth(Phi_0)
        est_depth_y = depth_estimator(y)
        loss_depth = ranking_loss(depth_map, est_depth_y)

        # Combined B=0 loss (Eq 42, 40)
        total_loss_b0 = loss_ref + loss_depth
        return total_loss_b0
```

### Edge Cases and Pitfalls
*   **Assumption Validity:** The ELBO derivation assumes the camera pose $\Phi$ is independent of the text description $\mathbf{z}$ [S1]. If this assumption fails, the derivation may not hold strictly.
*   **Scene Scale:** The camera sampling is restricted to a unit sphere looking at the origin, which is suitable for object-centric tasks but may fail for large-scale scene reconstruction [S1].
*   **Geometry Quality:** Without regularization, the NeRF model can generate arbitrary geometry; lighting augmentation with surface normal supervision is required to improve geometry quality [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by diffusion model inference and CLIP encoding at each training step. The number of steps depends on the diffusion process length $T$ and the number of optimization iterations [G].
*   **Memory Complexity:** Requires storing the NeRF parameters $\mathbf{V}$, the diffusion model parameters, and the CLIP encoder parameters. Intermediate tensors for the diffusion process ($\mathbf{x}_t$, gradients) also consume memory [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** The method scales with the complexity of the diffusion model and the resolution of the rendered images [G].
*   **Strengths:**
    *   Provides a principled probabilistic framework for 3D reconstruction from a single image [S1].
    *   Allows for flexible camera sampling and integration of various priors (depth, normals) [S1].
    *   Uses classifier-free guidance for better control over the generation quality [S1].
*   **Limitations:**
    *   Computationally expensive due to the need for diffusion model sampling and CLIP encoding at every step [S1].
    *   Relies on the quality of the pre-trained diffusion model and CLIP encoder [S1].
    *   The assumption of object-centric camera poses limits applicability to large scenes [S1].
*   **When to Use:** Suitable for reconstructing 3D objects from a single image with a text description [S1].
*   **When Not to Use:** Not suitable for large-scale scene reconstruction or when computational resources are limited [G].

## Background
*   **Origin:** The method is introduced in "NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views" [S1].
*   **History:** It builds upon previous work in differentiable rendering and diffusion models for 3D generation, such as DreamFusion and RefNeRF [S1].
*   **Usage:** Used for single-image 3D reconstruction tasks, particularly for object-centric scenes [S1].

## Sources
[S1] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
