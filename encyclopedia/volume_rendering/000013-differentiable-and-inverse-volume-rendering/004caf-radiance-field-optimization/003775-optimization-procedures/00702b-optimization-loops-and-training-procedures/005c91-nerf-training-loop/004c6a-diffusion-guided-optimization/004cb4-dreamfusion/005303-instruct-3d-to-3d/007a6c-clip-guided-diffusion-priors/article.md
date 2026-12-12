# CLIP-guided Diffusion Priors
## Overview
A technique to re-parameterize the 3D lifting objective using a diffusion model's generative prior and CLIP space similarity for discriminative guidance [S1]. It differs from DreamFusion by explicitly conditioning the diffusion process on a reference image $\mathbf{y}$ to ensure appearance consistency, rather than relying solely on text prompts [S1].

## How it works
**Inputs:**
* $\mathbf{V}$: 3D scene representation (e.g., NeRF parameters).
* $\mathbf{y}$: Reference 2D image tensor.
* $z$: Text prompt string.
* $\epsilon_{\theta}(\cdot; \cdot)$: Pre-trained diffusion model denoiser.
* $F(\cdot)$: CLIP image encoder.
* $h(\mathbf{V}, \Phi)$: Rendering function producing an image from volume $\mathbf{V}$ at camera pose $\Phi$.
* $T$: Total number of diffusion timesteps.
* $w$: Classifier guidance strength hyper-parameter.
* $\sigma^2$: Photometric loss variance hyper-parameter.
* $\alpha_t, \sigma_t$: Noise schedule coefficients for timestep $t$.
* $w(t)$: Timestep-dependent weight.

**Outputs:**
* Gradients for $\mathbf{V}$ to minimize the combined loss $\mathcal{L}$ [S1].

**Data Structures:**
* $\mathbf{x}_t$: Noisy image tensor at timestep $t$.
* $\hat{\mathbf{x}}_0$: Denoised estimate of the clean image.
* $f_{\text{pred}}, f_{\text{ref}}$: CLIP embeddings for predicted and reference images.

**Steps:**
1. **Sample Camera Pose:** Alternate between two strategies per training iteration [S1]: (a) Fix a reference pose $\Phi_0$ corresponding to the reference image $\mathbf{y}$, or (b) Stochastically sample a random pose $\Phi$ [S1].
2. **Render Image:** Compute the rendered image $\mathbf{x}_0 = h(\mathbf{V}, \Phi)$ [S1].
3. **Diffusion Loss ($\mathcal{L}_{\text{diff}}$):**
   * Sample timestep $t \sim \mathcal{U}\{1, \dots, T\}$ and noise $\epsilon \sim \mathcal{N}(0, I)$ [S1].
   * Compute noisy image: $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \epsilon$ [S1].
   * Compute the denoised estimate of the clean image: $\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sigma_t \epsilon_{\theta}(\mathbf{x}_t; z)}{\alpha_t}$ [S1].
   * Compute CLIP embeddings: $f_{\text{pred}} = F(\hat{\mathbf{x}}_0)$ and $f_{\text{ref}} = F(\mathbf{y})$ [S1].
   * Compute the discriminative score term using the inner product: $\nabla \log p_{\theta}(\mathbf{y}|\mathbf{x}_t, z) \propto - \left\langle F \left( \frac{\mathbf{x}_t - \sigma_t \epsilon_{\theta}(\mathbf{x}_t; z)}{\alpha_t} \right), F(\mathbf{y}) \right\rangle$ [S1].
   * Compute the modified score function (classifier-free guidance with reference):
     $$ \epsilon_{\theta}(\mathbf{x}_t; \mathbf{y}, z) = (1 + w) \epsilon_{\theta}(\mathbf{x}_t; z) - w \epsilon_{\theta}(\mathbf{x}_t) + \sqrt{1 - \alpha_t} \nabla \log p_{\theta}(\mathbf{y}|\mathbf{x}_t, z) $$
     [S1]
   * Compute the diffusion loss:
     $$ \mathcal{L}_{\text{diff}} = w(t) \| \epsilon_{\theta}(\mathbf{x}_t; \mathbf{y}, z) - \epsilon \|_2^2 $$
     [S1]
4. **Photometric Loss ($\mathcal{L}_{\text{photometric}}$):**
   * If pose $\Phi_0$ was used (Strategy 1a), compute:
     $$ \mathcal{L}_{\text{photometric}} = \frac{1}{\sigma^2} \| h(\mathbf{V}, \Phi_0) - \mathbf{y} \|_2^2 $$
     [S1]
   * If pose $\Phi$ was used (Strategy 1b), this term is not applied, relying on the diffusion prior for consistency [S1].
5. **Combine Loss:**
   $$ \mathcal{L} = \mathcal{L}_{\text{photometric}} + \mathcal{L}_{\text{diff}} $$
   [S1]
6. **Update:** Perform gradient descent on $\mathbf{V}$ using $\mathcal{L}$ [S1].

**Parameters:**
* $w$: Classifier guidance strength. Value not given in the sources.
* $\sigma^2$: Photometric loss variance. Value not given in the sources.
* $t$: Sampled uniformly from $\{1, \dots, T\}$ [S1].

**Edge Cases & Pitfalls:**
* Precision: The inner product similarity metric requires stable gradient computation through the CLIP encoder and the linear combination in $\hat{\mathbf{x}}_0$ [S1].
* Boundaries: The noise schedule coefficients $\alpha_t$ and $\sigma_t$ must satisfy $\alpha_t^2 + \sigma_t^2 = 1$ for standard diffusion models [G].
* Degenerate input: If the reference image $\mathbf{y}$ is missing, the method falls back to text-only guidance by setting the discriminative term to zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def compute_clip_guided_diffusion_loss(V, y, z, epsilon_theta, F, h, Phi_0, w, sigma_sq, T, alpha_t, sigma_t, w_t):
    # Strategy 1: Photometric loss on reference view
    x_0_ref = h(V, Phi_0)
    loss_photometric = (1.0 / sigma_sq) * sum((x_0_ref - y) ** 2)

    # Strategy 2: Diffusion loss on stochastic view
    Phi_rand = sample_random_pose()
    x_0_rand = h(V, Phi_rand)

    # Sample timestep and noise
    t = random.randint(1, T)
    epsilon_noise = [random.gauss(0, 1) for _ in range(len(x_0_rand))]

    # Create noisy image
    x_t = [alpha_t * x + sigma_t * e for x, e in zip(x_0_rand, epsilon_noise)]

    # Get unconditional and conditional denoiser predictions
    eps_cond = epsilon_theta(x_t, z)
    eps_uncond = epsilon_theta(x_t)

    # Compute denoised estimate for CLIP comparison
    x_hat_0 = [(x - sigma_t * e) / alpha_t for x, e in zip(x_t, eps_cond)]

    # Compute CLIP embeddings
    f_pred = F(x_hat_0)
    f_ref = F(y)

    # Compute CLIP similarity (inner product)
    similarity = sum(f * f_r for f, f_r in zip(f_pred, f_ref))

    # Compute gradient of negative similarity w.r.t x_t
    # This approximates grad log p(y|x_t, z)
    grad_log_p = compute_gradient(-similarity, x_t)

    # The guidance term in the score function
    guidance_term = [math.sqrt(1 - alpha_t) * g for g in grad_log_p]

    # Compute modified score
    eps_guided = [(1 + w) * ec - w * eu + gt for ec, eu, gt in zip(eps_cond, eps_uncond, guidance_term)]

    # Compute diffusion loss
    loss_diff = w_t * sum((eg - e) ** 2 for eg, e in zip(eps_guided, epsilon_noise))

    # Total loss
    loss = loss_photometric + loss_diff
    return loss

def sample_random_pose():
    return [random.gauss(0, 1) for _ in range(12)]

def compute_gradient(value, target):
    # Computes the gradient of value with respect to target via automatic differentiation
    # In practice, this is handled by the deep learning framework's autograd engine.
    return [0.0] * len(target) # Framework autograd stub
```

## Operating characteristics
* **Time Complexity:** Dominated by the rendering step $h(\mathbf{V}, \Phi)$ and the diffusion model inference $\epsilon_{\theta}$ [S1]. Each iteration requires at least one render and one denoiser pass, plus CLIP encoding [G].
* **Memory Complexity:** Requires storing the 3D volume $\mathbf{V}$, the reference image $\mathbf{y}$, and intermediate tensors for the diffusion process [G].
* **Strengths:** Ensures strong appearance consistency with the reference image $\mathbf{y}$ by grounding the 3D scene in the reference view's photometric and semantic space [S1].
* **Limitations:** Relies on the quality of the pre-trained diffusion model and CLIP encoder [S1]. The classifier-free guidance requires two denoiser passes (conditional and unconditional) per step, increasing compute cost [S1].
* **When to use:** When converting a single 2D image to a 3D object with high fidelity to the input image's appearance [S1].
* **When not to use:** When text-only generation is preferred without a reference image, or when computational resources are severely limited [G].

## Background
Originated in the paper "NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views" [S1]. It adapts techniques from classifier guidance and classifier-free guidance to the 3D lifting problem [S1]. It builds on the observation that diffusion models can represent image distributions based on textual descriptions and extends DreamFusion by incorporating a reference image $\mathbf{y}$ to ensure consistency [S1].

## Sources
[S1] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
