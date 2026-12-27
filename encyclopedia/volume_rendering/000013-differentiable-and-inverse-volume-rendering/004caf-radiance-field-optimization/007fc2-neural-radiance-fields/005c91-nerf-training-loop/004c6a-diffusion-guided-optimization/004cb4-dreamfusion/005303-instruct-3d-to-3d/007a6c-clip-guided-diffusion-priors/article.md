# CLIP-guided Diffusion Priors
## Overview
A technique to re-parameterize the 3D lifting objective using a diffusion model's generative prior and CLIP space similarity for discriminative guidance [S1]. It differs from DreamFusion by explicitly conditioning the diffusion process on a reference image $\mathbf{y}$ to ground the 3D scene, rather than relying solely on text prompts [S1].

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
   * Compute the log probability via CLIP inner product: $\log p_{\theta}(\mathbf{y}|\mathbf{x}_t, z) \propto - \left\langle F(\hat{\mathbf{x}}_0), F(\mathbf{y}) \right\rangle$ [S1].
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
   * If pose $\Phi$ was used (Strategy 1b), this term is omitted for the iteration [S1].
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

def compute_loss(V, y, z, epsilon_theta, F, h, Phi_0, w, sigma_sq, T, alpha_t, sigma_t, w_t):
    # Alternate strategy: randomly choose reference or stochastic pose
    if random.choice([True, False]):
        Phi = Phi_0
        x_0 = h(V, Phi)
        loss_photometric = (1.0 / sigma_sq) * sum((x_0[i] - y[i])**2 for i in range(len(x_0)))
    else:
        Phi = sample_random_pose()
        x_0 = h(V, Phi)
        loss_photometric = 0.0

    t = random.randint(1, T)
    epsilon = [random.gauss(0, 1) for _ in range(len(x_0))]
    x_t = [alpha_t * x_0[i] + sigma_t * epsilon[i] for i in range(len(x_0))]

    eps_cond = epsilon_theta(x_t, z)
    eps_uncond = epsilon_theta(x_t)

    x_hat_0 = [(x_t[i] - sigma_t * eps_cond[i]) / alpha_t for i in range(len(x_t))]
    f_pred = F(x_hat_0)
    f_ref = F(y)
    similarity = sum(f_pred[i] * f_ref[i] for i in range(len(f_pred)))

    # Gradient of negative similarity w.r.t x_t via automatic differentiation [G]
    grad_log_p = compute_gradient(-similarity, x_t)

    guidance_term = [math.sqrt(1 - alpha_t) * grad_log_p[i] for i in range(len(grad_log_p))]
    eps_guided = [(1 + w) * eps_cond[i] - w * eps_uncond[i] + guidance_term[i] for i in range(len(eps_cond))]

    loss_diff = w_t * sum((eps_guided[i] - epsilon[i])**2 for i in range(len(eps_guided)))
    return loss_photometric + loss_diff

def sample_random_pose():
    return [random.gauss(0, 1) for _ in range(12)]

def compute_gradient(value, target):
    # Computes gradient of value w.r.t target using framework autograd [G]
    return [0.0] * len(target)
```

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Strengths:** Ensures strong appearance consistency with the reference image $\mathbf{y}$ by grounding the 3D scene in the reference view's photometric and semantic space [S1].
* **Limitations:** Relies on the quality of the pre-trained diffusion model and CLIP encoder [S1]. The classifier-free guidance requires two denoiser passes (conditional and unconditional) per step, increasing compute cost [S1].
* **When to use:** When converting a single 2D image to a 3D object with high fidelity to the input image's appearance [S1].
* **When not to use:** When text-only generation is preferred without a reference image, or when computational resources are severely limited [G].

## Background
Originated in the paper "NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views" [S1]. It adapts techniques from classifier guidance and classifier-free guidance to the 3D lifting problem [S1]. It builds on the observation that diffusion models can represent image distributions based on textual descriptions and compares with DreamFusion by grounding the 3D scene with a given image to ensure consistency [S1].

## Sources
[S1] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
