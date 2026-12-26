# Inverse Projection for Single-View Reconstruction

Also called: Frequency/Phase Optimization, pi-GAN Inverse Projection

## Overview
Inverse Projection for Single-View Reconstruction is a technique that performs single-view 3D reconstruction by optimizing the periodic activation parameters (frequencies and phase shifts) of a frozen implicit radiance field generator to match a target image, without modifying the network weights [S1]. It differs from standard latent inversion methods by treating the sinusoidal embedding parameters as the direct optimization variables, allowing a frozen generator to interpret the optimized parameters as a valid 3D scene representation [S1]. This method builds on [Neural Reconstruction in the Wild](6202-neural-reconstruction-in-the-wild.md) by providing a specific mechanism for inverting single images into the latent space of periodic implicit representations [S1].

## How it works
**Inputs:**
- A pre-trained implicit radiance field generator with frozen network weights [S1].
- A target single-view image $I_{\text{target}}$ [S1].
- The generator's architecture details, including the number of MLP layers and hidden units [S1].

**Outputs:**
- Optimized frequencies $\gamma_i$ and phase shifts $\beta_i$ for each MLP layer $i$ [S1].
- A rendered image $I_{\text{rendered}}$ that minimizes the reconstruction error [S1].

**Data Structures:**
- **Generator Weights:** Frozen throughout optimization [S1]. The pi-GAN implementation uses a mapping network with three hidden layers of 256 units using leaky-ReLU (negative slope 0.2) [S1]. The implicit radiance field backbone uses eight FiLMed-SIREN hidden layers of 256 units each [S1].
- **Learnable Parameters:** For each layer $i$, a vector of frequencies $\gamma_i$ and a vector of phase shifts $\beta_i$ [S1].
- **Reference Parameters:** $\bar{\gamma}_i$ and $\bar{\beta}_i$, representing the center of mass of frequencies and phase shifts for layer $i$ [S1].

**Initialization:**
1. Generate $N=10,000$ random noise vectors [S1].
2. Calculate $\bar{\gamma}_i$ and $\bar{\beta}_i$ by averaging the frequencies and phase shifts of the ten thousand random noise vector inputs [S1].
3. Initialize the learnable $\gamma_i$ and $\beta_i$ to $\bar{\gamma}_i$ and $\bar{\beta}_i$ respectively [S1].

**Optimization Steps:**
1. **Forward Pass:** Render the image $I_{\text{rendered}}$ from the current $\gamma_i, \beta_i$ using the frozen generator [S1].
2. **Loss Calculation:** Compute the mean-squared-error (MSE) between $I_{\text{rendered}}$ and $I_{\text{target}}$ [S1].
3. **Regularization:** Apply an L2 penalty to the deviation of the current parameters from their initialized centers:
   $$ L_{\text{reg}} = \lambda \sum_{i} \left( \| \gamma_i - \bar{\gamma}_i \|^2 + \| \beta_i - \bar{\beta}_i \|^2 \right) $$
   where $\lambda = 0.1$ [S1].
4. **Total Loss:** $L_{\text{total}} = L_{\text{MSE}} + L_{\text{reg}}$ [S1].
5. **Update:** Perform gradient descent using the Adam optimizer to update $\gamma_i$ and $\beta_i$ over 700 iterations [S1]. The learning rate starts at 0.01 and decays by a factor of 0.5 every 200 iterations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_reference_params(num_samples=10000):
    """Calculate center of mass of frequencies and phase shifts [S1]."""
    # [G] The sources state to average the frequencies and phase shifts
    # of ten thousand random noise vector inputs. We sample inputs,
    # collect the layer parameters, and compute their empirical mean.
    gamma_sums = [0.0] * num_layers
    beta_sums = [0.0] * num_layers
    for _ in range(num_samples):
        x = random_noise_vector()
        for i in range(num_layers):
            gamma_sums[i] += layer_gamma[i]
            beta_sums[i] += layer_beta[i]
    gamma_ref = [g / num_samples for g in gamma_sums]
    beta_ref = [b / num_samples for b in beta_sums]
    return gamma_ref, beta_ref

def mse_loss(rendered, target):
    return sum((r - t) ** 2 for r, t in zip(rendered, target)) / len(target)

def adam_step(param, grad, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    m[t] = beta1 * m[t] + (1 - beta1) * grad
    v[t] = beta2 * v[t] + (1 - beta2) * grad ** 2
    m_hat = m[t] / (1 - beta1 ** t)
    v_hat = v[t] / (1 - beta2 ** t)
    return param - lr * m_hat / (math.sqrt(v_hat) + eps)

def inverse_projection(target_image, generator, num_iterations=700, initial_lr=0.01, decay_factor=0.5, decay_step=200, l2_weight=0.1):
    gamma_ref, beta_ref = compute_reference_params()
    gammas = [g.clone() for g in layer_gamma]
    betas = [b.clone() for b in layer_beta]
    m_gamma = [0.0] * num_layers
    v_gamma = [0.0] * num_layers
    m_beta = [0.0] * num_layers
    v_beta = [0.0] * num_layers
    lr = initial_lr

    for t in range(1, num_iterations + 1):
        if t > 1 and (t - 1) % decay_step == 0:
            lr *= decay_factor

        rendered_image = generator.forward(gammas, betas)
        loss_mse = mse_loss(rendered_image, target_image)

        loss_reg = l2_weight * sum(
            (g - gi) ** 2 + (b - bi) ** 2
            for g, b, gi, bi in zip(gammas, betas, gamma_ref, beta_ref)
        )

        loss = loss_mse + loss_reg
        loss.backward()

        for i in range(num_layers):
            gammas[i] = adam_step(gammas[i], grad_gamma[i], m_gamma, v_gamma, t, lr)
            betas[i] = adam_step(betas[i], grad_beta[i], m_beta, v_beta, t, lr)

    return gammas, betas
```

**Parameters:**
- L2 penalty weight ($\lambda$): 0.1 [S1].
- Optimization iterations: 700 [S1].
- Initial learning rate: 0.01 [S1].
- Learning rate decay factor: 0.5 every 200 iterations [S1].
- Number of random noise vectors for initialization: 10,000 [S1].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### w+ Inversion
Inverting a single view in-the-wild image using $w+$ inversion to predict novel view synthesis from the estimated 3D scene [S2]. This variant uses the $w+$ latent space inversion technique, which allows for more fine-grained control over the generated image by optimizing intermediate latent codes rather than just the initial latent vector [S2]. The method successfully inverts in-the-wild images and synthesizes novel views from them [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** The method was demonstrated on the pi-GAN model, which uses a SIREN-based implicit radiance field [S1]. Specific quantitative metrics (e.g., PSNR, SSIM) are not provided in the sources, but the method is shown to successfully reconstruct single views and enable novel view synthesis [S1, S2].
- **Strengths:** Does not require retraining the generator [S1].
- **Limitations:** Limited to the representational capacity of the frozen generator [S1].
- **When to use:** When a pre-trained 3D-aware generative model is available and single-view reconstruction is needed without fine-tuning the model weights [S1].
- **When not to use:** Not given in the sources.

## Background
The method is based on the inverse projection procedure outlined by Karras et al. [S1]. It was introduced in the context of pi-GAN (Periodic Implicit Generative Adversarial Networks for 3D-Aware Image Synthesis) [S1]. The technique allows for single-view reconstruction by optimizing the periodic activation parameters of a frozen implicit radiance field generator [S1].

## Sources
[S1] pi-GAN: Periodic Implicit Generative Adversarial Networks for 3D-Aware Image Synthesis, https://doi.org/10.1109/cvpr46437.2021.00574, fetched 2026-10-26
[S2] GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats, https://doi.org/10.52202/079017-2171, fetched 2026-10-29
