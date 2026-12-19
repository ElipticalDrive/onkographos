# Generative Latent Optimization


## Overview
Generative Latent Optimization (GLO) is a training procedure that jointly optimizes a set of latent codes and a generator network's parameters to reconstruct a dataset of images [S1]. It operates as a "Discriminator-less GAN" by relying solely on a reconstruction loss to align the generator's output with target images, distinguishing it from adversarial training methods [S1]. It serves as the foundational optimization loop for latent-based NeRF variants that condition scene aspects like appearance or transient effects [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A dataset of target images $\{I_1, \dots, I_n\}$ and a generator network $G$ that maps latent codes to images [S1].
- **Outputs:** Optimized generator parameters $\theta_G$ and a set of latent codes $\{z_1, \dots, z_n\}$ corresponding to each image [S1].

**Data Structures:**
- **Latent Codes:** A set of $n$ latent vectors $z_i \in \mathbb{R}^d$ [S1]. In the standard formulation, these are initialized from a normal distribution [S1]. For specific initialization variants, they may be initialized to zeros [S2].
- **Generator:** A neural network $G(z, u)$ parameterized by $\theta_G$, where $z$ is the latent code and $u$ represents auxiliary inputs (e.g., positional encoding for NeRF) [S1].

**Numbered Steps:**
1. **Initialization:** Sample $n$ latent codes $\{z_1, \dots, z_n\}$ from a prior distribution (typically Gaussian) [S1]. Initialize generator parameters $\theta_G$ [G].
2. **Forward Pass:** For each image $I_i$ in the batch, compute the generated image $\hat{I}_i = G(z_i, u_i)$, where $u_i$ are the non-optimized inputs (e.g., ray coordinates in NeRF) [S1].
3. **Loss Calculation:** Compute the reconstruction loss $\mathcal{L}$ between the generated image $\hat{I}_i$ and the target image $I_i$ [S1]. Common losses include $L_2$ [S1].
4. **Optimization:** Update both the generator parameters $\theta_G$ and the latent codes $z_i$ simultaneously to minimize the total loss:
   $$
   \min_{\theta_G, z_1, \dots, z_n} \sum_{i=1}^n \mathcal{L}(G(z_i, u_i), I_i)
   $$
   [S1].
5. **Iteration:** Repeat steps 2–4 until convergence [G].

**Formulas:**
The core optimization objective is:
$$
\min_{G, z_1, \dots, z_n} \sum_{i=1}^n \mathcal{L}(G(z_i, u_i), I_i)
$$
where $\mathcal{L}$ is a reconstruction loss (e.g., $L_2$) [S1]. $u_i$ represents auxiliary inputs required by the generator but not optimized over [S1].

**Parameters:**
- **Optimizer:** Adam [S2].
- **Learning Rate:** Not specified in the general definition [S1]. Specific variants use fixed learning rates (e.g., 0.001) [S2] or decaying rates (0.002 to 0.00002) [S2].
- **Batch Size:** $n$ images [S1].

**Edge Cases and Pitfalls:**
- **Optimization Stability:** Jointly optimizing latent codes and network weights can lead to instability if not regularized [G].
- **Auxiliary Inputs:** In NeRF contexts, $u_i$ (such as positional encodings) must be provided but are not part of the optimization variables [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generative_latent_optimization(images, generator, num_latents, latent_dim, lr, max_steps, auxiliary_inputs):
    # Initialize latent codes from standard normal distribution [S1]
    latent_codes = [np.random.randn(latent_dim) for _ in range(num_latents)]

    # Initialize generator parameters to zeros [G]
    generator_params = {name: np.zeros_like(param) for name, param in generator.named_parameters()}

    for step in range(max_steps):
        total_loss = 0.0
        grad_latents = [np.zeros_like(z) for _ in range(num_latents)]
        grad_params = {name: np.zeros_like(p) for name, p in generator_params.items()}

        for i in range(num_latents):
            # Forward pass: generate image from latent code and auxiliary inputs [S1]
            generated_image = generator(latent_codes[i], auxiliary_inputs[i], generator_params)

            # Compute reconstruction loss (L2) [S1]
            loss = np.mean((generated_image - images[i])**2)
            total_loss += loss

            # Compute gradients via backpropagation [G]
            grads = generator.backward(latent_codes[i], auxiliary_inputs[i], generator_params, images[i])
            grad_latents[i] = grads['latent']
            for name in grad_params:
                grad_params[name] += grads[name]

        # Update both latent codes and generator weights [S1]
        for i in range(num_latents):
            latent_codes[i] -= lr * grad_latents[i]
        for name in generator_params:
            generator_params[name] -= lr * grad_params[name]

    return generator_params, latent_codes
```

## Subtopics

### [GAN Inversion Encoder and Optimization](16692-gan-inversion-encoder-and-optimization.md)
This method enables view synthesis and scene completion by inverting a trained generative radiance field (specifically a Generative Scene Network, GSN) into a latent code grid. It solves the problem of generating unseen parts of a scene or editing scenes by optimizing local latent codes rather than sampling from the prior distribution. To handle scenes that do not share a canonical orientation, the method predicts an initial latent grid at multiple rotation angles about the y-axis to find the generator's preferred orientation, which is then used during optimization.

### Patch-based Latent Code Initialization
An optimization-based initialization procedure that finds a good starting latent code for finetuning by reconstructing random image patches [S2]. In each optimization step, 8 random patches of size 32×32 are sampled from all available input views [S2]. The new latent code vector is initialized with zeros [S2]. The optimization uses Adam with $\beta_1=0.9$, $\beta_2=0.999$, and a fixed learning rate of 0.001 for 1,500 steps on 4 TPUs [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources. Joint optimization scales linearly with the number of latent codes $n$ and the generator's forward/backward pass cost [G].
- **Memory Complexity:** Not given in the sources. Requires storing $n$ latent codes, their gradients, and the generator parameters [G].
- **Strengths:** Simple to implement as it avoids the complexity of training a discriminator [S1].
- **Limitations:** May suffer from mode collapse or instability without a discriminator [G]. The joint optimization landscape can be challenging [G].
- **When to use:** When a generative prior is needed for a specific dataset and a discriminator is not desired or feasible [S1].
- **When not to use:** When high-fidelity, diverse generation is required without the stabilizing effect of adversarial training [G].

## Background
Not given in the sources. It is described as a key aspect of view synthesis where latent codes are jointly optimized with the scene model [S1]. The method is often referred to as a "Discriminator-less GAN" [S1]. In the 2020–2023 era, many NeRF models use latent codes to condition aspects of the scene (e.g., appearance, transient embeddings in NeRF-W) and are typically optimized using GLO [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
