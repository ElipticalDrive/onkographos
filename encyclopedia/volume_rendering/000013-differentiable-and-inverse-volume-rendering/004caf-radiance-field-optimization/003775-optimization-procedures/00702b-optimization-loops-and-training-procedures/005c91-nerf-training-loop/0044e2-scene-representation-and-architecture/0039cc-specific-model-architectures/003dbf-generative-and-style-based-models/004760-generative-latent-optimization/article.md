# Generative Latent Optimization
## Overview
Generative Latent Optimization (GLO) is a training procedure for generative radiance fields that jointly optimizes the generator parameters and a set of latent codes to minimize a reconstruction loss between rendered images and target images [S1]. It functions as a discriminator-less GAN, where the generator learns to map latent vectors to scenes using a reconstruction loss without an adversarial component [S1]. Unlike standard NeRF training which fixes the scene, GLO learns a distribution of scenes or a single scene conditioned on latent variables, enabling view synthesis and scene editing [S1].

## How it works
**Inputs:**
*   A dataset of $N$ images $\{I_1, \dots, I_N\}$ [S1].
*   A generator $G$ parameterized by $\theta$, which takes a latent code $z$ and optional auxiliary inputs $u$ (e.g., camera pose, viewing direction) to render an image [S1].
*   A set of initial latent codes $\{z_1, \dots, z_N\}$, typically sampled from a prior distribution (e.g., standard normal) [S1].

**Outputs:**
*   Optimized generator parameters $\theta^*$ [S1].
*   Optimized latent codes $\{z_1^*, \dots, z_N^*\}$ [S1].

**Data Structures:**
*   Latent code $z \in \mathbb{R}^d$ [G].
*   Generator $G(z, u)$ outputs an image $\hat{I}$ [S1].

**Algorithm:**
The optimization minimizes the reconstruction loss over both the generator parameters and the latent codes [S1]:

$$ \min_{G, z_1, \dots, z_N} \sum_{i=1}^{N} \mathcal{L}(G(z_i, u_i), I_i) $$

where:
*   $\mathcal{L}$ is a reconstruction loss, such as L2 [S1].
*   $u_i$ represents auxiliary inputs not optimized over (e.g., camera parameters required for NeRF rendering) [S1].
*   $N$ is the number of images in the batch or dataset [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generative_latent_optimization(images, generator, initial_latents, aux_inputs, loss_fn, optimizer_g, optimizer_z, num_steps):
    """
    Jointly optimizes generator parameters and latent codes.
    """
    for step in range(num_steps):
        optimizer_g.zero_grad()
        optimizer_z.zero_grad()
        
        total_loss = 0.0
        for i in range(len(images)):
            u_i = aux_inputs[i]
            rendered_image = generator(initial_latents[i], u_i)
            loss = loss_fn(rendered_image, images[i])
            total_loss += loss
            
        total_loss.backward()
        optimizer_g.step()
        optimizer_z.step()
        
    return generator, initial_latents
```

**Parameters:**
*   **Loss Function:** L2 is specified as an example [S1].
*   **Latent Prior:** Usually normally distributed [S1].
*   **Optimization:** Joint optimization of $G$ and $z_i$ [S1].

**Edge Cases and Pitfalls:**
*   **Auxiliary Inputs:** In NeRF-based implementations, $u_i$ (camera pose) is required and must be provided correctly [S1].
*   **Discriminator Absence:** The method lacks a discriminator, which may affect the realism of generated samples compared to full GANs [S1].

## Subtopics

### [GAN Inversion Encoder and Optimization](16692-gan-inversion-encoder-and-optimization.md)
This method enables view synthesis and scene completion by inverting a trained generative radiance field (specifically a Generative Scene Network, GSN) into a latent code grid. It solves the problem of generating unseen parts of a scene or editing scenes by optimizing local latent codes rather than sampling from the prior distribution. To handle scenes that do not share a canonical orientation, the method predicts an initial latent grid at multiple rotation angles about the y-axis to find the generator's preferred orientation, which is then used during optimization.

### Patch-based Latent Code Initialization
An optimization-based initialization procedure that finds a good starting latent code for finetuning by reconstructing random image patches [S2]. In each optimization step, 8 random patches of size 32×32 are sampled from all available input views [S2]. The new latent code vector is initialized with zeros [S2]. The optimization uses Adam with $\beta_1=0.9$, $\beta_2=0.999$, and a fixed learning rate of 0.001 for 1,500 steps on 4 TPUs [S2].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Allows for scene editing and view synthesis by manipulating latent codes [S1]. It is simpler than full GANs as it does not require training a discriminator [S1].
*   **Limitations:** May produce less realistic results than discriminator-based GANs [S1]. Requires careful initialization for fine-tuning tasks [S2].
*   **When to use:** When the goal is to learn a distribution of scenes or enable editing via latent codes, and adversarial training is not desired or feasible [S1].

## Background
Generative Latent Optimization was introduced as a key aspect of view synthesis, jointly optimizing the latent code with the scene model [S1]. It is described as a "Discriminator-less GAN" [S1]. In the 2020–2023 era, many NeRF models use latent codes to condition aspects of the scene, such as appearance and transient embeddings (e.g., NeRF-W), and are typically optimized using GLO [S1]. Edit-NeRF (June 2021) allowed for scene editing using image conditioning from user input, building on these principles [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
