# Inverse Projection for Single-View Reconstruction

Also called: Frequency/Phase Optimization, pi-GAN Inverse Projection

## Overview
Inverse Projection for Single-View Reconstruction is a technique that performs single-view 3D reconstruction by optimizing the periodic activation parameters (frequencies and phase shifts) of a frozen implicit radiance field generator to match a target image, without modifying the network weights [S1]. It differs from standard latent inversion methods by treating the sinusoidal embedding parameters as the optimization variables, allowing the frozen generator to interpret the input as a valid 3D scene representation [S1]. This method builds on [Neural Reconstruction in the Wild](6202-neural-reconstruction-in-the-wild.md) by providing a specific mechanism for inverting single images into the latent space of periodic implicit representations [S1].

## How it works
**Inputs:**
- A pre-trained implicit radiance field generator (e.g., a SIREN-based MLP) with frozen weights [S1].
- A target single-view image $I_{target}$ [S1].
- The generator's architecture details (number of layers, hidden units, activation functions) [S1].

**Outputs:**
- Optimized frequencies $\gamma_i$ and phase shifts $\beta_i$ for each MLP layer $i$ [S1].
- A rendered image $I_{rendered}$ that minimizes the reconstruction error [S1].

**Data Structures:**
- **Generator Weights:** Frozen. For the pi-GAN implementation, the mapping network is an MLP with 3 hidden layers of 256 units using leaky-ReLU (slope 0.2) [S1]. The implicit radiance field backbone is an MLP with 8 FiLMed-SIREN hidden layers of 256 units each [S1].
- **Learnable Parameters:** For each layer $i$, a vector of frequencies $\gamma_i$ and a vector of phase shifts $\beta_i$ [S1].
- **Reference Parameters:** $\bar{\gamma}_i$ and $\bar{\beta}_i$, representing the center of mass of frequencies and phase shifts for layer $i$ [S1].

**Initialization:**
1. Generate $N=10,000$ random noise vectors $z$ [S1].
2. Pass these vectors through the frozen generator to compute the intermediate frequencies and phase shifts used during forward passes [S1].
3. Calculate $\bar{\gamma}_i$ and $\bar{\beta}_i$ by averaging the frequencies and phase shifts observed across the $N$ samples for each layer $i$ [S1].
4. Initialize the learnable $\gamma_i$ and $\beta_i$ to $\bar{\gamma}_i$ and $\bar{\beta}_i$ respectively [S1].

**Optimization Steps:**
1. **Forward Pass:** Render the image $I_{rendered}$ from the current $\gamma_i, \beta_i$ using the frozen generator [S1].
2. **Loss Calculation:** Compute the Mean-Squared-Error (MSE) between $I_{rendered}$ and $I_{target}$ [S1].
3. **Regularization:** Apply an L2 penalty to the deviation of the current parameters from their initialized centers:
   $$ L_{reg} = \lambda \sum_{i} \left( \| \gamma_i - \bar{\gamma}_i \|^2 + \| \beta_i - \bar{\beta}_i \|^2 \right) $$
   where $\lambda = 0.1$ [S1].
4. **Total Loss:** $L_{total} = L_{MSE} + L_{reg}$ [S1].
5. **Update:** Perform gradient descent using the Adam optimizer to update $\gamma_i$ and $\beta_i$ [S1]. Each iteration requires a forward pass through the generator and a backward pass for gradient computation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_center_of_mass(generator, num_samples=10000):
    """
    Computes the average frequencies and phase shifts for each layer
    by passing random noise through the frozen generator [S1].
    """
    gamma_means = []
    beta_means = []
    for layer in generator.layers:
        # [G] Standard implementation: use forward hooks to collect the
        # sinusoidal arguments (gamma * x + beta) from random inputs
        # and compute their empirical mean per layer.
        layer_gamma_vals = []
        layer_beta_vals = []
        for _ in range(num_samples):
            x = torch.randn(1, input_dim)
            # [G] Extract effective gamma and beta from the frozen layer's forward pass
            g, b = layer.get_active_params(x)
            layer_gamma_vals.append(g)
            layer_beta_vals.append(b)
        gamma_means.append(torch.mean(torch.stack(layer_gamma_vals)))
        beta_means.append(torch.mean(torch.stack(layer_beta_vals)))
    return gamma_means, beta_means

def inverse_projection(target_image, generator, num_iterations=700, 
                       initial_lr=0.01, decay_factor=0.5, decay_step=200, 
                       l2_weight=0.1):
    """
    Optimizes frequencies and phase shifts to reconstruct target_image [S1].
    """
    # 1. Initialize reference parameters from 10,000 random noise vectors [S1]
    gamma_ref, beta_ref = compute_center_of_mass(generator)

    # 2. Create learnable parameters initialized to the reference values [S1]
    gammas = [nn.Parameter(g.clone().detach().float(), requires_grad=True) for g in gamma_ref]
    betas = [nn.Parameter(b.clone().detach().float(), requires_grad=True) for b in beta_ref]

    # 3. Setup Adam optimizer [S1]
    optimizer = optim.Adam(list(gammas) + list(betas), lr=initial_lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=decay_step, gamma=decay_factor)

    # 4. Optimization loop [S1]
    for i in range(num_iterations):
        optimizer.zero_grad()

        # Forward pass: render image using current gammas and betas [S1]
        rendered_image = generator.forward_with_custom_params(gammas, betas)

        # Loss: MSE between rendered and target image [S1]
        loss_mse = nn.functional.mse_loss(rendered_image, target_image)

        # Regularization: L2 penalty to keep parameters near initialization [S1]
        loss_reg = l2_weight * sum(
            torch.sum((g - gi)**2) + torch.sum((b - bi)**2)
            for g, b, gi, bi in zip(gammas, betas, gamma_ref, beta_ref)
        )

        loss = loss_mse + loss_reg
        loss.backward()
        optimizer.step()
        scheduler.step()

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
- **Strengths:** Does not require retraining the generator; leverages the pre-trained 3D-awareness of the model; simple optimization problem (only frequencies and phases) [S1].
- **Limitations:** Limited to the representational capacity of the frozen generator [S1].
- **When to use:** When a pre-trained 3D-aware generative model is available and single-view reconstruction is needed without fine-tuning the model weights [S1].
- **When not to use:** Not given in the sources.

## Background
The method is based on the inverse projection procedure outlined by Karras et al. [S1]. It was introduced in the context of pi-GAN (Periodic Implicit Generative Adversarial Networks for 3D-Aware Image Synthesis) [S1]. The technique allows for single-view reconstruction by optimizing the periodic activation parameters of a frozen implicit radiance field generator [S1].

## Sources
[S1] pi-GAN: Periodic Implicit Generative Adversarial Networks for 3D-Aware Image Synthesis, https://doi.org/10.1109/cvpr46437.2021.00574, fetched 2026-10-26
[S2] GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats, https://doi.org/10.52202/079017-2171, fetched 2026-10-29
